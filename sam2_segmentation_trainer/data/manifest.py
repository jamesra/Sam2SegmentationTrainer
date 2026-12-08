"""Index AnnotationCrops trees from manifest.jsonl (one example per locationId)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from annotation_crops.ignore import load_ignore_ids as _load_ignore_ids
from annotation_crops.maskname import MaskName

from sam2_segmentation_trainer.paths import DEFAULT_VOLUMES, annotation_crops_root, data_root


@dataclass(frozen=True, slots=True)
class CropExample:
    volume: str
    z: int
    downsample: int
    image_key: str
    location_id: int
    image_path: Path
    json_path: Path
    mask_path: Path
    split_key: str
    width: int | None = None
    height: int | None = None
    area_frac: float | None = None
    """Fraction of the tile the target mask covers (sidecar `area` over width times height), when known."""

    @property
    def image_ext(self) -> str:
        return self.image_path.suffix.lower()


def ignore_list_stamps(
    volumes: Sequence[str],
    root: Path | None = None,
) -> dict[str, int | None]:
    """Nanosecond mtime of each volume's ``ignore.json``. None when the file is absent."""
    base = root if root is not None else data_root()
    stamps: dict[str, int | None] = {}
    for volume in volumes:
        path = annotation_crops_root(volume, base) / "ignore.json"
        try:
            stamps[volume] = path.stat().st_mtime_ns
        except OSError:
            stamps[volume] = None
    return stamps


def ignore_lists_newer(
    previous: dict[str, int | None],
    current: dict[str, int | None],
) -> bool:
    """True when an ``ignore.json`` mtime is newer than the last inventory read.

    A missing list is not newer. A list that appears after the last read is.
    """
    for volume, stamp in current.items():
        if stamp is None:
            continue
        prior = previous.get(volume)
        if prior is None or stamp > prior:
            return True
    return False


def load_ignore_ids(crops: Path) -> set[int]:
    """Location ids in ``AnnotationCrops/ignore.json``. Missing or unreadable is none."""
    return _load_ignore_ids(crops)


def mask_location_id(name: str) -> int | None:
    """Location id from ``{imageKey}_{locationId}.png``, or None."""
    parsed = MaskName.parse(name)
    if parsed is None:
        return None
    return parsed.location_id


def move_ignored_masks(crops: Path, ignored_ids: set[int]) -> int:
    """Move ``masks/*_{locationId}.png`` into ``ignored/`` for each listed id.

    Training reads only ``masks/``. A later sync can put a rejected mask back
    there; this puts it back beside the gallery's reject folder.
    """
    if not ignored_ids:
        return 0
    masks = crops / "masks"
    if not masks.is_dir():
        return 0
    pending = [
        entry
        for entry in masks.iterdir()
        if entry.is_file() and mask_location_id(entry.name) in ignored_ids
    ]
    if not pending:
        return 0
    ignored = crops / "ignored"
    ignored.mkdir(parents=True, exist_ok=True)
    moved = 0
    for source in pending:
        target = ignored / source.name
        if target.is_file():
            target.unlink()
        source.replace(target)
        moved += 1
    return moved


def list_filenames(folder: Path) -> set[str]:
    """One directory listing instead of a CIFS stat per file."""
    if not folder.is_dir():
        return set()
    return {entry.name for entry in folder.iterdir() if entry.is_file()}


def _area_fraction(area: float | None, size: tuple[int, int] | None) -> float | None:
    """Share of the tile a mask of ``area`` pixels covers, or None when either number is unknown."""
    if area is None or size is None or size[0] <= 0 or size[1] <= 0:
        return None
    return float(area) / float(size[0] * size[1])


def sidecar_details(
    json_path: Path,
) -> tuple[set[int] | None, tuple[int, int] | None, dict[int, float]]:
    """Annotation ids, ``image.width`` / ``image.height``, and each annotation's ``area``; ids None if unreadable."""
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, None, {}
    annotations = payload.get("annotations") or []
    ids = {int(ann.get("id", -1)) for ann in annotations}
    areas: dict[int, float] = {}
    for ann in annotations:
        try:
            areas[int(ann.get("id", -1))] = float(ann["area"])
        except (KeyError, TypeError, ValueError):
            continue
    image = payload.get("image")
    if isinstance(image, list):
        image = image[0] if image else None
    size: tuple[int, int] | None = None
    if isinstance(image, dict) and "width" in image and "height" in image:
        try:
            size = (int(image["width"]), int(image["height"]))
        except (TypeError, ValueError):
            size = None
    return ids, size, areas


def sidecar_ids_and_size(json_path: Path) -> tuple[set[int] | None, tuple[int, int] | None]:
    """Return annotation ids and ``image.width`` / ``image.height``, or None if unreadable."""
    ids, size, _areas = sidecar_details(json_path)
    return ids, size


def take_model_sized(
    examples: Sequence[CropExample], image_size: int
) -> tuple[list[CropExample], list[CropExample]]:
    """Split examples by sidecar size. Rejected entries are one per tile."""
    kept: list[CropExample] = []
    rejected: list[CropExample] = []
    seen: set[tuple[str, str]] = set()
    expected = int(image_size)
    for ex in examples:
        if ex.width == expected and ex.height == expected:
            kept.append(ex)
            continue
        key = (ex.volume, ex.image_key)
        if key in seen:
            continue
        seen.add(key)
        rejected.append(ex)
    return kept, rejected


def unlisted_volumes(volumes: Sequence[str], root: Path | None = None) -> list[str]:
    """Folders under the data root that hold an exported volume (a manifest) but are not in ``volumes``.

    Only ``data.volumes`` train, so a newly exported volume is otherwise ignored without a word.
    """
    base = root if root is not None else data_root()
    if not base.is_dir():
        return []
    listed = set(volumes)
    return sorted(
        child.name
        for child in base.iterdir()
        if child.is_dir() and child.name not in listed
        and (annotation_crops_root(child.name, base) / "manifest.jsonl").is_file()
    )


def index_volumes(
    volumes: Sequence[str] | None = None,
    root: Path | None = None,
    skip_missing: bool = True,
) -> list[CropExample]:
    base = root if root is not None else data_root()
    vol_names = tuple(volumes) if volumes is not None else DEFAULT_VOLUMES
    examples: list[CropExample] = []
    for volume in vol_names:
        crops = annotation_crops_root(volume, base)
        manifest = crops / "manifest.jsonl"
        if not manifest.is_file():
            raise FileNotFoundError(f"missing manifest: {manifest}")
        ignored_ids = load_ignore_ids(crops)
        vol_examples, n_skip_ann, n_skip_mask, n_skip_ignored, n_skip_questionable = _index_manifest(
            volume,
            crops,
            manifest,
            skip_missing=skip_missing,
            ignored_ids=ignored_ids,
        )
        examples.extend(vol_examples)
        parts: list[str] = []
        if n_skip_ignored:
            parts.append(f"{n_skip_ignored} ignored location(s)")
        if n_skip_questionable:
            parts.append(f"{n_skip_questionable} Questionable-tagged location(s)")
        if skip_missing and n_skip_ann:
            parts.append(f"{n_skip_ann} missing from sidecar JSON")
        if skip_missing and n_skip_mask:
            parts.append(f"{n_skip_mask} missing raster mask")
        if parts:
            print(f"index {volume}: {'; '.join(parts)}")
    return examples


def _index_manifest(
    volume: str,
    crops: Path,
    manifest: Path,
    *,
    skip_missing: bool,
    ignored_ids: set[int] | None = None,
) -> tuple[list[CropExample], int, int, int, int]:
    image_names = list_filenames(crops / "images") if skip_missing else None
    mask_names = list_filenames(crops / "masks") if skip_missing else None
    examples: list[CropExample] = []
    skipped_missing_ann = 0
    skipped_missing_mask = 0
    skipped_ignored = 0
    skipped_questionable = 0
    rejected = ignored_ids or set()
    with manifest.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            rec = json.loads(text)
            rel_image = rec.get("image") or rec.get("jpeg")
            rel_json = rec.get("json")
            image_key = rec.get("imageKey")
            if not rel_image or not rel_json or not image_key:
                raise ValueError(
                    f"{manifest}:{line_no} missing image/jpeg, json, or imageKey"
                )
            image_path = crops / rel_image
            json_path = crops / rel_json
            if image_names is not None:
                if image_path.name not in image_names or json_path.name not in image_names:
                    continue
            location_ids: Iterable[int] = rec.get("locationIds") or []
            # Locations Viking tags Questionable (any value: Link, Outline, a username) never train.
            questionable = {int(i) for i in rec.get("questionableIds") or []}
            downsample = int(rec.get("downsample", 1))
            z = int(rec.get("z", 0))
            rec_volume = str(rec.get("volume") or volume)
            present_ids: set[int] | None = None
            tile_size: tuple[int, int] | None = None
            areas: dict[int, float] = {}
            if skip_missing:
                present_ids, tile_size, areas = sidecar_details(json_path)
                if present_ids is None:
                    skipped_missing_ann += sum(1 for _ in location_ids)
                    continue
            width = None if tile_size is None else tile_size[0]
            height = None if tile_size is None else tile_size[1]
            for loc_id in location_ids:
                loc_i = int(loc_id)
                if loc_i in rejected:
                    skipped_ignored += 1
                    continue
                if loc_i in questionable:
                    skipped_questionable += 1
                    continue
                if present_ids is not None and loc_i not in present_ids:
                    skipped_missing_ann += 1
                    continue
                mask_path = crops / "masks" / f"{image_key}_{loc_i}.png"
                if mask_names is not None and mask_path.name not in mask_names:
                    skipped_missing_mask += 1
                    continue
                examples.append(
                    CropExample(
                        volume=rec_volume,
                        z=z,
                        downsample=downsample,
                        image_key=str(image_key),
                        location_id=loc_i,
                        image_path=image_path,
                        json_path=json_path,
                        mask_path=mask_path,
                        split_key=f"{rec_volume}:{loc_i}",
                        width=width,
                        height=height,
                        area_frac=_area_fraction(areas.get(loc_i), tile_size),
                    )
                )
    return examples, skipped_missing_ann, skipped_missing_mask, skipped_ignored, skipped_questionable


def volume_counts(examples: Sequence[CropExample]) -> dict[str, int]:
    """Example counts keyed by volume, sorted by volume name."""
    counts: dict[str, int] = {}
    for ex in examples:
        counts[ex.volume] = counts.get(ex.volume, 0) + 1
    return dict(sorted(counts.items()))


def summarize_index(examples: Sequence[CropExample]) -> dict[str, object]:
    by_downsample: dict[int, int] = {}
    by_ext: dict[str, int] = {}
    tiles: dict[tuple[str, str], int] = {}
    listed: dict[Path, set[str]] = {}

    def names(folder: Path) -> set[str]:
        cached = listed.get(folder)
        if cached is None:
            cached = list_filenames(folder)
            listed[folder] = cached
        return cached

    missing_image = 0
    missing_json = 0
    missing_raster = 0
    for ex in examples:
        by_downsample[ex.downsample] = by_downsample.get(ex.downsample, 0) + 1
        by_ext[ex.image_ext] = by_ext.get(ex.image_ext, 0) + 1
        tiles[(ex.volume, ex.image_key)] = tiles.get((ex.volume, ex.image_key), 0) + 1
        image_dir_names = names(ex.image_path.parent)
        mask_dir_names = names(ex.mask_path.parent)
        if ex.image_path.name not in image_dir_names:
            missing_image += 1
        if ex.json_path.name not in image_dir_names:
            missing_json += 1
        if ex.mask_path.name not in mask_dir_names:
            missing_raster += 1
    multi_id_tiles = sum(1 for count in tiles.values() if count > 1)
    return {
        "n_examples": len(examples),
        "n_tiles": len(tiles),
        "multi_id_tiles": multi_id_tiles,
        "by_volume": volume_counts(examples),
        "by_downsample": {str(k): v for k, v in sorted(by_downsample.items())},
        "by_image_ext": dict(sorted(by_ext.items())),
        "missing_image": missing_image,
        "missing_json": missing_json,
        "missing_raster_mask": missing_raster,
    }


def examples_usable(examples: Sequence[CropExample]) -> list[CropExample]:
    """Examples ``index_volumes(..., skip_missing=True)`` would keep.

    *examples* is the skip-missing-false index, so this does not read the
    manifest a second time. Ignored ids are already absent from that index.
    """
    listed: dict[Path, set[str]] = {}
    sidecars: dict[Path, tuple[set[int] | None, tuple[int, int] | None]] = {}

    def names(folder: Path) -> set[str]:
        cached = listed.get(folder)
        if cached is None:
            cached = list_filenames(folder)
            listed[folder] = cached
        return cached

    usable: list[CropExample] = []
    for ex in examples:
        image_names = names(ex.image_path.parent)
        if ex.image_path.name not in image_names or ex.json_path.name not in image_names:
            continue
        if ex.json_path not in sidecars:
            sidecars[ex.json_path] = sidecar_ids_and_size(ex.json_path)
        present_ids, _tile_size = sidecars[ex.json_path]
        if present_ids is None or ex.location_id not in present_ids:
            continue
        if ex.mask_path.name not in names(ex.mask_path.parent):
            continue
        usable.append(ex)
    return usable

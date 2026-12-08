"""unlisted_volumes: exported volumes under the data root that data.volumes leaves out."""

from __future__ import annotations

from pathlib import Path

from sam2_segmentation_trainer.data.manifest import unlisted_volumes


def _export(root: Path, volume: str, *, nested: bool = False) -> None:
    folder = root / volume / ("AnnotationCrops" if nested else "")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.jsonl").write_text("", encoding="utf-8")


def test_exported_volumes_not_listed_are_named_in_both_layouts(tmp_path: Path) -> None:
    _export(tmp_path, "RC1")
    _export(tmp_path, "RC3")
    _export(tmp_path, "RPC3", nested=True)
    (tmp_path / "_work_cache").mkdir()
    (tmp_path / "notes.txt").write_text("", encoding="utf-8")
    assert unlisted_volumes(["RC1", "RC2"], tmp_path) == ["RC3", "RPC3"]


def test_nothing_unlisted_and_a_missing_root_are_empty(tmp_path: Path) -> None:
    _export(tmp_path, "RC1")
    assert unlisted_volumes(["RC1"], tmp_path) == []
    assert unlisted_volumes(["RC1"], tmp_path / "absent") == []

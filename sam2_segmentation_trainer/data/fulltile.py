"""Tiles that the target fills completely.

A tile with no boundary teaches focal and dice loss one lesson, predict foreground everywhere, and with a mask
prompt it is a pure copy. Production still meets such tiles (the segmentation server walks big cells across
tiles), so training keeps a deterministic fraction of them in each epoch, gives them only point or circle prompts, and
validation scores them apart from the headline number.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

from sam2_segmentation_trainer.data.manifest import CropExample


def is_full_tile(example: CropExample, threshold: float | None) -> bool:
    """True when the target covers at least ``threshold`` of its tile. Unknown coverage counts as not full."""
    if threshold is None or example.area_frac is None:
        return False
    return example.area_frac >= float(threshold)


def keep_hash(key: str, seed: int) -> float:
    """A stable number in [0, 1) for ``key``: the same location always gets the same draw."""
    digest = hashlib.sha256(f"{seed}|{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def cap_full_tiles(
    examples: Sequence[CropExample],
    *,
    threshold: float | None,
    keep_fraction: float,
    seed: int = 0,
    epoch: int = 0,
) -> list[CropExample]:
    """Drop all but about ``keep_fraction`` of the full tiles, a different share each epoch.

    Each location has a fixed draw in [0, 1) (:func:`keep_hash`); epoch ``e`` keeps the draws in the window of width
    ``keep_fraction`` that starts at ``e * keep_fraction``, wrapping at 1. So the choice is repeatable for a resume,
    each epoch costs about the same, and over ``1 / keep_fraction`` epochs every full tile is trained on.

    Tiles below ``threshold`` and tiles of unknown coverage are untouched. ``keep_fraction`` 1.0 or a
    ``threshold`` of None keeps everything.
    """
    if threshold is None or keep_fraction >= 1.0:
        return list(examples)
    kept: list[CropExample] = []
    start = epoch * keep_fraction
    for example in examples:
        if is_full_tile(example, threshold) and (keep_hash(example.split_key, seed) - start) % 1.0 >= keep_fraction:
            continue
        kept.append(example)
    return kept

"""PrefetchCell: the queue (order, re-sort, supersession, bounds), the non-evicting insert, and the RPC."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import List, Optional, Tuple
from unittest.mock import AsyncMock

import grpc
import pytest

from segmentation_grpc import CoordinateSpace, PrefetchCellRequest, TileGrid
from segmentation_server.image_cache import CacheFullError, ImageCache
from segmentation_server.location_source import LocationError
from segmentation_server.prefetch import DONE, HELD, SKIPPED, PrefetchManager, cells_of
from segmentation_server.tile_ref import TileRef
from segmentation_server.tile_store import TileStore
from protocol import context as _context, png as _png
from test_tile_sourcing import _servicer

MOSAIC = CoordinateSpace.COORDINATE_SPACE_MOSAIC
VOLUME = CoordinateSpace.COORDINATE_SPACE_VOLUME
CONTEXT_ID = 42


def _grid(**changes) -> TileGrid:
    fields = dict(volume="RC1", channel="TEM", transform="|Grid", downsample=1, space=MOSAIC)
    fields.update(changes)
    return TileGrid(**fields)


def _box(section: int, x: float = 100.0, y: float = 100.0) -> Tuple[int, float, float, float, float]:
    return section, x, y, x + 10.0, y + 10.0


class _Harness:
    """A manager whose collaborators are fakes; ``warmed`` lists the tiles it warmed in order."""

    def __init__(self, boxes, *, open_gate: bool = True, max_tiles: int = 256, idle: float = 900.0) -> None:
        self.boxes = boxes
        self.warmed: List[TileRef] = []
        self.gate_open = open_gate
        self.held: set = set()
        self.unreadable: set = set()
        self.now = 0.0
        self.manager = PrefetchManager(
            resolve=self._resolve, classify=self._classify, warm=self._warm, may_warm=self._may_warm,
            idle_seconds=idle, max_tiles=max_tiles, clock=lambda: self.now, poll_seconds=0.001,
        )

    async def _resolve(self, context_id: int, structure_id: int):
        return "RC1", self.boxes

    async def _classify(self, context_id: int, ref: TileRef) -> str:
        if ref.section in self.held:
            return HELD
        return SKIPPED if ref.section in self.unreadable else DONE

    async def _warm(self, context_id: int, ref: TileRef) -> str:
        self.warmed.append(ref)
        return DONE

    async def _may_warm(self) -> bool:
        return self.gate_open

    async def settle(self) -> None:
        for _ in range(50):
            await asyncio.sleep(0.002)
            if not self.manager.pending:
                break
        await asyncio.sleep(0.002)

    async def call(self, structure: int = 7, start: Optional[int] = None, generation: int = 1, client: str = "a"):
        return await self.manager.call(client, CONTEXT_ID, structure, _grid(), start, generation)


def test_cells_of_names_every_tile_a_box_reaches_once() -> None:
    cells = cells_of([(5, 1000.0, 1000.0, 1030.0, 1030.0), (5, 1020.0, 1020.0, 1025.0, 1025.0), (6, 0.0, 0.0, 1.0, 1.0)])
    assert sorted(cells) == [(5, 0, 0), (5, 0, 1), (5, 1, 0), (5, 1, 1), (6, 0, 0)]


@pytest.mark.asyncio
async def test_sections_are_warmed_closest_first_in_both_directions_lower_section_first_on_a_tie() -> None:
    h = _Harness([_box(z) for z in (1, 2, 3, 4, 5, 6, 7)], open_gate=False)
    result = await h.call(start=4)
    assert (result.locations, result.sections, result.tiles_queued) == (7, 7, 7)

    h.gate_open = True
    await h.settle()

    assert [ref.section for ref in h.warmed] == [4, 3, 5, 2, 6, 1, 7]


@pytest.mark.asyncio
async def test_a_second_call_with_another_start_section_re_sorts_what_is_left() -> None:
    h = _Harness([_box(z) for z in range(1, 8)], open_gate=False)
    await h.call(start=1, generation=1)
    result = await h.call(start=7, generation=2)
    assert result.tiles_queued == 7

    h.gate_open = True
    await h.settle()

    assert [ref.section for ref in h.warmed] == [7, 6, 5, 4, 3, 2, 1]


@pytest.mark.asyncio
async def test_a_call_with_a_lower_generation_changes_nothing() -> None:
    h = _Harness([_box(z) for z in range(1, 5)], open_gate=False)
    await h.call(start=1, generation=5)

    stale = await h.call(start=4, generation=4)
    h.gate_open = True
    await h.settle()

    assert stale.superseded
    assert [ref.section for ref in h.warmed] == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_another_structure_replaces_the_queue_and_zero_cancels_it() -> None:
    h = _Harness([_box(z) for z in range(1, 4)], open_gate=False)
    await h.call(structure=7, start=1, generation=1)
    await h.call(structure=8, start=3, generation=2)
    assert h.manager.pending == 3 and h.manager.counters.dropped == 3

    cancelled = await h.call(structure=0, generation=3)

    assert not cancelled.superseded and h.manager.pending == 0
    assert h.manager.counters.dropped == 6
    h.gate_open = True
    await h.settle()
    assert h.warmed == []


@pytest.mark.asyncio
async def test_held_and_unreadable_tiles_are_counted_not_queued_and_the_call_is_bounded() -> None:
    h = _Harness([_box(z) for z in range(1, 11)], open_gate=False, max_tiles=3)
    h.held, h.unreadable = {1}, {2}

    result = await h.call(start=1)

    assert (result.tiles_held, result.tiles_queued) == (1, 3)
    assert result.tiles_skipped == 2 + 4  # the unreadable one, and the four past the bound of 3
    h.gate_open = True
    await h.settle()
    assert [ref.section for ref in h.warmed] == [3, 4, 5]
    assert h.manager.counters.done == 3


@pytest.mark.asyncio
async def test_a_queue_with_no_call_for_the_idle_limit_is_dropped() -> None:
    h = _Harness([_box(z) for z in range(1, 4)], open_gate=False, idle=60.0)
    await h.call(start=1)
    h.now = 61.0
    h.gate_open = True

    await h.settle()

    assert h.warmed == [] and h.manager.counters.dropped == 3


@pytest.mark.asyncio
async def test_two_clients_keep_their_own_queues() -> None:
    h = _Harness([_box(z) for z in range(1, 3)], open_gate=False)
    await h.call(client="a", generation=1)
    await h.call(client="b", generation=1)
    assert h.manager.pending == 4


@pytest.mark.asyncio
async def test_an_insert_that_would_evict_is_refused_and_leaves_the_cache_alone() -> None:
    cache = ImageCache(max_memory_bytes=2500, ttl_seconds=60, create_predictor_func=lambda *_args: object())
    key = ("RC1", 1, "TEM", "|Grid", "mosaic", 1)
    await cache.upload_tile((*key, 0, 0), b"x" * 1000, 1024, 1024)
    await cache.upload_tile((*key, 0, 1), b"y" * 1000, 1024, 1024)

    with pytest.raises(CacheFullError):
        await cache.upload_tile((*key, 0, 2), b"z" * 1000, 1024, 1024, evict=False)

    assert await cache.has_tile((*key, 0, 0)) and await cache.has_tile((*key, 0, 1))
    assert not await cache.has_tile((*key, 0, 2))
    await cache.upload_tile((*key, 0, 2), b"z" * 1000, 1024, 1024)  # the normal insert still evicts the oldest
    assert not await cache.has_tile((*key, 0, 0))


@pytest.mark.asyncio
async def test_room_to_warm_needs_headroom_on_the_gpu_tier() -> None:
    cache = ImageCache(max_memory_bytes=10_000, ttl_seconds=60, create_predictor_func=lambda *_args: object(), gpu_max_bytes=100)
    assert await cache.has_room_to_warm()
    cache._gpu_bytes = 90
    assert not await cache.has_room_to_warm()
    cache._gpu_bytes = 10
    cache._gpu_under_pressure_fn = lambda: True
    assert not await cache.has_room_to_warm()


class _Source:
    def __init__(self, cells) -> None:
        self.cells = cells
        self.fetched: List[Tuple[int, int]] = []

    async def can_read(self, annotation_context_id: int, coord: TileRef) -> bool:
        return annotation_context_id == CONTEXT_ID and coord.space == MOSAIC and (coord.row, coord.col) in self.cells

    async def fetch(self, annotation_context_id: int, coord: TileRef) -> Optional[bytes]:
        self.fetched.append((coord.section, coord.row, coord.col))
        return _png()


def _servicer_with(boxes, source) -> object:
    cache = ImageCache(max_memory_bytes=100_000_000, ttl_seconds=60, create_predictor_func=lambda *_args: object())
    target = _servicer(cache, source, TileStore(100_000_000))
    target._locations = SimpleNamespace(structure_bounds=AsyncMock(return_value=("RC1", boxes)))
    return target


async def _settle(target) -> None:
    for _ in range(100):
        await asyncio.sleep(0.01)
        if not target._prefetch.pending:
            break
    await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_the_rpc_warms_the_clients_own_keys_so_a_click_finds_them() -> None:
    source = _Source({(0, 0)})
    target = _servicer_with([_box(5), _box(6)], source)
    grid = _grid(transform="|Grid")
    request = PrefetchCellRequest(
        annotation_context_id=CONTEXT_ID, structure_id=7, grid=grid, start_section=6, generation=1, client_id="viewer-1"
    )

    response = await target.PrefetchCell(request, _context())
    await _settle(target)

    assert (response.locations, response.sections, response.tiles_queued) == (2, 2, 2)
    assert source.fetched == [(6, 0, 0), (5, 0, 0)]
    for section in (5, 6):
        assert await target.image_cache.has_tile(("RC1", section, "TEM", "|Grid", "mosaic", 1, 0, 0))
    status = await target._build_server_status("off", "")
    assert (status.prefetch_queued, status.prefetch_done, status.prefetch_pending) == (2, 2, 0)


@pytest.mark.asyncio
async def test_warming_waits_while_a_stream_is_served() -> None:
    source = _Source({(0, 0)})
    target = _servicer_with([_box(5)], source)
    target._active_streams = 1
    request = PrefetchCellRequest(annotation_context_id=CONTEXT_ID, structure_id=7, grid=_grid(), generation=1)

    await target.PrefetchCell(request, _context())
    await asyncio.sleep(0.05)
    assert source.fetched == [] and target._prefetch.pending == 1

    target._active_streams = 0
    await _settle(target)
    assert source.fetched == [(5, 0, 0)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"annotation_context_id": 0},
        {"grid": _grid(space=VOLUME)},
        {"grid": _grid(downsample=2)},
        {"grid": _grid(channel="TEM[blend=1]")},
        {"grid": _grid(channel="")},
    ],
)
async def test_the_rpc_refuses_a_grid_it_cannot_warm(changes) -> None:
    target = _servicer_with([_box(5)], _Source({(0, 0)}))
    fields = dict(annotation_context_id=CONTEXT_ID, structure_id=7, grid=_grid(), generation=1)
    fields.update(changes)
    ctx = _context()

    await target.PrefetchCell(PrefetchCellRequest(**fields), ctx)

    assert ctx.abort.await_args.args[0] == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.asyncio
async def test_an_unknown_context_is_not_found_and_an_empty_structure_cancels() -> None:
    target = _servicer_with([_box(5)], _Source({(0, 0)}))
    target._locations.structure_bounds.side_effect = LocationError(grpc.StatusCode.NOT_FOUND, "not here")
    ctx = _context()
    await target.PrefetchCell(
        PrefetchCellRequest(annotation_context_id=CONTEXT_ID, structure_id=7, grid=_grid(), generation=1), ctx
    )
    assert ctx.abort.await_args.args[0] == grpc.StatusCode.NOT_FOUND

    ok = _context()
    response = await target.PrefetchCell(PrefetchCellRequest(annotation_context_id=CONTEXT_ID, generation=2), ok)
    assert not response.superseded and not ok.abort.await_args_list

"""The SAM2 model's side of the embedding tiers, on CPU tensors: sizes in real bytes, a host copy that round-trips
exactly, and release dropping the host copy. Needs torch and sam2 (the server image has both); no GPU."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sam2")

from segmentation_server.segmentation_service import _HOST_COPY_ATTR, SegmentationModel  # noqa: E402


class FakePredictor:
    """The predictor state the tiers touch: SAM2ImagePredictor's _features and _orig_hw, and its device."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        self._features = {
            "image_embed": torch.randn(1, 256, 64, 64),
            "high_res_feats": [
                torch.randn(1, 32, 256, 256, dtype=torch.bfloat16),
                torch.randn(1, 64, 128, 128, dtype=torch.bfloat16),
            ],
        }
        self._orig_hw = [(1024, 1024)]
        self._is_image_set = True
        self._is_batch = False

    def reset_predictor(self) -> None:
        self._features = None
        self._is_image_set = False


def _model() -> SegmentationModel:
    model = SegmentationModel.__new__(SegmentationModel)  # the tier methods need no loaded weights
    model.device = torch.device("cpu")
    return model


def test_sizes_are_the_real_tensor_bytes() -> None:
    model = _model()
    predictor = FakePredictor()
    expected = 256 * 64 * 64 * 4 + 32 * 256 * 256 * 2 + 64 * 128 * 128 * 2
    assert model.gpu_bytes(predictor) == expected
    _copy, host_bytes = model.export(predictor)
    assert host_bytes >= expected  # plus the few bytes of shape and format bookkeeping
    assert host_bytes - expected < 1024


def test_a_moved_embedding_comes_back_exactly() -> None:
    model = _model()
    predictor = FakePredictor()
    before = {
        "image_embed": predictor._features["image_embed"].clone(),
        "high": [t.clone() for t in predictor._features["high_res_feats"]],
    }
    host_copy, _bytes = model.export(predictor)
    model.drop_gpu(predictor, host_copy)
    assert predictor._features is None and not predictor._is_image_set
    assert model.gpu_bytes(predictor) == 0

    restored = model.restore(predictor)

    assert restored == model.gpu_bytes(predictor) > 0
    assert torch.equal(predictor._features["image_embed"], before["image_embed"])
    for got, want in zip(predictor._features["high_res_feats"], before["high"]):
        assert torch.equal(got, want) and got.dtype == want.dtype
    assert predictor._is_image_set and predictor._orig_hw == [(1024, 1024)]
    assert getattr(predictor, _HOST_COPY_ATTR) is None


def test_release_drops_the_host_copy() -> None:
    model = _model()
    predictor = FakePredictor()
    host_copy, _bytes = model.export(predictor)
    model.drop_gpu(predictor, host_copy)
    model.release_predictor(predictor)
    assert getattr(predictor, _HOST_COPY_ATTR) is None


def test_restore_without_a_host_copy_is_an_error() -> None:
    with pytest.raises(ValueError):
        _model().restore(FakePredictor())


def _cuda_model(monkeypatch, free: int, reserved: int, allocated: int) -> SegmentationModel:
    """A model whose device reports CUDA memory as given (card free bytes, bytes this process reserves and allocates)."""
    from types import SimpleNamespace

    model = SegmentationModel.__new__(SegmentationModel)
    model.device = SimpleNamespace(type="cuda")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free, 24 * 1024**3))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: reserved)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: allocated)
    return model


GB = 1024**3


def test_pressure_clears_once_dropped_embeddings_are_reusable_blocks(monkeypatch) -> None:
    # Shared card: training holds the rest, so the card's own free figure stays at 0.6 GB. The server dropped its
    # embeddings (blocks stay reserved for reuse): 1.5 GB reserved but unused is room for the next one.
    model = _cuda_model(monkeypatch, free=int(0.6 * GB), reserved=int(3.0 * GB), allocated=int(1.5 * GB))
    assert not model.gpu_memory_under_pressure()


def test_pressure_holds_when_neither_the_card_nor_the_allocator_has_room(monkeypatch) -> None:
    model = _cuda_model(monkeypatch, free=int(0.3 * GB), reserved=int(2.0 * GB), allocated=int(1.8 * GB))
    assert model.gpu_memory_under_pressure()


def test_the_reserve_does_not_scale_with_the_card(monkeypatch) -> None:
    # 1.5 GB free on a 24 GB card is enough: the old reserve (10% of the card, 2.4 GB) called this pressure.
    model = _cuda_model(monkeypatch, free=int(1.5 * GB), reserved=int(2.0 * GB), allocated=int(2.0 * GB))
    assert not model.gpu_memory_under_pressure()


def test_cpu_has_no_pressure() -> None:
    from types import SimpleNamespace

    model = SegmentationModel.__new__(SegmentationModel)
    model.device = SimpleNamespace(type="cpu")
    assert not model.gpu_memory_under_pressure()

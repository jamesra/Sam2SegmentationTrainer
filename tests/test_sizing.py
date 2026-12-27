from unittest import mock

from annotation_crops import sizing


def test_worker_count_is_the_cap_on_a_large_host():
    with mock.patch("os.cpu_count", return_value=32):
        assert sizing.worker_count("t-large", 8) == 8


def test_worker_count_leaves_the_reserved_cores():
    with mock.patch("os.cpu_count", return_value=6):
        assert sizing.worker_count("t-six", 8) == 6 - sizing.RESERVED_CORES


def test_worker_count_is_at_least_one():
    with mock.patch("os.cpu_count", return_value=1):
        assert sizing.worker_count("t-one", 4) == 1
    with mock.patch("os.cpu_count", return_value=None):
        assert sizing.worker_count("t-none", 4) == 1


def test_cache_entries_is_the_cap_when_ram_is_plentiful():
    with mock.patch.object(sizing, "available_ram_bytes", return_value=190 * 1024**3):
        assert sizing.cache_entries("c-large", 256, 3 * 1024**2) == 256


def test_cache_entries_follows_the_ram_share():
    entry = 100 * 1024**2
    available = 20 * entry / sizing.CACHE_RAM_SHARE
    with mock.patch.object(sizing, "available_ram_bytes", return_value=int(available)):
        assert sizing.cache_entries("c-small", 256, entry) == 20


def test_cache_entries_is_at_least_one_and_the_cap_when_unknown():
    with mock.patch.object(sizing, "available_ram_bytes", return_value=1):
        assert sizing.cache_entries("c-tiny", 4, 91 * 1024**2) == 1
    with mock.patch.object(sizing, "available_ram_bytes", return_value=None):
        assert sizing.cache_entries("c-unknown", 4, 91 * 1024**2) == 4


def test_available_ram_is_read_on_this_host():
    value = sizing.available_ram_bytes()
    assert value is None or value >= 0

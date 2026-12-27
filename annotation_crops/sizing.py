"""Pool and cache sizes that follow the host: a smaller machine gets smaller pools and caches.

Each size is the number the code used before (its ``cap``), lowered only when the host cannot carry it, so a large host
behaves as it always did. Two formulas:

* worker pool:  ``max(1, min(cap, cpus - RESERVED_CORES))``
* cache count:  ``clamp(floor(CACHE_RAM_SHARE x available RAM / bytes per entry), 1, cap)``

They change how many threads or entries a process uses, never a result. The first call for each name logs the derived
value, so a run's log says what the host gave it.

ACKNOWLEDGED ARBITRARY (James Anderson, 2026-12-27, q002401): ``RESERVED_CORES`` and ``CACHE_RAM_SHARE`` have no basis
beyond intuition. These formulas are untested in production as of 2026-12-27. A measurement of the gallery's real
memory and CPU use on a smaller host would replace the two numbers; then remove this tag and give them that source.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

RESERVED_CORES = 2
"""Cores a pool leaves free for the web server or the training loop."""

CACHE_RAM_SHARE = 0.05
"""Largest share of the RAM available to the process that one cache may fill."""

_CGROUP_LIMIT = Path("/sys/fs/cgroup/memory.max")
_CGROUP_USED = Path("/sys/fs/cgroup/memory.current")
_MEMINFO = Path("/proc/meminfo")
_KIB = 1024

_logged: set[str] = set()
_logged_lock = threading.Lock()


def _log_once(name: str, message: str, *args: object) -> None:
    with _logged_lock:
        if name in _logged:
            return
        _logged.add(name)
    logger.info(message, *args)


def available_ram_bytes() -> Optional[int]:
    """RAM this process may still use: the container's limit minus its use when it has a limit, else the host's
    available memory. ``None`` when neither can be read (not Linux)."""
    try:
        limit_text = _CGROUP_LIMIT.read_text().strip()
        if limit_text.isdigit():
            return max(0, int(limit_text) - int(_CGROUP_USED.read_text().strip()))
    except (OSError, ValueError):
        pass
    try:
        for line in _MEMINFO.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * _KIB
    except (OSError, ValueError, IndexError):
        pass
    return None


def worker_count(name: str, cap: int) -> int:
    """Workers for the pool ``name``: ``cap`` on a host with at least ``cap + RESERVED_CORES`` cores, fewer on a smaller one."""
    cpus = os.cpu_count() or 1
    workers = max(1, min(cap, cpus - RESERVED_CORES))
    _log_once(name, "%s: %d workers (cap %d, %d cpus, %d reserved)", name, workers, cap, cpus, RESERVED_CORES)
    return workers


def cache_entries(name: str, cap: int, bytes_per_entry: int) -> int:
    """Entries for the cache ``name``: ``cap`` unless :data:`CACHE_RAM_SHARE` of the available RAM holds fewer."""
    available = available_ram_bytes()
    if available is None:
        entries = cap
    else:
        entries = max(1, min(cap, int(CACHE_RAM_SHARE * available) // max(1, bytes_per_entry)))
    _log_once(name, "%s: %d entries (cap %d, %s bytes available, %d bytes per entry)", name, entries, cap, available, bytes_per_entry)
    return entries

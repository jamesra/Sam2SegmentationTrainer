"""The server's package version and the User-Agent it sends on HTTP requests (OData, tiles, Identity).

A named agent lets the volume servers' logs tell this server apart from the gallery and from scripts, which all
use Python's urllib.
"""

from __future__ import annotations

import importlib.metadata


def package_version() -> str:
    """This server's package version, as GetServerStatus reports it and the result cache keys on it."""
    try:
        return importlib.metadata.version("segmentation_server")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


USER_AGENT = f"Sam2Seg/{package_version()}"

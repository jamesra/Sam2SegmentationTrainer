"""
segmentation_server Package

This package provides a server for the segmentation service.
It includes the core segmentation model and the gRPC server implementation.
"""

__all__: list[str] = [
    'serve',
    'SegmentationModel',
]


# Both are imported on first use, so `python3 -m segmentation_server.healthcheck` (the image's HEALTHCHECK) loads
# neither the server nor torch, and runpy does not warn that the module was already imported by the package.
def __getattr__(name: str):
    if name == 'serve':
        from segmentation_server.server import serve
        return serve
    if name == 'SegmentationModel':
        from segmentation_server.segmentation_service import SegmentationModel
        return SegmentationModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

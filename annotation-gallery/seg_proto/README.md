# seg_proto: vendored segmentation stubs for the gallery's converter

Copies of `Segmentation/SAM2/segmentation.proto` and `Common/geometry.proto` from the `gRPC_Protos` submodule, with
their Python stubs. `PROTO_COMMIT` names the submodule commit they were copied from. The stubs import each other
relatively (`from .Common import ...`, `from . import segmentation_pb2`), so the package is used as `seg_proto`.

## Regenerating

After the submodule moves (`git -C gRPC_Protos log -1`), regenerate in any container that has `grpcio-tools`, e.g. the
segmentation server's (`viking-segmentation-latest-1`; its Python is `python3`). From the repo root:

```
docker exec <container> rm -rf /tmp/sp
docker exec <container> mkdir -p /tmp/sp/Common
docker cp gRPC_Protos/Segmentation/SAM2/segmentation.proto <container>:/tmp/sp/
docker cp gRPC_Protos/Common/geometry.proto <container>:/tmp/sp/Common/
docker exec -w /tmp/sp <container> python3 -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. segmentation.proto Common/geometry.proto
docker exec -w /tmp/sp <container> sed -i -e "s/^from Common import/from .Common import/" -e "s/^import segmentation_pb2 as/from . import segmentation_pb2 as/" segmentation_pb2.py segmentation_pb2_grpc.py
```

Then copy `segmentation.proto`, `segmentation_pb2.py`, `segmentation_pb2_grpc.py`, `Common/geometry.proto` and
`Common/geometry_pb2.py` back over the files here (run `docker cp` from PowerShell, or with `MSYS_NO_PATHCONV=1` in Git
Bash). Update `PROTO_COMMIT` and run the gallery tests. The gallery image installs unpinned `grpcio`/`protobuf`, which
must be at least the `GRPC_GENERATED_VERSION` and protobuf version the stubs name.

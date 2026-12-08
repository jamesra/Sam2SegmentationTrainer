# seg_proto: vendored segmentation stubs for the gallery's converter

Copies of `Segmentation/SAM2/segmentation.proto` and `Common/geometry.proto` from the `gRPC_Protos` submodule, with
their Python stubs. `PROTO_COMMIT` names the submodule commit they were copied from. The stubs import each other
relatively (`from .Common import ...`, `from . import segmentation_pb2`), so the package is used as `seg_proto`.

## Regenerating

After the submodule moves (`git -C gRPC_Protos log -1`), regenerate in a throwaway container of any image that has
`grpcio-tools`, e.g. the segmentation server's (`viking-segmentation-server:latest`; its Python is `python3`), never in
a running server. Save this as `regen.sh` in a scratch folder:

```
set -e
mkdir -p /tmp/sp/Common && cd /tmp/sp
cp /repo/gRPC_Protos/Segmentation/SAM2/segmentation.proto .
cp /repo/gRPC_Protos/Common/geometry.proto Common/
python3 -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. segmentation.proto Common/geometry.proto
sed -i -e "s/^from Common import/from .Common import/" -e "s/^import segmentation_pb2 as/from . import segmentation_pb2 as/" segmentation_pb2.py segmentation_pb2_grpc.py
cp segmentation.proto segmentation_pb2.py segmentation_pb2_grpc.py /repo/annotation-gallery/seg_proto/
cp Common/geometry.proto Common/geometry_pb2.py /repo/annotation-gallery/seg_proto/Common/
```

and run it from the repo root in PowerShell (or with `MSYS_NO_PATHCONV=1` in Git Bash):

```
docker run --rm -v "${PWD}:/repo" -v <scratch folder>:/s --entrypoint bash viking-segmentation-server:latest /s/regen.sh
```

Then update `PROTO_COMMIT` and run the gallery tests. The gallery image installs unpinned `grpcio`/`protobuf`, which
must be at least the `GRPC_GENERATED_VERSION` and protobuf version the stubs name.

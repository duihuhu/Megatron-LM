"""Validate the optional host-memory transport before starting native workers."""
import os


def validate_transport(use_rdma, *, gdr=False, scheme="checkpoint"):
    backend = os.environ.get("CKPT_RDMA_BACKEND", "verbs")
    if backend not in ("verbs", "libfabric"):
        raise ValueError("CKPT_RDMA_BACKEND must be verbs or libfabric")
    if backend == "libfabric":
        if not use_rdma:
            raise ValueError("CKPT_RDMA_BACKEND=libfabric requires --use-rdma")
        if gdr:
            raise ValueError(
                f"{scheme}: the libfabric backend currently accepts host memory only; "
                "GPU/GDR buffers require FI_HMEM support."
            )

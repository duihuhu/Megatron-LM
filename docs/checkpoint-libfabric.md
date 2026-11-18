# Checkpoint transport over libfabric

The existing verbs path remains the default. `CKPT_RDMA_BACKEND=libfabric`
selects the shared host-memory transport in `fabric_transport.{h,cpp}`.
Keep `--use-rdma` in the training command: it selects the native fast-network
path; the environment variable chooses its implementation.

## Current support

| Scheme | Host transport | Training support in this change |
| --- | --- | --- |
| BasicEC | Save and recovery channels | CPU checkpoint buffers |
| ECCheck | XOR, P2P and recovery step 6 | CPU checkpoint buffers |
| Gemini Replicas | Multiple peers/channels and directed recovery I/O | CPU checkpoint buffers; omit `--gemini-replicas-gdr` |
| Concord | Contiguous, scatter and prepared native receives | Training entry rejects libfabric: the current manager requires GPU/GDR buffers |

Concord needs FI_HMEM CUDA registration and GPU completion/visibility handling
before its existing training path can use EFA. Merely reporting GDR available
would allow GPU addresses into host registrations, so this change rejects that
configuration before native initialization. Native CPU transport tests do not
establish Concord training support.

## Build on Linux

Install libfabric development files, or use the AWS EFA installation already
present on the host/container. The headers and runtime must come from the same
installation. Existing ISA-L, verbs, Boost, PyTorch and CUDA build dependencies
remain required by the native source files.

```bash
cd megatron/core/dist_checkpointing/strategies
export CKPT_WITH_LIBFABRIC=1
# AWS installer location; omit this for a system pkg-config installation.
export CKPT_LIBFABRIC_PREFIX=/opt/amazon/efa
python setup_simple_basic_ec.py build_ext --inplace --force
python setup_simple.py build_ext --inplace --force
python setup_simple_concord.py build_ext --inplace --force
bash build_gemini_replicas.sh
```

`CKPT_WITH_LIBFABRIC=auto` (default) uses pkg-config or the explicit prefix when
available; `0` compiles a small unavailable-backend stub. Explicit `1` fails if
the development installation cannot be discovered. Use `--force` when changing
build flags/prefixes because setuptools does not track environment changes.
Selecting libfabric at runtime without compiling it raises an error.

## Select EFA

Apply the same environment and backend to every rank before starting Python:

```bash
export CKPT_RDMA_BACKEND=libfabric
export FI_PROVIDER=efa
export FI_EFA_FORK_SAFE=1
fi_info -p efa -t FI_EP_RDM
# Use domain names from the actual fi_info output, never TCP interface names.
export CKPT_FABRIC_DOMAINS='domain0,domain1,domain2,domain3'
export CKPT_FABRIC_RANKS_PER_DOMAIN=2
# Keep the existing launch command, --use-rdma, and optional --async-save.
```

Replace the four example domain names with the values returned on each host.
On an eight-rank P4d this maps LOCAL_RANK 0–1 to the first EFA, 2–3 to the
second, etc. `CKPT_FABRIC_DOMAIN` overrides the list with one exact domain.
Without either setting, the first matching domain is selected. A process uses
one domain; this is not four-NIC aggregation within a single rank.

TCP control IPs remain configured by each strategy's existing IP list. EFA-only
interfaces need no IP; they are selected by fabric domain rather than by
matching the control IP to an InfiniBand device. Endpoint addresses are exchanged
over the existing TCP connections using a versioned handshake. Payloads use
ordinary EFA RDM `fi_send`/`fi_recv`, not `efa-direct` or RC QPs. The normal EFA
provider supplies reliable ordered large-message transport over SRD; see the
[provider manual](https://ofiwg.github.io/libfabric/main/man/fi_efa.7.html).

The transport defaults `FI_EFA_FORK_SAFE=1` before its first EFA lookup when the
variable is unset. Set it in the launcher as shown so earlier NCCL/libfabric
initialization also sees it. Legacy fork-safe configurations and explicitly
allocated huge pages can conflict; the shared checkpoint allocator therefore
uses ordinary pages with the existing pin-memory setting for this backend. See the
[EFA provider documentation](https://github.com/ofiwg/libfabric/blob/main/man/fi_efa.7.md).

## Ownership and asynchronous saves

Each process shares a fabric/domain and registered buffer pool. Each logical
channel has an endpoint and separate TX/RX completion queues. Native workers
drive CQ progress and retain request/MR ownership until completion. EAGAIN is
retried with progress; CQ errors and completion/handshake timeouts raise. The
timeout is `CKPT_FABRIC_TIMEOUT_SECONDS` (default 180 seconds). Existing native
TCP size/ACK/tag waits retain their original behavior; this is not a failure
replacement controller or an overall job watchdog.
If the provider refuses endpoint closure during cancellation, the process
terminates because outstanding DMA would make buffer reuse unsafe.

The existing whole-save thread still overlaps the next forward/backward pass,
then joins before the next optimizer step. No additional checkpoint snapshot or
Python async layer is introduced. Concord scatter transfers use direct contiguous
chunks where possible and one bounded chunk of CPU staging across segment
boundaries; they never concatenate the whole checkpoint.

## CPU regression tests

Build the modules with libfabric, then from the repository root:

```bash
FI_PROVIDER='tcp;ofi_rxm' bash tests/test_fabric_transport.sh
```

This exercises real libfabric between independent CPU processes: three parallel
channels, zero and >64 MiB payloads, registration lifetime, version mismatch,
closed bootstrap, receive length mismatch, bounded missing-payload timeout,
four-rank Gemini multichannel reuse, Concord dedicated/tagged/prepared/scatter
channels, and BasicEC/ECCheck three-generation async saves, ordinary reload and
remote file-write failure propagation. CUDA scheduling/pinned allocations are
emulated in the existing save/load tests. The Concord tagged test explicitly
enables the existing experimental shared-lane option only inside its workers.

The CPU/TCP tests do not verify AWS EFA bandwidth, GPU/GDR transport or actual
multi-host communication. Those require the reserved P4d instances.

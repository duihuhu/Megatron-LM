# Concord

Fault-tolerant checkpointing for large-model training, built on [Megatron-LM](https://github.com/NVIDIA/Megatron-LM).

This repository keeps Megatron's training stack and replaces the NVIDIA-facing documentation with the checkpoint / recovery work in this tree. The current schemes are:

| Scheme | Flag | Placement | Coding |
| --- | --- | --- | --- |
| Concord | `--use-concord` | POA stripes over node groups of size `n` | Reed–Solomon `(n, n-2)` |
| ECCheck | `--use-eccheck` | Node-aware 4-rank groups  | ISA-L Reed–Solomon `(4, 2)` |
| BasicEC | `--use-basic-ec` | Round-robin RS groups | ISA-L Reed–Solomon `(k+2, k)` |
| Gemini Replicas | `--use-gemini-replicas` | Round-robin replicas | Replication (`--gemini-replicas-num`) |

At most one of the four legacy schemes may be enabled: Concord, ECCheck, BasicEC, or Gemini Replicas.

## What Concord does

Concord precomputes a POA table for each supported node-group size and loads the selected table into memory at initialization. Each row represents one stripe and records the nodes that store its data and parity blocks. Checkpoint blocks are assigned by scanning these rows in a fixed order, ensuring that blocks in the same stripe reside on different nodes while original blocks remain local. Concord retains the table and block-layout metadata throughout execution and stores the information needed to reproduce the mapping with the checkpoint, allowing saving and recovery to use identical placement decisions without runtime coordination.

Save and recovery both go through RDMA. A layer is flattened into fixed-size blocks, encoded into stripes, and written as per-rank metadata plus per-stripe shards. Hardware recovery reconstructs a failed rank from surviving source and parity blocks in the same POA group (at most two failed node-slots per group). Optional async parity, layer-exchange encode, GPUDirect RDMA, and overlap of recovery with the first training steps are available on the Concord path.

## Layout

```
megatron/training/
  concord_legacy.py          Concord save / load / recovery
  eccheck_legacy.py          ECCheck save / load / recovery
  basic_ec_legacy.py          BasicEC save / load / recovery
  gemini_replicas_legacy.py  Gemini replica save / load / recovery
  legacy_async_save.py      shared thread-based save/commit/update gate
  checkpointing.py           scheme dispatch
  arguments.py               CLI flags

megatron/core/dist_checkpointing/strategies/
  concord_manager.py         POA grouping, stripe plans, RDMA buffers
  concord_native.cpp         RS encode / decode and RDMA
  poa_n4.txt  poa_n8.txt     offline POA tables
  setup_simple_concord.py    Concord native build
  setup_simple.py            ECCheck native build
  setup_simple_basic_ec.py    BasicEC native build
  build_gemini_replicas.sh  Gemini Replicas native build

pre-tests/gpt2/para_a800/
  {2.7B,7B,10B,14B,20B}-4nodes/   per-scheme launch scripts
  run_10b_save_sweep.sh           save sweep driver
  run_10b_inprocess_sweep.sh      in-process recovery sweep driver
```

## Native modules

Each scheme has a pybind11 extension. Build them in `megatron/core/dist_checkpointing/strategies`:

```bash
cd megatron/core/dist_checkpointing/strategies
python3 setup_simple_concord.py build_ext --inplace
bash build_clean.sh            # ECCheck
bash build_clean_basic_ec.sh    # BasicEC
bash build_gemini_replicas.sh  # Gemini Replicas
```

Dependencies: PyTorch, pybind11, Boost.Asio, ISA-L, libibverbs / rdmacm, and CUDA for GPUDirect paths.

## Running

The four-node A800 scripts under `pre-tests/gpt2/para_a800/` are the current entry points. On each node:

```bash
# save
./pre-tests/gpt2/para_a800/14B-4nodes/test_concord.sh <node_rank> save

# software in-process recovery
./pre-tests/gpt2/para_a800/14B-4nodes/test_concord.sh <node_rank> inprocess_sw

# hardware in-process recovery (one or two failures)
./pre-tests/gpt2/para_a800/14B-4nodes/test_concord.sh <node_rank> inprocess
./pre-tests/gpt2/para_a800/14B-4nodes/test_concord.sh <node_rank> inprocess2
```

The same `save | inprocess_sw | inprocess | inprocess2` modes exist for `test_eccheck.sh`, `test_basic_ec.sh`, `test_gemini_2.sh`, and `test_gemini_3.sh`.

### Gemini asynchronous save

Gemini Replicas supports `--async-save` with `--use-gemini-replicas-optimized`
and `--ckpt-format torch`. A save starts after an iteration's optimizer and
scheduler updates. The next iteration's forward/backward overlaps the complete
save; before its optimizer update (including layer-wise updates), every rank
waits for the previous save and commits its completion. Repeated/direct saves,
checkpoint loads and normal shutdown also drain pending work.

Weights and Adam tensors remain shared until that update gate. Only metadata,
RNG/rerun state and registered model buffers are captured at submission. Existing
pack/receive buffers are still required; there is no additional full parameter
snapshot. FP8 is rejected because it can modify parameter-associated state in
forward/backward. Save collectives and completion polling use separate Gloo
groups, while payload transfer retains the configured RDMA/GDR or ASIO path.
The timeout follows `--distributed-timeout-minutes`. Background errors propagate
to all ranks; only globally completed saves advance the latest tracker.

Rebuild the **replica** native module after updating the C++ GIL bindings:

```bash
bash megatron/core/dist_checkpointing/strategies/build_gemini_replicas.sh
```

On each of the four nodes, for example:

```bash
GEMINI_ASYNC_SAVE=1 ./pre-tests/gpt2/para_a800/14B-4nodes/test_gemini_2.sh <node_rank> save --train-iters 5
```

The five `*-4nodes/test_gemini_2.sh` launchers accept this environment variable
or an explicit `--async-save`. In async mode they save every configured
checkpoint instead of enabling the benchmark's penultimate-iteration-only disk
writes. Successful completion logs include the iteration, background duration
and foreground wait duration. GPU/NIC/memory contention may still slow training.

CPU regression tests (including three generations of real main/replica files
and two-process Gloo communication concurrent with training collectives):

```bash
python tests/test_gemini_async_save.py
bash tests/test_gemini_async_launchers.sh
```

These tests emulate CUDA scheduling and native payload transport; a real
multi-GPU/RDMA training and recovery run is still required for deployment.

### Concord asynchronous save

Concord also supports `--async-save --use-concord --ckpt-format torch` with the
same single-flight/update-gate policy. Its worker owns the complete SOURCE,
all parity indexes and metadata save. Deferred parity transmission, file writes and buffer ownership all
finish inside that worker before it can commit; the separate save-side
`--concord-async-parity` mode must be disabled. Passing both flags is rejected.
Recovery-side async parity repair is a separate option.

Save collectives (including layer-size/configuration and metadata exchanges)
use the dedicated save group. Completion polling uses its own control group.
The optimizer gate, loads, repeated saves and normal exit drain the full job.
As for Gemini, parameters/Adam tensors stay shared until the update gate, with
only mutable buffers and small state captured at submission; FP8 is rejected.

Rebuild the Concord extension after updating its native GIL bindings:

```bash
cd megatron/core/dist_checkpointing/strategies
python3 setup_simple_concord.py build_ext --inplace
cd ../../../..
```

On each node, from the repository root:

```bash
CONCORD_ASYNC_SAVE=1 ./pre-tests/gpt2/para_a800/14B-4nodes/test_concord.sh <node_rank> save --train-iters 5
```

The five four-node Concord launchers also accept an explicit `--async-save`.
Whole-save async disables the launchers' default detached parity flag and
penultimate-only disk writes, so every scheduled checkpoint is persisted.
The repository directory is resolved relative to the script (or `MEGATRON_ROOT`).

```bash
python tests/test_concord_async_save.py
bash tests/test_concord_async_launchers.sh
```

The CPU test executes real save/source-load/file-format code with four Gloo
processes and emulated native transport/RS encoding. It checks three generations,
the stripe and layer-exchange paths (including streaming encode), P2-delay
backpressure, P2 errors without commit, concurrent training collectives
and reconstruction of both data erasures from P1/P2 files. It does not validate
actual CUDA/RDMA execution or native throughput.

### BasicEC and ECCheck asynchronous save

Both schemes accept `--async-save --ckpt-format torch`. The complete D2H,
encoding, network transfer, main/block writes and metadata save run in one
background job. Forward/backward may overlap that job; the next optimizer
update waits for global completion. Loads, repeated saves and normal exit also
drain pending saves. Parameter/Adam storage stays shared; small mutable state
and model buffers are captured at submission. FP8 is rejected.

Rebuild the native extensions before enabling async save:

```bash
bash megatron/core/dist_checkpointing/strategies/build_clean_basic_ec.sh
bash megatron/core/dist_checkpointing/strategies/build_clean.sh
```

The five four-node launchers and the 335M A800 launchers accept an explicit
`--async-save`, or the corresponding environment switch:

```bash
BASIC_EC_ASYNC_SAVE=1 bash pre-tests/gpt2/para_a800/14B-4nodes/test_basic_ec.sh <node_rank> save --train-iters 5
ECCHECK_ASYNC_SAVE=1 bash pre-tests/gpt2/para_a800/14B-4nodes/test_eccheck.sh <node_rank> save --train-iters 5
```

Async mode writes every scheduled checkpoint instead of only the penultimate
iteration. The 335M launchers support ordinary `load` and Slurm allocation UUIDs.
Tests use four CPU/Gloo processes and the real native TCP encoders/transports:

```bash
python tests/test_ec_async_save.py
bash tests/test_ec_async_launchers.sh
```

They compare three generations of tensor payloads and block files byte for byte
against synchronous saves, and check restored metadata,
normal reconstruction, frozen metadata/RNG/buffers, concurrent training
collectives, backpressure and remote write failures without advancing the tracker.
CUDA scheduling and pinned allocations are emulated; CUDA/RDMA execution and
throughput require a GPU run.

### Slurm smoke tests

The runners under `pre-tests/gpt2/a800/` use four distinct GPU UUIDs supplied
by `SLURM_EXEC_GPU_UUIDS` inside a Slurm Docker-exec allocation. They simulate
four one-GPU nodes on one physical host and write live `status.json`, per-rank
logs and command records under `--run-dir`.

```bash
python pre-tests/gpt2/a800/run_gemini_4nodes_slurm.py --run-dir logs/gemini-smoke
python pre-tests/gpt2/a800/run_concord_4nodes_slurm.py --run-dir logs/concord-smoke
python pre-tests/gpt2/a800/run_ec_async_4nodes_slurm.py --run-dir logs/ec-smoke
```

The EC runner saves five generations for each scheme, loads iteration 5 and
resumes through iteration 6. It removes older committed generations as training
progresses and retains the final checkpoint in `/dev/shm`. Use `--schemes basic_ec`
or `--schemes eccheck` to run either scheme separately. Training metrics are
checked on the final pipeline rank; checkpoint-load messages are checked on rank 0.

The separate Gemini/Concord load runner expects iteration 5 to be the only
retained generation. Pass both checkpoint roots explicitly:

```bash
python pre-tests/gpt2/a800/run_checkpoint_load_4nodes_slurm.py \
  --run-dir logs/checkpoint-load-smoke \
  --gemini-checkpoint /dev/shm/gemini-async-4nodes-<save_job_id> \
  --concord-checkpoint /path/to/local/checkpoints/concord-async-4nodes-<save_job_id>
```

Add `--cleanup-after-load` to remove those two named checkpoint directories
after both loads and resumed iterations pass. These checks validate save/load
integration on one host; cross-host network performance requires a separate run.

Sweep drivers (default schemes: `gemini2 gemini3 concord eccheck basic_ec`):

```bash
MODEL_SIZE=14B ./pre-tests/gpt2/para_a800/run_10b_save_sweep.sh
MODEL_SIZE=14B ./pre-tests/gpt2/para_a800/run_10b_inprocess_sweep.sh
```

Useful environment variables:

| Variable | Meaning |
| --- | --- |
| `CONCORD_INTERFACE` | RDMA / control-plane NIC |
| `CONCORD_N` / `--concord-n` | POA group size |
| `CONCORD_TABLE_DIR` / `--concord-table-dir` | directory of `poa_n{N}.txt` |
| `CONCORD_GDR` | `1` to enable GPUDirect RDMA on save |
| `CONCORD_ASYNC_PARITY` | `1` to send P2 in the background after encode |
| `RDMA_HCA_PROFILE` | `full`, `half`, or `quarter` NIC binding |

## Concord flags

```
--use-concord
--concord-n 4
--concord-table-dir megatron/core/dist_checkpointing/strategies
--concord-layer-exchange-encode
--concord-gdr
--concord-async-parity
--use-concord-hardware-failure
--concord-failed-ranks 0,1,2,3,4,5,6,7
--concord-recovery-async-parity
--concord-async-recovery-forward
--ft-inprocess-recovery-benchmark
```

`--concord-n` must divide the number of nodes. The manager loads `poa_n{n}.txt` (or `--concord-table-path`) once, compiles per-stripe descriptors, and reuses them for save and recovery.


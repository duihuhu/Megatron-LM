# Four-node Aliyun L20 EC experiments

The active cluster is Hangzhou zone B (`cn-hangzhou-b`): four
`ecs.ebmgn8is.32xlarge` hosts, eight L20 GPUs and two eRDMA devices per host.
The default matrix compares BASICec, ECCheck and Concord on the nominal 10B,
14B and 20B models. Dimensions follow `para_a800`; model names are labels from
that directory, rather than freshly calculated parameter counts.

| Model | Layers | Hidden | Attention heads | TP | PP | DP |
| --- | --- | --- | --- | --- | --- | --- |
| 10B | 40 | 4800 | 40 | 8 | 4 | 1 |
| 14B | 40 | 5120 | 40 | 8 | 4 | 1 |
| 20B | 64 | 5120 | 40 | 8 | 4 | 1 |

All runs default to sequence length **1024**, GPT-2 vocabulary **50,257**,
micro-batch **4**, global batch **32**, and all **32 GPUs**. Sequence parallelism
is enabled with TP > 1. The vocabulary file is validated on the controller and
each host. Megatron's normal TP/GPU padding produces an embedding vocabulary
of **51,200** at TP=8; it does not add real tokenizer tokens. Both values are
recorded in `configuration.json`.

Adam and the LR settings follow `para_a800`: LR 0.00005, minimum LR 0.00001,
cosine decay, decay iterations 320000, warmup fraction .05, weight decay .01,
clip grad 1. The existing Aliyun **BF16** default is retained consistently across
schemes. Use `--precision fp16` for the reference scripts' FP16 mode, with their
dynamic loss-scale settings. Inputs are mock GPT data, not validation-set
quality measurements (`--eval-iters 0`).

## Review and run

```powershell
cd D:\CodeField\Megatron-LM
# No SSH, SFTP, compilation or GPU jobs: inspect all 36 default cases first.
python pre-tests/gpt2/aliyun_l20/cluster.py run --dry-run --plan-file local/aliyun-l20-20261118-b/ec-plan.json

# SFTP source snapshot, SHA-256 verification, dataset helper and all three EC builds.
python pre-tests/gpt2/aliyun_l20/cluster.py prepare

# Three models x (one training baseline + three synchronous EC schemes), repeated 3 times.
python pre-tests/gpt2/aliyun_l20/cluster.py run --run-id ec-resources-sl1024-mbs4-01

# One repeat of all nine EC save combinations, without training-only baselines.
python pre-tests/gpt2/aliyun_l20/cluster.py run --run-id ec-save-01 --variants sync --repeats 1

# Compare whole-save sync/async: 63 cases including one baseline per model/repeat.
python pre-tests/gpt2/aliyun_l20/cluster.py run --run-id ec-sync-async-01 --variants baseline sync async

# A single configuration; test readiness before launching the full matrix.
python pre-tests/gpt2/aliyun_l20/cluster.py run --run-id ec-10b-smoke-01 --models 10b --schemes basic_ec --variants sync --repeats 1 --train-iters 6 --warmup 2
```

`--models`, `--schemes`, `--variants` and `--repeats` select independent axes.
Use `--layers`, `--hidden`, `--heads`, `--tensor-parallel`,
`--pipeline-parallel`, `--global-batch`, `--seq-length`, `--micro-batch` and
`--gpus` to override defaults. Invalid world/TP/PP, head, layer, batch and
vocabulary combinations fail before SSH. All cases run sequentially with new
worker processes and isolated log/checkpoint paths. Every invocation needs a
new run ID. Existing checkpoint directories are never reused.

The former small Gemini smoke remains available:

```powershell
python pre-tests/gpt2/aliyun_l20/cluster.py prepare --models 335m --schemes gemini --gpus 4
python pre-tests/gpt2/aliyun_l20/cluster.py run --run-id gemini-small-01 --models 335m --schemes gemini --gpus 4 --global-batch 64 --variants baseline sync async --repeats 1 --train-iters 6 --warmup 2
```

## Coding and network settings

BASICec uses RS(k=2), ECCheck uses rig remap offset 2, and Concord uses n=4
with the checked-in `poa_n4.txt`. All three save embeddings separately and
include optimizer state. Concord's separate async-P2 mechanism is disabled:
each measured save includes complete parity transfer. The `async` variant uses
`--async-save` and waits for the previous complete save before the next
optimizer update. `--communication-priority` is opt-in and applies only to
Gemini/Concord async cases; it is not added to BASICec or ECCheck.

Checkpoint transport is verbs/eRDMA with host buffers. Training uses
`NCCL_IB_HCA=erdma_0,erdma_1`, IPv4 GID index 1, `NCCL_PROTO=Simple`, and
`NCCL_NET_GDR_LEVEL=0`. Simple retains the verified workaround for the installed
software stack. GPUs 0-3 select eth0/erdma_0, GPUs 4-7 select eth1/erdma_1.
Concord's native initialization still requires `nvidia_peermem`, even with
host-buffer saves; it was present on all four new hosts during preflight.

CPU placement follows the reference scripts: eight physical cores and their
SMT siblings per GPU/rank, with a 16-worker encoding pool. The launcher derives
CPU IDs from `lscpu` and the allowed affinity, then binds before importing
PyTorch. ECCheck's encoding and XOR pools share that rank's CPU set. Every
scheme and the baseline use the same placement and OMP/MKL thread count 1.
Unexpected topology fails explicitly; `--no-cpu-bind` disables this policy for
debugging. Affinity is included in each rank's configuration event.

## Writes, timing and logs

The short save-to-HW run selected on 2026-11-18 uses five training iterations
and five HW cycles in the same job:

```powershell
python pre-tests/gpt2/aliyun_l20/cluster.py run --run-id UNIQUE --save-hw --schemes basic_ec concord --variants sync --repeats 1 --train-iters 5 --warmup 1 --recovery-repeat 5
```

Iterations 2–3 are measured, iteration 4 writes, and iteration 5 is the excluded
post-write training iteration. In combined mode the HW hook disables further
saves at the end of iteration 5, so there are four save calls. HW means exclude
cycle 1 and use cycles 2–5; HW cycle duration includes the subsequent complete
training step. This is in-process state-loss simulation, without process restart.
The controller updates `INDEX.md`, `index.json`, and `index.csv` within the run,
plus the root `EXPERIMENT_INDEX.md` pointer.

ECCheck uses repaired coding layout `rs2-parity-v3`. Save, SW and five repeated
HW1 CPU/TCP byte round trips passed; four-node 10B/14B save/HW1 runs completed.
The 20B save stage completed; its first HW1 setup failed RDMA registration
after HugeTLB fallback at 384 GiB/host. A separate 20B HW1-only retest (run10), using existing files and 512 GiB/host,
completed five cycles. Its timings and memory peak are linked separately; it
retains no save buffers. Historical runs 03/08 failed and are excluded from the
repaired comparison. Old-layout checkpoints must be regenerated. HW2 is not
being tested and remains unvalidated. See `ECCheck_DIAGNOSIS.md` for defects,
ISA-L GFNI table compatibility, buffer ownership and validation coverage.

The initial runs reserve 256 GiB each in 2 MiB HugeTLB pages (128 GiB per NUMA
node), leaving approximately 738 GiB ordinary MemAvailable. Concord 20B HW
exceeded that pool and failed MR registration, so the 20B comparison is repeated
for both schemes at 384 GiB per host (192 GiB per NUMA node), leaving about
607 GiB ordinary MemAvailable. The ECCheck HW1-only retest temporarily used 512 GiB, leaving 273–279 GiB
ordinary MemAvailable with its preserved checkpoint. Concord save optimization
tests restore the original per-model policy: 256 GiB for 10B/14B, 384 GiB for
20B. The current host setting after the Concord sweep is 384 GiB. Formal 10B
and 14B results retain the 256 GiB policy; 20B uses 384 GiB.
Both eRDMA
devices per host separately passed three simultaneous 48 GiB HugeTLB MR
registrations. This addresses the ordinary-page registration failure; it does
not establish ECCheck recovery correctness. `MEGATRON_HUGEPAGE_LOG=1` records
actual HugeTLB allocation and fallbacks. Memory accounting includes used private
HugeTLB pages, not the unused reserved pool. Reservation details are copied to
each run's `hugepage-policy.json`; no persistent sysctl setting was added.

Defaults are 42 iterations: 1-10 warm up; 11-40 are measured; 41 writes exactly
one checkpoint generation; 42 is excluded because it can include the previous
async file-write tail. Other saves still pack, copy D2H, encode and transfer
parity, but skip file writes. Checkpoints are isolated under
`/dev/shm/tfm-aliyun-l20/<run-id>/<model>/repeat-NN/<scheme>/<variant>`.
The controller verifies the single generation and records its file count/bytes,
then removes only that case's checkpoint directory by default. This prevents
the large matrix from accumulating tmpfs files. Use `--keep-checkpoints` to
retain the verified generation. These are tmpfs checkpoints,
not persistent-storage bandwidth measurements.

Live SSH logs, per-node downloads and status are kept under
`logs/aliyun-l20/<run-id>/<model>/repeat-NN/<scheme>/<variant>/`.
`configuration.json` records the exact matrix and launch arguments;
`summary.json` contains per-model/repeat/scheme timing summaries. A baseline
is run once per model/repeat and shared by the scheme comparisons.

Metrics are host wall times, taking the maximum rank duration per measured
iteration, then mean/median/min/max: `cycle_s`, `train_step_s`,
`train_without_gate_s`, `gate_wait_s`, `save_service_s`, `save_frontend_s`.
Cycle time includes foreground saves; the Megatron iteration timer alone does
not. Timing wrappers dispatch to the selected scheme's actual save function.
Resource profiling is enabled by default (`--no-profile-resources` disables it).
`encode_cpu` events measure RS worker task bodies using
`CLOCK_THREAD_CPUTIME_ID`; ECCheck's XOR workers have separate counters.
Queue sleeps and network threads are outside these scopes. Dispatch wall time
includes pool wakeup, planning and completion. `encoding_cpu` in the summary
reports summed cluster/worst-node CPU core-seconds per measured save and the
weighted average active-pool core count/utilization (16 workers per pool).
These are scheduled CPU-time measurements, not arithmetic-unit efficiency.
`hardware_recovery.encoding_cpu` applies the same definition to HW cycles 2–5,
including decode tasks where they share the RS pool. This is not whole-host CPU
utilization. Combined results and exact run/allocation-policy provenance are in
`logs/aliyun-l20/RESULTS.md` and `RESULTS.json`.

The separate per-node launcher samples rank processes every 200 ms by default
(`--memory-sample-interval`). `resources.jsonl` records each sample and its scan
duration. Memory is the sum of rank PSS plus Private_Hugetlb within one sample
cycle: explicit HugeTLB pages are missing from normal PSS, while transparent
huge pages are already included. Final checkpoint file mappings are excluded
by the exact case path; ordinary unmapped tmpfs file pages are not process PSS
to begin with. Runtime shared buffers, pinned/D2H/parity/receive memory remain
included. Unexpected Shared_Hugetlb causes an explicit accounting error rather
than silently double counting shared huge pages.

`host_memory` reports each node's sampled peak from initialization until the
first file-writing save starts, its whole-run peak, and the worst node's peak.
With baselines, it also reports node-by-node differences of matched sampled
peaks; these are estimates of additional footprint, not allocation attribution.
User-space rank residency is measured, not all kernel/network-driver memory.
Peaks shorter than the sampling interval can be missed. Individual rank peaks
from different times are never added together.

Ctrl+C/timeout signals a STOP file for only the current case and terminates its
own process group. Logs are downloaded even after a failed case. It does not
kill arbitrary GPU jobs or clean up other experiments' checkpoints. Successful
cases clean only their own verified checkpoint directory as described above.

## Hosts and SFTP

| Rank / profile suffix | Instance ID | Public IP | eth0 private IP |
| --- | --- | --- | --- |
| 0 | i-bp1gb65hbmh95i3hglm3 | 120.26.174.7 | 172.29.145.32 |
| 1 | i-bp1gb65hbmh95i3hglm4 | 8.136.228.179 | 172.29.145.34 |
| 2 | i-bp1gb65hbmh95i3hglm5 | 121.41.193.23 | 172.29.145.29 |
| 3 | i-bp1gb65hbmh95i3hglm6 | 218.244.144.71 | 172.29.145.28 |

SFTP profiles `aliyun-l20-0` through `aliyun-l20-3` point to the managed isolated
repository in `cluster.json`. The default `hucc` profile is preserved.
`Upload Project To All Profiles` includes hucc; `prepare` targets exactly these
four Aliyun hosts. Existing `/workspace/Megatron-LM` checkouts are untouched.
The old zone K configuration is backed up in `local/aliyun-l20-20261118-b/`.
Historical `logs/gemini-l20/` results retain their original configurations and
must not be attributed to the current model matrix.

## Concord save buffer optimization

`ConcordManager.ensure_layer_exchange_buffers` now allocates `remote_layer_bufs`
and `zero_block` only when `_prepare_layer_exchange_network` actually selects
that path. Ordinary stripe saves do not allocate those buffers. Existing receive
and parity storage remains available, and exchange mode allocates/registers its
storage once per layer on first use. Layer resize creates a new lazy buffer set.

The CPU tests cover no-exchange allocation, lazy registration/reuse/resize and
complete saved SOURCE/P1/P2 content across three generations with both save
paths. Four-node performance validation runs only Concord synchronous save:
run11 for 10B/14B at 256 GiB HugeTLB per host, run12 for 20B at 384 GiB. Each job
uses five training iterations and writes exactly one generation at iteration4;
measurements use iterations2–3, excluding file writing. Historical HW results
are retained separately and do not validate or measure the optimized HW path.
See `logs/aliyun-l20/CONCORD_SAVE_OPTIMIZATION.json` and the appended comparison
in `RESULTS.md` for exact values and source/log provenance.

# AWS p4d: 14B saving P2 overlap

The booked capacity block is `cr-00fdf44d67187c02f`, `us-east-1d`, four
`p4d.24xlarge` instances (32 A100 40 GB GPUs). Its scheduled window is
**2026-11-19 19:30 to 2026-11-20 19:30 Beijing time**. Preparing a capacity
reservation does not create instances. `launch.py launch` refuses a scheduled
or expired block and always specifies the targeted block and `capacity-block`
market; it never falls back to on-demand.

The experiment matches the Desktop model/batch settings: 40 layers, hidden size
5120, 40 attention heads, FP16, TP8/PP4/DP1, sequence length 1024, vocabulary
50257 (padded 51200), micro-batch 4, global batch 16. Each node assigns 12 logical
CPUs per rank, covering p4d's 96 logical CPUs; native coding pools retain 16
workers within each rank's affinity. It uses mock data and Adam.

There are 5 train iterations, saving each iteration with separate background
P2 (`--concord-async-parity`). Files are written only at iteration 4. Training
iterations 3 and 4 measure the preceding non-writing saves 2 and 3 after warmup.
The `sync` directory name denotes the foreground save entry point: this is
independent asynchronous P2, with no whole-checkpoint `--async-save`.

The benchmark records per-rank native P2 generation, submit/completion timestamps
and host `train_step` start/end. All intervals use the same rank's
`CLOCK_MONOTONIC` clock; it adds no timing barrier or CUDA synchronization.
Ratio = `(previous save P2 completion - train start) / train_step duration`.
It retains negative and >100% values and reports exposed tails separately.

## Prepared network

`launch.py network` imports the Windows public key, creates a subnet in the
reservation's AZ and creates the dedicated EFA security group. At the user's
request, SSH TCP port 22 accepts `0.0.0.0/0`, with password authentication disabled;
EFA peers have self-referencing all-traffic ingress
and egress. A dedicated route table provides internet access for setup.
Existing instances and unrelated security groups/routes are not altered.
The actual IDs are in `local/aws-a100-parity-20261119/resources.json`.

Each instance launches with a primary ENA plus four EFA-only interfaces, one per
network card. `discover --allocate-addresses` attaches one tagged, reusable EIP
per primary ENA. EFA-only interfaces are never assigned IP addresses.

AWS reference:
[EFA/NCCL setup and security groups](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-start-nccl.html),
[Capacity Block launch requirements](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-launch.html).

## Commands on Windows

```powershell
cd D:\CodeField\Megatron-LM
# Inspect exact instance and experiment requests; no launch or GPU work.
.\pre-tests\gpt2\aws_p4d\run_14b.ps1 -Stage Plan

# Run at/after 19:30 on November 19. The active-block check is mandatory.
.\pre-tests\gpt2\aws_p4d\run_14b.ps1 -Stage All
```

Stages can be run separately with `-Stage Launch`, `-Stage Prepare` and
`-Stage Run`. Use a new `-RunId` for each training attempt. `Launch` reuses the
four existing instances in this block rather than creating additional ones.
`Prepare` uploads via SFTP, verifies source SHA-256, and builds native Concord
with `CKPT_WITH_LIBFABRIC=1` and `/opt/amazon/efa`.

The selected AWS DLAMI provides PyTorch 2.7 and the EFA/NCCL stack. Bootstrap
installs the repo dependencies and Transformer Engine 2.6.0; it records setup
logs per node. Actual CUDA, TE, OFI, EFA and native binary versions are checked
on the hosts before GPU training. They must not be assumed to match historical
A800 or L20 software exactly merely because the training arguments match.
Bootstrap also builds the pinned NVIDIA Apex revision in `install_apex.sh`,
including the CUDA fused weight-gradient extension required by Megatron's
gradient accumulation fusion. Preflight imports that extension explicitly.

On the November 19 setup, the downloaded `transformer_engine_cu12==2.6.0`
core library required CUDA 13. Bootstrap detects this missing dependency and
uses `rebuild_te_core.sh` to rebuild only the core from NVIDIA's pinned v2.6
revision for CUDA 12.8 and A100 (`sm80`), retaining the existing PyTorch binding.
It uses the PyTorch environment's cuDNN headers/libraries; `CUDNN_HOME` selects
the same runtime libraries. The original core is backed up outside the Python
package. Actual core hashes and build provenance accompany the experiment logs.

The runtime forces `FI_PROVIDER=efa` and the network name exported by the AWS
OFI NCCL plugin. It removes Aliyun eRDMA selectors, discovers the actual ENA
interface, and maps two ranks to each of the four EFA RDM domains. Concord uses
CPU source/mirror buffers; its host-only libfabric transport never registers
CUDA buffers. NCCL independently uses the AWS OFI GPU transport. No explicit
hugetlb reservation is required by this profile.

Before each run, preflight checks all 32 A100 GPUs, 96 CPUs/node, the four EFA
domains, the linked AWS libfabric, and the native timing API, then performs a
four-node NCCL all-reduce. Failure stops the experiment; socket fallback is not
accepted as an EFA result. Checkpoint files are verified and removed after a
successful run; process termination and instance/EIP teardown are separate.

## Local results

`logs/aws-a100/<run-id>/` contains `INDEX.md`, live `node-*-ssh.log` files,
downloaded per-rank JSONL, `PARITY_OVERLAP.md`, `parity-overlap.csv/json` and the
source/build/preflight provenance. The setup transcript lives in the sibling
`<run-id>-setup/` directory. Bootstrap/build/preflight logs are also retained in
`local/aws-a100-parity-20261119/`.

Before the booked start, the plan can be validated locally and with EC2 DryRun.
Compilation on A100/EFA and real training results remain pending until instances
are available. Instances, EIPs and EBS volumes are not silently deleted after the
experiment; the operator can retain them for further booked-block work.

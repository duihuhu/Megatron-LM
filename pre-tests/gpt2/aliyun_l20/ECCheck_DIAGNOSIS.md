# ECCheck save / HW1 repair — 2026-11-18

The current coding layout is `rs2-parity-v3`. Save, SW and five repeated HW1
recoveries passed independent random-byte CPU/TCP tests. Actual four-node L20
10B and 14B save/HW1 runs completed with all 32 ranks. 20B save completed,
but its first HW1 setup failed at RDMA memory registration after HugeTLB fallback.
HW2 is excluded by user request and has not been validated. Draft HW2 algebra
and protocol changes must not be interpreted as verified recovery support.

## Defects corrected

- The TCP/eRDMA constructor derived coding columns from global ranks, while
  Python assigns logical four-rig groups. At world size 32, 28/32 selected
  columns had zero coefficients. Both constructors now use the logical group.
- Encoding selected systematic identity rows instead of parity rows. Save now
  uses p0=d0 XOR d2 and p2=d0 XOR (2*d2), in ISA-L GF(256).
- HW1 selected save coefficients instead of an inverse matrix. Recovering d2
  from p0/p2 requires d2=244*p0 XOR 244*p2.
- Aliyun's ISA-L GFNI path uses an opaque table layout. A table initialized for
  two inputs/two outputs cannot be sliced at assumed 32-byte offsets and used
  for scalar calls. Each scalar table is now initialized with exactly k=1,
  rows=1, matching its use. A constructor self-check fails before saving if
  the loaded ISA-L backend disagrees. The native coding probe passed on all
  four Aliyun nodes. See [ISA-L issue 334](https://github.com/intel/isa-l/issues/334).
- HW1 retains p2 in the failed rig's own buffer and writes recovered d2 into
  separate storage. Persistent receives never return to the scratch pool.
  Step6 explicitly transfers the surviving d3 partner copy using logical rigs.
- Pending tasks publish before workers wake. P2P-to-encoder handoff is atomic
  with respect to completion checks. Save data buffers remain live until both
  encoders and the required P2P copy have finished. Free-buffer waits continue
  polling native releases with a bounded timeout.

Old checkpoint layouts, including v2, are rejected explicitly. Regenerate
checkpoints with v3; older parity must not silently enter the repaired loader.

## Validation and evidence

`tests/test_eccheck_hw_recovery.py` exercises real native workers, ISA-L and TCP
using global ranks 3,11,19,27 of a world-size-32 TP8 grouping. It tests remaps 0
and 2, independently checks parity from distinct random bytes, unequal lengths
and whole zero-tail chunks, writes and reads raw checkpoint files, checks SW,
and deletes the failed rig's local input files before five HW1 cycles. Each
cycle verifies recovered state, retained p2, restored d3 and exact buffer-pool
ownership. Old-layout files must be rejected. Two additional async tests cover
three generations, remote write errors and SW registration lifetime.

These CPU-only tests ran in hucc's isolated `tfm-libfabric-validation` container,
which was returned to its original stopped state. They do not use a hucc GPU.
Logs and exact source snapshots are copied into the repaired performance runs.

- Repaired 10B/14B: `ec-save-hw-sl1024-mbs4-20261118-08b`, 256 GiB HugeTLB/host.
- Repaired 20B: `ec-save-hw-sl1024-mbs4-20261118-09`, 384 GiB HugeTLB/host. Save passed; first HW1 setup failed
  registering 9348075520 bytes, errno 5. No valid HW timing; no retest.
- Historical runs 03 and 08 failed and are excluded from the repaired comparison.
- A 14B file-parity audit started before the disk-write completion barrier and
  zero-padded short reads. That audit is invalid, not evidence of bad parity.
  The audit helper now waits for the successful-save log and rejects incomplete
  file sizes or short reads. A subsequent attempt to download raw model samples
  was rejected by automatic approval review, so this optional GPU byte audit was
  skipped. Performance tests and ordinary log collection continue.

GPU completion confirms that repeated recovery and subsequent training finish
without NaN. It is distinct from exhaustive bitwise verification of every byte
of a full GPU model. See the independent CPU test and any explicitly recorded
GPU file-parity samples for their respective coverage.

The failed 20B checkpoint remains on the servers: automatic approval review
rejected its deletion to preserve completed save data. Only metadata/logs and
summaries are collected locally. No raw model-sample download was performed by
the rejected optional audit. The original combined run used a 384 GiB temporary hugepage pool;
cloud instances have not been stopped.

## HW1-only 20B retest

`ec-hw1-only-sl1024-mbs4-20261118-10` reuses the preserved run09 checkpoint.
All 32 ranks completed five HW1 cycles without NaN, RDMA errors or HugeTLB
fallbacks. No save or HW2 ran, no other scheme/model was launched, and the
source checkpoint file sizes and modification times remained unchanged.
Cycles 2–5: recovery-to-train-end 23.591974 s; recovery call only 11.752213 s;
worst-node sampled process memory 386.414079 GiB excluding checkpoint files;
RS/XOR active 16-worker pool utilization 52.810861%/49.195476%.

Each host temporarily reserves 512 GiB HugeTLB (256 GiB per NUMA node), leaving
273–279 GiB ordinary MemAvailable with the source checkpoint retained. /dev/shm
is 41–42% occupied, with roughly 295–301 GiB free. Both eRDMA devices passed
three simultaneous 48 GiB MR probes. The original combined run had approximately
376–380 GiB of logged successful hugepage requests per node before falling back
to ordinary pages and failing MR registration. These observations support a
hugepage/registration-capacity issue rather than a full /dev/shm filesystem.

This retest changes both the reservation and the process lifetime: no save
buffers are retained in this process. Its success does not separately prove
that only increasing the original combined job's pool to 512 GiB would suffice.
The original failed run and independent retest remain separately indexed.
No GPU/benchmark processes remain; checkpoint and 512 GiB pool are retained.

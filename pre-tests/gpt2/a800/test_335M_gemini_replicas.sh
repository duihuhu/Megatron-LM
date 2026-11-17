#!/bin/bash

# =============================================================================
# Gemini Replicas Torch Legacy Checkpoint test script
#
# Use the torch legacy path (torch.save to .pt files) for replicated checkpoints,
# instead of the original distributed checkpoint (FileSystemWriterAsync + torch_dist) path.
#
# This follows the same pattern as basic_ec_legacy.py and concord_legacy.py.
# =============================================================================
#
# Usage:
#   ./test_eccheck_4nodes_node_335M_gemini_replicas_legacy.sh <node_rank> <gpu_id_0> [gpu_id_1 ...] [additional_args...]
#
# Examples:
#   # 4 nodes with 1 GPU (ID 0)
#   ./test_eccheck_4nodes_node_335M_gemini_replicas_legacy.sh 0 0
#
#   # 4 nodes with 8 GPUs (IDs 0-7)
#   ./test_eccheck_4nodes_node_335M_gemini_replicas_legacy.sh 0 0 1 2 3 4 5 6 7
#
#   # 4 nodes with 2 GPUs (IDs 2, 3), and pass additional training arguments
#   ./test_eccheck_4nodes_node_335M_gemini_replicas_legacy.sh 0 2 3 --train-iters 50
#
# Slurm exec: omit GPU IDs to use all allocated GPU UUIDs. Numeric GPU IDs
# select indices within the allocation. Set NNODES=1 for a single torchrun.
#   NNODES=1 bash pre-tests/gpt2/a800/test_335M_gemini_replicas.sh 0 save
# =============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

export CUDA_DEVICE_MAX_CONNECTIONS=1
export DEBUG_COMMUNICATE=1
export DEBUG_PARALLEL_STATES=1
export NETIFACES_INTERFACE=bond0

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export NCCL_IB_DISABLE=1

MASTER_ADDR=10.0.0.62
export NCCL_SOCKET_IFNAME=$NETIFACES_INTERFACE
export GLOO_SOCKET_IFNAME=$NETIFACES_INTERFACE

# ---------------------------------------------------------------------------
# Gemini Replicas network environment variables
# ---------------------------------------------------------------------------
# High-speed network interface used for data transfer
export GEMINI_REPLICAS_INTERFACE=$NETIFACES_INTERFACE
# Base IP on which ranks listen (usually MASTER_ADDR; each rank derives its port as GEMINI_REPLICAS_BASE_PORT + rank*100)
# export GEMINI_REPLICAS_BASE_IP=$MASTER_ADDR
# Base port; each rank reserves a range of 100 ports to avoid conflicts
# export GEMINI_REPLICAS_BASE_PORT=12345

MASTER_PORT=${MASTER_PORT:-6000}
NNODES=${NNODES:-4}

# Gemini uses one shared port namespace per distributed job.
# Keep the same base ports on all simulated nodes; change these env vars only
# when running another independent job on the same machine.
export GEMINI_REPLICAS_BASE_PORT=${GEMINI_REPLICAS_BASE_PORT:-$((MASTER_PORT + 30000))}
export GEMINI_REPLICAS_RECOVERY_BASE_PORT=${GEMINI_REPLICAS_RECOVERY_BASE_PORT:-$((MASTER_PORT + 40000))}

# ---- Parse the node rank (first argument) ----
NODE_RANK=0
if [ -n "$1" ]; then
    if [[ "$1" =~ ^[0-9]+$ ]]; then
        NODE_RANK=$1
        shift
    fi
fi

# ---- Parse GPU IDs (subsequent consecutive numeric arguments) ----
# As in the Concord script, collect all consecutive numeric arguments as GPU IDs,
# stop at the first non-numeric argument, and pass the remaining arguments through to the training script.
GPU_IDS=()
while [ -n "$1" ] && [[ "$1" =~ ^[0-9]+$ ]]; do
    GPU_IDS+=("$1")
    shift
done

if [ -n "${SLURM_EXEC_GPU_UUIDS:-}" ]; then
    IFS=, read -r -a SLURM_ALLOCATED_GPUS <<< "$SLURM_EXEC_GPU_UUIDS"
    for allocated_gpu in "${SLURM_ALLOCATED_GPUS[@]}"; do
        if [[ "$allocated_gpu" != GPU-* ]]; then
            echo "Error: Invalid GPU UUID in SLURM_EXEC_GPU_UUIDS: $allocated_gpu" >&2
            exit 1
        fi
    done
    if [ "${#GPU_IDS[@]}" -eq 0 ]; then
        GPU_IDS=("${SLURM_ALLOCATED_GPUS[@]}")
    else
        SLURM_SELECTED_GPUS=()
        for gpu_index in "${GPU_IDS[@]}"; do
            gpu_index=$((10#$gpu_index))
            if ((gpu_index >= ${#SLURM_ALLOCATED_GPUS[@]})); then
                echo "Error: GPU index $gpu_index is outside the Slurm allocation (0..$((${#SLURM_ALLOCATED_GPUS[@]} - 1)))." >&2
                exit 1
            fi
            allocated_gpu=${SLURM_ALLOCATED_GPUS[$gpu_index]}
            for selected_gpu in "${SLURM_SELECTED_GPUS[@]}"; do
                if [ "$selected_gpu" = "$allocated_gpu" ]; then
                    echo "Error: Duplicate GPU index $gpu_index in the Slurm allocation." >&2
                    exit 1
                fi
            done
            SLURM_SELECTED_GPUS+=("$allocated_gpu")
        done
        GPU_IDS=("${SLURM_SELECTED_GPUS[@]}")
    fi
    unset SLURM_ALLOCATED_GPUS SLURM_SELECTED_GPUS allocated_gpu selected_gpu gpu_index
elif [ "${#GPU_IDS[@]}" -eq 0 ]; then
    echo "Error: At least one GPU id must be specified."
    echo "Usage: $0 <node_rank> <gpu_id_0> [gpu_id_1 ...] [additional_args...]"
    exit 1
fi

GPUS_PER_NODE=${#GPU_IDS[@]}

export CUDA_VISIBLE_DEVICES=$(IFS=, ; echo "${GPU_IDS[*]}")
export NCCL_DEBUG_FILE=./nccl.log.node${NODE_RANK}
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

check_gemini_port_free() {
    local port=$1
    local label=$2
    if ! command -v ss >/dev/null 2>&1; then
        return 0
    fi
    if ss -ltn "sport = :${port}" | grep -q ":${port} "; then
        echo "Error: ${label} port ${port} is already in use." >&2
        echo "Another Gemini job or stale process is probably still listening." >&2
        echo "Use a different MASTER_PORT/GEMINI_REPLICAS_BASE_PORT, or stop the old job." >&2
        exit 1
    fi
}

for ((local_idx=0; local_idx<GPUS_PER_NODE; local_idx++)); do
    global_rank=$((NODE_RANK * GPUS_PER_NODE + local_idx))
    check_gemini_port_free $((GEMINI_REPLICAS_BASE_PORT + global_rank * 100)) "Gemini save"
    check_gemini_port_free $((GEMINI_REPLICAS_RECOVERY_BASE_PORT + global_rank * 100)) "Gemini recovery"
done

VOCAB_FILE="/workspace/Megatron-LM/pre-tests/gpt2/data/gpt2-vocab.json"
MERGE_FILE="/workspace/Megatron-LM/pre-tests/gpt2/data/gpt2-merges.txt"

TENSORBOARD_LOGS_PATH="/workspace/models/gpt2-345m-0/logs"
CHECKPOINT_PATH="/dev/shm/data/checkpoint/models/gpt2-345m-0-gemini-replicas-legacy"
DATA_PATH="/workspace/models/gpt2-345m-0/codeparrot_content_document"

SHM_PKT="/dev/shm/shm_pkt"

MODE=save
if [ -n "$1" ] && [[ "$1" =~ ^(save|load|software|hardware|hardware2|inprocess)$ ]]; then
    MODE="$1"
    shift
fi
ARGS_TO_PASS=("$@")
RECOVERY_MODE_ARGS=()
case "$MODE" in
    save)
        RECOVERY_MODE_ARGS=(
            --save $CHECKPOINT_PATH
            #--ec-checkpoint-write-only-penultimate-iter
            --gemini-replicas-channels-per-peer 8
            --async-save
        )
        ;;
    load)
        RECOVERY_MODE_ARGS=(--load "$CHECKPOINT_PATH")
        ;;
    software)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --use-gemini-replicas-software-failure
            --gemini-replicas-recovery-rank "0"
        )
        ;;
    hardware)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --use-gemini-replicas-hardware-failure
            --gemini-replicas-recovery-rank "0"
        )
        ;;
    hardware2)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --use-gemini-replicas-hardware-failure
            --gemini-replicas-recovery-rank "0,1"
        )
        ;;
    inprocess)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --ft-inprocess-recovery-benchmark
            --ft-inprocess-recovery-failed-ranks "0"
            --ft-inprocess-recovery-after-train-iter 0
            --ft-inprocess-recovery-exit-after-forward
        )
        ;;
esac

ARGS_TO_PASS=("$@")

# Fixed model parameters
HIDDEN_SIZE=1024
NUM_ATTENTION_HEADS=16
SEQ_LENGTH=1024
MAX_POSITION_EMBEDDINGS=$SEQ_LENGTH
MICRO_BATCH_SIZE=4
GLOBAL_BATCH_SIZE=16

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NNODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)

DATA_ARGS=(
    --vocab-file $VOCAB_FILE
    --merge-file $MERGE_FILE
    --mock-data
)

GPT_ARGS=(
    --no-async-tensor-model-parallel-allreduce
    --hidden-size $HIDDEN_SIZE
    --num-attention-heads $NUM_ATTENTION_HEADS
    --seq-length $SEQ_LENGTH
    --max-position-embeddings $MAX_POSITION_EMBEDDINGS
    --micro-batch-size $MICRO_BATCH_SIZE
    --global-batch-size $GLOBAL_BATCH_SIZE
    --lr 0.00015
    --train-iters 4
    --lr-decay-iters 320000
    --lr-decay-style cosine
    --min-lr 1.0e-5
    --weight-decay 1e-2
    --lr-warmup-fraction .01
    --clip-grad 1.0
    --fp16
    --tokenizer-type GPT2BPETokenizer
    --use-mcore-models
    --transformer-impl transformer_engine
    --no-scatter-gather-tensors-in-pipeline
    --num-layers 24
    --optimizer adam
    --loss-scale 8192
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 4
)

# =============================================================================
# Gemini Replicas Torch Legacy core parameter notes
# =============================================================================

EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --save-interval 1
    --eval-interval 100
    #--save $CHECKPOINT_PATH
    #--load $CHECKPOINT_PATH          # Uncomment to test load
    --eval-iters 1
    --tensorboard-dir $TENSORBOARD_LOGS_PATH

    # ---------------------------------------------------------------------------
    # Required: enable Gemini Replicas torch legacy checkpoints
    # ---------------------------------------------------------------------------
    # Enable Gemini Replicas (replaces --use-gemini, which uses two-replica EC-style pairing)
    --use-gemini-replicas
    # Enable the optimized path: use contiguous CPU buffers and C++ ASIO/RDMA transfer, bypassing torch.save serialization overhead
    --use-gemini-replicas-optimized
    #--gemini-replicas-debug

    # ---------------------------------------------------------------------------
    # Replica count: store N copies of each rank's data within the group (including the local copy)
    # ---------------------------------------------------------------------------
    --gemini-replicas-num 2        # Default: 3. Set to 2 for two replicas or N for N replicas
                                        # Place replicas round-robin within the group
                                        # Fault tolerance = num_replicas - 1 simultaneous rank failures

    # ---------------------------------------------------------------------------
    # Group size: divide the world into independent groups and rotate replicas only within each group
    # ---------------------------------------------------------------------------
    --gemini-replicas-group-size 2   # Default: None (global rotation without grouping)
                                        # Set to 8 for independent groups of eight ranks
                                        # Must divide world_size evenly
                                        # Independent of node count and ranks per node, but mathematically requires
                                        #   num_nodes % group_size == 0 must hold to enable this mode
                                        #   Interleave ranks across nodes (the same layout as Concord)
                                        # Each rank in a group comes from a different physical node

    # ---------------------------------------------------------------------------
    # Transport: RDMA (InfiniBand) or TCP (ASIO)
    # ---------------------------------------------------------------------------
    --use-rdma                       # Enable RDMA (TCP/ASIO is used by default).
                                        # When enabled, both send and receive use InfiniBand verbs
                                        # Requires hardware support and preregistered memory

    # ---------------------------------------------------------------------------
    # Recovery mode (used for load; not needed for save)
    # ---------------------------------------------------------------------------
    # Method 1 — automatic detection (missing file = failure):
    #   Delete the main file of the rank whose failure is being simulated, then load.
    #   The system detects the missing file and selects a sender in the group to transfer replica data through torch.distributed.
    #   The main file is regenerated automatically after recovery.
    #   Test procedure: after save completes, delete the failed rank's gemini_replicas_main_rank*.pt,
    #            then load with the same arguments.
    #
    #   --use-gemini-replicas-hardware-failure

    # Method 2 — specified failed ranks (without deleting files for precise control):
    #   Specify which ranks simulate failures. These ranks use the recovery path even if their main files exist.
    #   Test procedure: load directly after save completes and add the argument below.
    # Example: "2,3" treats rank 2 and rank 3 as failed.
    #
    #--use-gemini-replicas-software-failure
    #--gemini-replicas-recovery-rank "0"

    # ---------------------------------------------------------------------------
    # Checkpoint format: torch is required (legacy path)
    # ---------------------------------------------------------------------------
    --ckpt-format torch               # Required! Legacy path requires torch format
                                        # Do not use torch_dist (that is the distributed checkpoint path)
    # Note: do not set --use-dist-ckpt; otherwise it uses GLOBAL type instead of LEGACY
    # Internal validation: ckpt_type=LEGACY + ckpt_format=torch is required to allow gemini_replicas

    --save-embeddings-separately
    # --no-save-optim                 # Uncomment to skip saving the optimizer.
    # --no-load-optim                 # Uncomment to skip loading the optimizer.
)

# =============================================================================
# Argument combination quick reference
# =============================================================================
#
# Scenario 1 — three global replicas (default, small-scale test):
#   --use-gemini-replicas --use-gemini-replicas-optimized --ckpt-format torch
#
# Scenario 2 — two global replicas (equivalent to the original two-replica Gemini with round-robin pairing):
#   --use-gemini-replicas --use-gemini-replicas-optimized
#   --gemini-replicas-num 2 --ckpt-format torch
#
# Scenario 3 — eight nodes with eight GPUs each, group size 8, four replicas per group:
#   --use-gemini-replicas --use-gemini-replicas-optimized
#   --gemini-replicas-num 4 --gemini-replicas-group-size 8 --ckpt-format torch
#
# Scenario 4 — hardware failure recovery (automatic detection after deleting files):
#   --use-gemini-replicas --use-gemini-replicas-optimized
#   --use-gemini-replicas-hardware-failure --use-rdma --ckpt-format torch
#
# Scenario 5 — treat rank 2 and rank 3 as failed without deleting files:
#   --use-gemini-replicas --use-gemini-replicas-optimized
#   --gemini-replicas-recovery-rank 2,3 --ckpt-format torch
#
# =============================================================================

mkdir -p logs
mkdir -p logs/csv

# -------------------------------------------------------------------------
if [ "${PRINT_CMD:-0}" != "0" ]; then
    echo "Would run (Node $NODE_RANK): CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES PYTHONPATH=$PYTHONPATH:$REPO_ROOT torchrun ${DISTRIBUTED_ARGS[@]} $REPO_ROOT/pretrain_gpt.py ${GPT_ARGS[@]} ${DATA_ARGS[@]} ${MODEL_PARALLEL_ARGS[@]} ${RECOVERY_MODE_ARGS[@]} ${EVAL_AND_LOGGING_ARGS[@]} --distributed-backend nccl ${ARGS_TO_PASS[@]}"
    exit 0
fi
# -------------------------------------------------------------------------

echo "Starting Node $NODE_RANK with GPUs $CUDA_VISIBLE_DEVICES (Gemini Replicas Legacy)"
echo "WORLD_SIZE=$WORLD_SIZE  GPUS_PER_NODE=$GPUS_PER_NODE  NNODES=$NNODES"
echo "GEMINI_REPLICAS_BASE_PORT=$GEMINI_REPLICAS_BASE_PORT  GEMINI_REPLICAS_RECOVERY_BASE_PORT=$GEMINI_REPLICAS_RECOVERY_BASE_PORT"
echo "NCCL_DEBUG_FILE: $NCCL_DEBUG_FILE"

export USE_FLASH_ATTN=1 && \
export NVTE_SYNC_P2P=1 && \

PYTHONPATH=$PYTHONPATH:$REPO_ROOT torchrun ${DISTRIBUTED_ARGS[@]} \
    "$REPO_ROOT/pretrain_gpt.py" \
    ${GPT_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${RECOVERY_MODE_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} \
    --distributed-backend nccl \
    ${ARGS_TO_PASS[@]}

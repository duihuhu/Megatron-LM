#!/bin/bash

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=${MEGATRON_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}

# Script to run a single node in 4-node simulation (default 1 GPU per node)
# Usage: ./test_eccheck_4nodes_node.sh <node_rank> <gpu_id_0> [gpu_id_1 ...] [additional_args...]
# Example: ./test_eccheck_4nodes_node.sh 0 0
# Example (2 GPUs per container): ./test_eccheck_4nodes_node.sh 0 2 3

export CUDA_DEVICE_MAX_CONNECTIONS=1
export DEBUG_COMMUNICATE=1
export DEBUG_PARALLEL_STATES=1
export NETIFACES_INTERFACE=${NETIFACES_INTERFACE:-bond0}

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export NCCL_IB_DISABLE=1
MASTER_ADDR=${MASTER_ADDR:-10.0.0.62}

export ECCHECK_USE_ASIO=true
MASTER_PORT=${MASTER_PORT:-6000}
NNODES=${NNODES:-8}

export NCCL_SOCKET_IFNAME=$NETIFACES_INTERFACE
export GLOO_SOCKET_IFNAME=$NETIFACES_INTERFACE
export BASIC_EC_INTERFACE=$NETIFACES_INTERFACE
export MEGATRON_BASIC_EC_LOAD_NET_TRACE=1
export BASIC_EC_LOCAL_RANK_NIC_0=bond0

# Network address selection priority:
#  ┌──────────────────────────────────────────┬──────────────────────────┐
#  │                 Environment variable                 │           Purpose           │
#  ├──────────────────────────────────────────┼──────────────────────────┤
#  │ BASIC_EC_RANK_IP_0=10.0.0.1               │ Explicit IP for each rank    │
#  ├──────────────────────────────────────────┼──────────────────────────┤
#  │ BASIC_EC_LOCAL_RANK_NIC_0=mlx5_0          │ Bind each local_rank to a NIC │
#  ├──────────────────────────────────────────┼──────────────────────────┤
#  │ BASIC_EC_NIC_LIST + BASIC_EC_RANKS_PER_NIC │ Bulk NIC assignment            │
#  ├──────────────────────────────────────────┼──────────────────────────┤
#  │ BASIC_EC_BASE_IP=10.0.0.1                 │ Same IP for all ranks        │
#  ├──────────────────────────────────────────┼──────────────────────────┤
#  │ BASIC_EC_INTERFACE=bond0                  │ Automatically detect IP from the specified interface    │
#  ├──────────────────────────────────────────┼──────────────────────────┤
#  │ MASTER_ADDR                              │ Final fallback            │
#  └──────────────────────────────────────────┴──────────────────────────┘
# If first argument is a numeric node rank use it, otherwise default to 0
NODE_RANK=0
if [ -n "$1" ]; then
    if [[ "$1" =~ ^[0-9]+$ ]]; then
        NODE_RANK=$1
        shift
    fi
fi

# Next arguments are GPU IDs, collect them until we hit a non-numeric (additional args start with non-numeric or --)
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
    echo "Usage: ./test_335M_basic_ec.sh <node_rank> <gpu_id_0> [gpu_id_1 ...] [mode] [additional_args...]"
    exit 1
fi

GPUS_PER_NODE=${#GPU_IDS[@]}

make_rank_range() {
    local count=$1
    local ranks=()
    local rank
    for ((rank=0; rank<count; rank++)); do
        ranks+=("$rank")
    done
    (IFS=,; echo "${ranks[*]}")
}

BASIC_EC_SINGLE_NODE_FAILED_RANKS=${BASIC_EC_FAILED_RANKS:-$(make_rank_range "$GPUS_PER_NODE")}
BASIC_EC_TWO_NODE_FAILED_RANKS=${BASIC_EC_HW2_FAILED_RANKS:-$(make_rank_range "$((2 * GPUS_PER_NODE))")}

# Set CUDA_VISIBLE_DEVICES by explicitly listing all provided GPU IDs (as comma-separated values)
export CUDA_VISIBLE_DEVICES=$(IFS=, ; echo "${GPU_IDS[*]}")

# Set NCCL_DEBUG_FILE after NODE_RANK is determined
export NCCL_DEBUG_FILE=./nccl.log.node${NODE_RANK}
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

VOCAB_FILE="$REPO_ROOT/pre-tests/gpt2/data/gpt2-vocab.json"
MERGE_FILE="$REPO_ROOT/pre-tests/gpt2/data/gpt2-merges.txt"

TENSORBOARD_LOGS_PATH="/workspace/models/gpt2-345m-0/logs" #<Specify path>
CHECKPOINT_PATH="/dev/shm/data/checkpoint/models/gpt2-345m-0-basic-ec" #<Specify path>
DATA_PATH="/workspace/models/gpt2-345m-0/codeparrot_content_document" #<Specify path and file prefix>_text_document

SHM_PKT="/dev/shm/shm_pkt"

# Remaining args after node-rank and GPU IDs are passed to the training script

MODE=save
if [ -n "$1" ] && [[ "$1" =~ ^(save|load|software|hardware|hardware2|inprocess|inprocess2|inprocess_sw)$ ]]; then
    MODE="$1"
    shift
fi
ARGS_TO_PASS=("$@")
EC_ASYNC_SCHEME=basic_ec
source "$SCRIPT_DIR/../para_a800/ec_async_save_args.sh"
RECOVERY_MODE_ARGS=()
FT_INPROCESS_RECOVERY_REPEAT=${FT_INPROCESS_RECOVERY_REPEAT:-3}

set_inprocess_recovery_args() {
    local failed_ranks=$1
    RECOVERY_MODE_ARGS=(
        --load $CHECKPOINT_PATH
        --ft-inprocess-recovery-benchmark
        --rerun-mode disabled
        --ft-inprocess-recovery-repeat $FT_INPROCESS_RECOVERY_REPEAT
        --ft-inprocess-recovery-failed-ranks "$failed_ranks"
        --ft-inprocess-recovery-after-train-iter 0
        --ft-inprocess-recovery-exit-after-forward
    )
}

case "$MODE" in
    save)
        RECOVERY_MODE_ARGS=(
    "${EC_CHECKPOINT_WRITE_ARGS[@]}"
            --save $CHECKPOINT_PATH
        )
        ;;
    load)
        RECOVERY_MODE_ARGS=(--load "$CHECKPOINT_PATH")
        ;;
    software)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --use-basic-ec-software-failure
        )
        ;;
    hardware)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --basic-ec-failed-ranks "$BASIC_EC_SINGLE_NODE_FAILED_RANKS"
            #--basic-ec-hw-debug
        )
        ;;
    hardware2)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --basic-ec-failed-ranks "$BASIC_EC_TWO_NODE_FAILED_RANKS"
            --basic-ec-require-hw2
        )
        ;;
    inprocess_sw)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --use-basic-ec-software-failure
            --ft-inprocess-recovery-benchmark
            --ft-inprocess-recovery-software-failure
            --rerun-mode disabled
            --ft-inprocess-recovery-repeat $FT_INPROCESS_RECOVERY_REPEAT
            --ft-inprocess-recovery-after-train-iter 0
            --ft-inprocess-recovery-exit-after-forward
        )
        ;;
    inprocess)
        set_inprocess_recovery_args "$BASIC_EC_SINGLE_NODE_FAILED_RANKS"
        ;;
    inprocess2)
        set_inprocess_recovery_args "$BASIC_EC_TWO_NODE_FAILED_RANKS"
        RECOVERY_MODE_ARGS+=(--basic-ec-require-hw2)
        ;;
esac


# Define model configuration here without duplicating the JSON configuration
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
    --pipeline-model-parallel-size 8
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --save-interval 1
    --eval-interval 100
    #--save $CHECKPOINT_PATH

    #--load $CHECKPOINT_PATH
    --eval-iters 1
    --tensorboard-dir $TENSORBOARD_LOGS_PATH

    --use-basic-ec
    "${EC_ASYNC_SAVE_ARGS[@]}"
    --ckpt-format torch
    # --no-save-optim
    # --no-load-optim
    --save-embeddings-separately
    --use-rdma
    #--timing-log-level 1

    # --- BasicEC generalized parameters ---
     --basic-ec-rs-k 6             # Number of data blocks for RS encoding (default 2 → 2+2 scheme)
    #                                Group size n = k + 2 (e.g. k=6 → 6+2=8 ranks/group)
    #--use-basic-ec-software-failure
    #--basic-ec-failed-ranks 0   # Comma-separated failed global ranks for hardware recovery only; software recovery is set to 2
    #                                Uses ISA-L RS decoding (GF(2^8)) to recover 1-2 lost blocks
)

mkdir -p logs
mkdir -p logs/csv

# -------------------------------------------------------------------------
# Print command if PRINT_CMD is set
# -------------------------------------------------------------------------
if [ "${PRINT_CMD:-0}" != "0" ]; then
    echo "Would run (Node $NODE_RANK): PYTHONPATH=$PYTHONPATH:$REPO_ROOT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES torchrun ${DISTRIBUTED_ARGS[@]} "$REPO_ROOT/pretrain_gpt.py" ${GPT_ARGS[@]} ${DATA_ARGS[@]} ${MODEL_PARALLEL_ARGS[@]} ${EVAL_AND_LOGGING_ARGS[@]} ${RECOVERY_MODE_ARGS[@]} --distributed-backend nccl ${ARGS_TO_PASS[@]}"
    exit 0
fi
# -------------------------------------------------------------------------

echo "Starting Node $NODE_RANK with GPUs $CUDA_VISIBLE_DEVICES"
echo "NCCL_DEBUG_FILE: $NCCL_DEBUG_FILE"

export USE_FLASH_ATTN=1 && \
export NVTE_SYNC_P2P=1 && \

PYTHONPATH=$PYTHONPATH:$REPO_ROOT torchrun ${DISTRIBUTED_ARGS[@]} \
    "$REPO_ROOT/pretrain_gpt.py" \
    ${GPT_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} \
    ${RECOVERY_MODE_ARGS[@]} \
    --distributed-backend nccl \
    ${ARGS_TO_PASS[@]}

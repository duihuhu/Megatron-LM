#!/bin/bash

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=${MEGATRON_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}

# Script to run a single node in 4-node simulation (default 1 GPU per node)
# Usage: ./test_eccheck_4nodes_node_335M_eccheck.sh <node_rank> <gpu_id_0> [gpu_id_1 ...] [additional_args...]
# Example: ./test_eccheck_4nodes_node_335M_eccheck.sh 0 0
# Example (2 GPUs per container): ./test_eccheck_4nodes_node_335M_eccheck.sh 0 2 3

export CUDA_DEVICE_MAX_CONNECTIONS=1
export DEBUG_COMMUNICATE=${DEBUG_COMMUNICATE:-0}
export DEBUG_PARALLEL_STATES=${DEBUG_PARALLEL_STATES:-0}
export NETIFACES_INTERFACE=${NETIFACES_INTERFACE:-bond0}

export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT}
export NCCL_IB_DISABLE=1
MASTER_ADDR=${MASTER_ADDR:-10.0.0.62}

export ECCHECK_USE_ASIO=true
MASTER_PORT=${MASTER_PORT:-7000}
NNODES=${NNODES:-8}

export NCCL_SOCKET_IFNAME=$NETIFACES_INTERFACE
export GLOO_SOCKET_IFNAME=$NETIFACES_INTERFACE
export ECCHECK_INTERFACE=$NETIFACES_INTERFACE
export ECCHECK_LOCAL_RANK_NIC_0=bond0
export ECCHECK_LOCAL_RANK_NIC_1=bond0
export MEGATRON_ECCHECK_LOAD_NET_TRACE=${MEGATRON_ECCHECK_LOAD_NET_TRACE:-0}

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
    echo "Usage: ./test_335M_eccheck.sh <node_rank> <gpu_id_0> [gpu_id_1 ...] [mode] [additional_args...]"
    exit 1
fi

GPUS_PER_NODE=${#GPU_IDS[@]}

# Set CUDA_VISIBLE_DEVICES by explicitly listing all provided GPU IDs (as comma-separated values)
export CUDA_VISIBLE_DEVICES=$(IFS=, ; echo "${GPU_IDS[*]}")

# Set NCCL_DEBUG_FILE after NODE_RANK is determined
export NCCL_DEBUG_FILE=./nccl.log.node${NODE_RANK}
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

VOCAB_FILE="$REPO_ROOT/pre-tests/gpt2/data/gpt2-vocab.json"
MERGE_FILE="$REPO_ROOT/pre-tests/gpt2/data/gpt2-merges.txt"

TENSORBOARD_LOGS_PATH="/workspace/models/gpt2-345m-0/logs"
CHECKPOINT_PATH="/dev/shm/data/checkpoint/models/gpt2-345m-0-eccheck"
DATA_PATH="/workspace/models/gpt2-345m-0/codeparrot_content_document"

SHM_PKT="/dev/shm/shm_pkt"

MODE=save
if [ -n "$1" ] && [[ "$1" =~ ^(save|load|software|hardware|hardware2|inprocess|inprocess2|inprocess_sw)$ ]]; then
    MODE="$1"
    shift
fi
ARGS_TO_PASS=("$@")
EC_ASYNC_SCHEME=eccheck
source "$SCRIPT_DIR/../para_a800/ec_async_save_args.sh"
RECOVERY_MODE_ARGS=()
FT_INPROCESS_RECOVERY_REPEAT=${FT_INPROCESS_RECOVERY_REPEAT:-3}
ECCHECK_RECOVERY_CLUSTER=${ECCHECK_RECOVERY_CLUSTER:-0}
ECCHECK_RIG_REMAP_OFFSET=${ECCHECK_RIG_REMAP_OFFSET:-2}
case "$MODE" in
    save)
        RECOVERY_MODE_ARGS=(
            --save $CHECKPOINT_PATH
    "${EC_CHECKPOINT_WRITE_ARGS[@]}"
        )
        ;;
    load)
        RECOVERY_MODE_ARGS=(--load "$CHECKPOINT_PATH")
        ;;
    software)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --use-eccheck-software-failure
        )
        ;;
    hardware)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --eccheck-recovery-cluster $ECCHECK_RECOVERY_CLUSTER
        )
        ;;
    hardware2)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --use-eccheck-two-failures
            --eccheck-recovery-cluster $ECCHECK_RECOVERY_CLUSTER
        )
        ;;
    inprocess_sw)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --use-eccheck-software-failure
            --ft-inprocess-recovery-benchmark
            --ft-inprocess-recovery-software-failure
            --rerun-mode disabled
            --ft-inprocess-recovery-repeat $FT_INPROCESS_RECOVERY_REPEAT
            --ft-inprocess-recovery-after-train-iter 0
            --ft-inprocess-recovery-exit-after-forward
            --eccheck-recovery-cluster $ECCHECK_RECOVERY_CLUSTER
        )
        ;;
    inprocess|inprocess2)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --ft-inprocess-recovery-benchmark
            --rerun-mode disabled
            --ft-inprocess-recovery-repeat $FT_INPROCESS_RECOVERY_REPEAT
            --ft-inprocess-recovery-after-train-iter 0
            --ft-inprocess-recovery-exit-after-forward
            --eccheck-recovery-cluster $ECCHECK_RECOVERY_CLUSTER
        )
        if [ "$MODE" = "inprocess2" ]; then
            RECOVERY_MODE_ARGS+=(--use-eccheck-two-failures)
        fi
        ;;
esac

# Model related configuration here, please do not overlap with json config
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
    --eccheck-rig-remap-offset $ECCHECK_RIG_REMAP_OFFSET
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
    #--ec-checkpoint-write-only-penultimate-iter
    #--load $CHECKPOINT_PATH
    --eval-iters 1
    --tensorboard-dir $TENSORBOARD_LOGS_PATH
    --use-eccheck
    "${EC_ASYNC_SAVE_ARGS[@]}"
    #--use-eccheck-two-failures
    #--use-eccheck-software-failure # toggle for software failure; untoggled for hardware failure
    --ckpt-format torch
    --save-embeddings-separately
    #--timing-log-level 2
    #--timing-log-option all
    --use-rdma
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

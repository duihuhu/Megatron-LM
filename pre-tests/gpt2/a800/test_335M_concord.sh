#!/bin/bash

# Concord (POA-driven stripe encode with RDMA) multi-node script.
# Usage: ./test_335M_concord.sh <node_rank> <gpu_id_0> [gpu_id_1 ...] [mode] [additional_args...]
# Example: ./test_335M_concord.sh 0 0
# Example (2 GPUs per container): ./test_335M_concord.sh 0 2 3 inprocess2
# Under Slurm exec, omit GPU IDs to use all allocated GPUs. Numeric IDs select
# indices within the allocation, rather than physical GPUs outside the job.
# Single-machine four-node tests launch ranks 0..3 with one allocated GPU each.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

export CONCORD_ENABLE_RECOVERY_PARITY_REPAIR=1
export CONCORD_RECOVERY_SKIP_PADDING=0
#export CONCORD_TRACE_INIT=1
# Experimental: shared-lane RDMA multiplexing (tagged DATA/ACK protocol).
# Reduces channels/rank from peers*num_stripes to peers*lanes. Opt-in for now.
export CONCORD_RDMA_LANES_PER_PEER=8
export CONCORD_ALLOW_UNSAFE_LANE_SHARING=1
export CONCORD_LAYER_EXCHANGE_SEG=4
export CONCORD_LAYER_ENCODE_BATCH=2
export CUDA_DEVICE_MAX_CONNECTIONS=1
export DEBUG_COMMUNICATE=1
export DEBUG_PARALLEL_STATES=1
export NETIFACES_INTERFACE=${NETIFACES_INTERFACE:-bond0}

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export NCCL_IB_DISABLE=1
MASTER_ADDR=${MASTER_ADDR:-10.0.0.62}

export ECCHECK_USE_ASIO=false
export CONCORD_INTERFACE=$NETIFACES_INTERFACE
export CONCORD_BASE_IP=$MASTER_ADDR
# Concord RDMA listens on CONCORD_BASE_PORT + rank_in_group.
# Keep this separate from torchrun MASTER_PORT and move it if a port is busy.
export CONCORD_BASE_PORT=${CONCORD_BASE_PORT:-27200}
MASTER_PORT=${MASTER_PORT:-6000}
NNODES=${NNODES:-4}

export NCCL_SOCKET_IFNAME=$NETIFACES_INTERFACE
export GLOO_SOCKET_IFNAME=$NETIFACES_INTERFACE

# POA table directory (auto-generates if file not found)
CONCORD_TABLE_DIR=${CONCORD_TABLE_DIR:-"$REPO_ROOT/megatron/core/dist_checkpointing/strategies"}

# If first argument is a numeric node rank use it, otherwise default to 0
NODE_RANK=0
if [ -n "$1" ]; then
    if [[ "$1" =~ ^[0-9]+$ ]]; then
        NODE_RANK=$1
        shift
    fi
fi

# Next arguments are GPU IDs, collect them until we hit a non-numeric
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
    echo "Usage: ./test_335M_concord.sh <node_rank> <gpu_id_0> [gpu_id_1 ...] [mode] [additional_args...]"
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

CONCORD_SINGLE_NODE_FAILED_RANKS=${CONCORD_FAILED_RANKS:-$(make_rank_range "$GPUS_PER_NODE")}
CONCORD_TWO_NODE_FAILED_RANKS=${CONCORD_HW2_FAILED_RANKS:-$(make_rank_range "$((2 * GPUS_PER_NODE))")}

export CUDA_VISIBLE_DEVICES=$(IFS=, ; echo "${GPU_IDS[*]}")
export NCCL_DEBUG_FILE=./nccl.log.node${NODE_RANK}
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

VOCAB_FILE="/workspace/Megatron-LM/pre-tests/gpt2/data/gpt2-vocab.json"
MERGE_FILE="/workspace/Megatron-LM/pre-tests/gpt2/data/gpt2-merges.txt"

TENSORBOARD_LOGS_PATH="/workspace/models/gpt2-345m-0/logs"
CHECKPOINT_PATH="/dev/shm/data/checkpoint/models/gpt2-345m-0-concord"
DATA_PATH="/workspace/models/gpt2-345m-0/codeparrot_content_document"

SHM_PKT="/dev/shm/shm_pkt"

MODE=save
if [ -n "$1" ] && [[ "$1" =~ ^(save|load|software|hardware|hardware2|inprocess|inprocess2|inprocess_sw)$ ]]; then
    MODE="$1"
    shift
fi



ARGS_TO_PASS=("$@")
CONCORD_ASYNC_SAVE=${CONCORD_ASYNC_SAVE:-1}
source "$REPO_ROOT/pre-tests/gpt2/para_a800/concord_async_save_args.sh"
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
        --concord-async-recovery-forward
        --concord-recovery-safe-point optimizer_step
        --concord-recovery-only-teardown
        --num-workers 0
    )
}

case "$MODE" in
    save)
        RECOVERY_MODE_ARGS=(
            --save $CHECKPOINT_PATH
            "${CONCORD_ASYNC_SAVE_ARGS[@]}"
            "${CONCORD_CHECKPOINT_WRITE_ARGS[@]}"
            --concord-layer-exchange-encode
        )
        if [ "${CONCORD_ASYNC_PARITY:-1}" != "0" ]; then
            RECOVERY_MODE_ARGS+=(--concord-async-parity)
        fi
        ;;
    load|software)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
        )
        ;;
    hardware)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --use-concord-hardware-failure
            --concord-async-recovery-forward
            --concord-failed-ranks "$CONCORD_SINGLE_NODE_FAILED_RANKS"
            --concord-recovery-safe-point optimizer_step
            --concord-recovery-only-teardown
            # Native RDMA stays alive until optimizer_step; forked DataLoader workers segfault.
            --num-workers 0
        )
        ;;
    hardware2)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --use-concord-hardware-failure
            --concord-async-recovery-forward
            --concord-failed-ranks "$CONCORD_TWO_NODE_FAILED_RANKS"
            --concord-recovery-safe-point optimizer_step
            --concord-recovery-only-teardown
            # Native RDMA stays alive until optimizer_step; forked DataLoader workers segfault.
            --num-workers 0
        )
        ;;
    inprocess_sw)
        RECOVERY_MODE_ARGS=(
            --load $CHECKPOINT_PATH
            --ft-inprocess-recovery-benchmark
            --ft-inprocess-recovery-software-failure
            --rerun-mode disabled
            --ft-inprocess-recovery-repeat $FT_INPROCESS_RECOVERY_REPEAT
            --ft-inprocess-recovery-failed-ranks "$CONCORD_SINGLE_NODE_FAILED_RANKS"
            --ft-inprocess-recovery-after-train-iter 0
            --ft-inprocess-recovery-exit-after-forward
        )
        ;;
    inprocess)
        set_inprocess_recovery_args "$CONCORD_SINGLE_NODE_FAILED_RANKS"
        ;;
    inprocess2)
        set_inprocess_recovery_args "$CONCORD_TWO_NODE_FAILED_RANKS"
        ;;
esac

if [[ "$MODE" =~ ^(hardware|hardware2|inprocess|inprocess2)$ ]] \
    && [ "${CONCORD_RECOVERY_ASYNC_PARITY:-1}" != "0" ]; then
    RECOVERY_MODE_ARGS+=(--concord-recovery-async-parity)
fi

# Model configuration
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

EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --save-interval 1
    --eval-interval 100
    #--save $CHECKPOINT_PATH
    --concord-skip-load-teardown-barrier
    #--concord-defer-load-teardown
    #--load $CHECKPOINT_PATH
    
    --eval-iters 1
    --tensorboard-dir $TENSORBOARD_LOGS_PATH

    --use-concord
    --concord-distribute-common
    #--concord-debug
    --concord-n 4
    #--use-concord-software-failure
    #--concord-failed-ranks 0
    --concord-table-dir $CONCORD_TABLE_DIR
    #--use-concord-hardware-failure
    --ckpt-format torch
    --save-embeddings-separately
    #--timing-log-level 1
)

mkdir -p logs
mkdir -p logs/csv

# -------------------------------------------------------------------------
if [ "${PRINT_CMD:-0}" != "0" ]; then
    echo "Would run (Node $NODE_RANK): PYTHONPATH=$PYTHONPATH:$REPO_ROOT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES torchrun ${DISTRIBUTED_ARGS[@]} $REPO_ROOT/pretrain_gpt.py ${GPT_ARGS[@]} ${DATA_ARGS[@]} ${MODEL_PARALLEL_ARGS[@]} ${RECOVERY_MODE_ARGS[@]} ${EVAL_AND_LOGGING_ARGS[@]} --distributed-backend nccl ${ARGS_TO_PASS[@]}"
    exit 0
fi
# -------------------------------------------------------------------------

echo "Starting Node $NODE_RANK with GPUs $CUDA_VISIBLE_DEVICES (Concord)"
echo "WORLD_SIZE=$WORLD_SIZE GPUS_PER_NODE=$GPUS_PER_NODE NNODES=$NNODES"
echo "CONCORD_ASYNC_SAVE=$CONCORD_ASYNC_SAVE CONCORD_ASYNC_PARITY=${CONCORD_ASYNC_PARITY:-0}"
echo "NCCL_DEBUG_FILE: $NCCL_DEBUG_FILE"
echo "CONCORD_TABLE_DIR: $CONCORD_TABLE_DIR"
echo "CONCORD_BASE_IP: $CONCORD_BASE_IP"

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

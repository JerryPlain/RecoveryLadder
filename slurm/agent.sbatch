#!/bin/bash
# The second rung with an agent, on three GPUs of one node: the language model on two, the segmentation model and the simulator on the third.
#   sbatch slurm/agent.sbatch --source runs/swapped/evaluate/<run> --draw 20 --tag t0_agent
#
# Needs, from the environment or as set below: AGENT_MODEL (the folder of Fast-RUA-27B-RL), VLLM_PYTHON (a Python with vLLM 0.26) and
# SAM3_CHECKPOINT. VLLM_CUDA is the folder of a CUDA toolkit, if nvcc is not on the path: vLLM builds its sampling code at the first start.
# A check without the language model, on one GPU: SCRIPT=scripts/agent_check.py sbatch --gres=gpu:a40:1 ...
#SBATCH --job-name=ladder-agent
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:3
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
#SBATCH --export=AGENT_MODEL,AGENT_NAME,VLLM_PYTHON,VLLM_CUDA,SAM3_CHECKPOINT,SCRIPT,LADDER_EXTERNAL

set -euo pipefail
unset SLURM_EXPORT_ENV
cd "$SLURM_SUBMIT_DIR"
source setup/env.sh
AGENT_NAME=${AGENT_NAME:-fast-rua-27b-rl}
SAM3_CHECKPOINT=${SAM3_CHECKPOINT:-$LADDER_EXTERNAL/sam3/sam3.pt}
MODEL_PORT=$(( 20000 + SLURM_JOB_ID % 10000 )) SAM3_PORT=$(( 30000 + SLURM_JOB_ID % 10000 ))
LAST=$(( $(nvidia-smi -L | wc -l) - 1 )) LOG=$SLURM_JOB_NAME-$SLURM_JOB_ID
export NO_PROXY='*' no_proxy='*'
trap 'kill $(jobs -p) 2> /dev/null || true' EXIT

CUDA_VISIBLE_DEVICES=$LAST "$FAST_RUA_DIR/.venv-sam3/bin/python" "$FAST_RUA_DIR/harness/services/sam3_server.py" \
    --port "$SAM3_PORT" --checkpoint "$SAM3_CHECKPOINT" > "$LOG-sam3.out" 2>&1 &
serve_model() {  # Fast-RUA's released serving script, with the tools and the C++ library of the Python that vLLM runs on
    export PATH="$(dirname "$VLLM_PYTHON"):$PATH" LD_LIBRARY_PATH="$("$VLLM_PYTHON" -c 'import sys; print(sys.base_prefix)')/lib"
    [ -z "${VLLM_CUDA:-}" ] || export CUDA_HOME="$VLLM_CUDA" PATH="$VLLM_CUDA/bin:$PATH"
    export NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1                             # the two GPUs talk through the host's memory: directly they hung
    MODEL_PATH="$AGENT_MODEL" SERVED_NAME="$AGENT_NAME" PORT=$MODEL_PORT SPEC_METHOD=none PYTHON_BIN="$VLLM_PYTHON" \
        exec bash "$FAST_RUA_DIR/serving/serve_vllm.sh"
}
if [ -z "${SCRIPT:-}" ]; then serve_model > "$LOG-model.out" 2>&1 & fi
wait_for() {  # wait_for <name> <url>: until it answers; end if a service has died
    for _ in $(seq 90); do
        curl -sf --max-time 5 "$2" > /dev/null && return
        for service in $(jobs -p); do kill -0 "$service" || { echo "a service died, see $LOG-*.out"; exit 1; }; done
        sleep 10
    done
    echo "$1 did not come up in 15 minutes"; exit 1
}
wait_for "the segmentation model" "http://127.0.0.1:$SAM3_PORT/health"
[ -n "${SCRIPT:-}" ] || wait_for "the language model" "http://127.0.0.1:$MODEL_PORT/health"

export CUDA_VISIBLE_DEVICES=$LAST MUJOCO_EGL_DEVICE_ID=$LAST PYTHONPATH="$FAST_RUA_DIR/harness/src:$PYTHONPATH"
"$LIBERO_PYTHON" scripts/hand_over.py --to agent --api-base "http://127.0.0.1:$MODEL_PORT/v1" --model "$AGENT_NAME" \
    --sam3-url "http://127.0.0.1:$SAM3_PORT" ${SCRIPT:+--script "$SCRIPT"} "$@"

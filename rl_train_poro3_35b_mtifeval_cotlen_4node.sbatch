#!/bin/bash
#SBATCH --job-name=poro3-35b-mtifeval-cot-4n
#SBATCH --partition=amd-tw-verification
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=8
#SBATCH --exclusive=user
#SBATCH --mem=0
#SBATCH --time=14-00:00:00
#SBATCH --requeue
#SBATCH --output=./logs/rl_%j.out
#SBATCH --error=./logs/rl_%j.err

# =============================================================================
#   Poro3 35B-A3B full RL run — MTIFEval + CoT length penalty.
#
#     sbatch rl_train_poro3_35b_mtifeval_cotlen.sbatch                # default model
#     sbatch rl_train_poro3_35b_mtifeval_cotlen.sbatch /path/to/ckpt  # override model
#
#   Eight envs, four families x two languages:
#     english-math / finnish-math        klear_math_30k_{en,fi}
#     ifeval-en / ifeval-fi              Dolci single-turn IFEval
#     mtifeval-en / mtifeval-fi          Multi-turn IFEval
#     rubric-judge-en / rubric-judge-fi  Dolci + FI translation, Qwen3.8-27B judge
#
#   CoT length penalty applied globally (weight 0.05). ifeval-en and ifeval-fi
#   opt out via a per-env [train.env.algo] override — constraint instructions
#   can require specific lengths ("at least N words"), which would directly
#   conflict with a length penalty. All other envs (math, mtifeval, rubric-judge)
#   inherit the global penalty.
#
#   GPU layout identical to rl_train_poro3_35b.sbatch (64 GPUs, 8 nodes):
#     node 0    8  trainer + orchestrator
#     node 1    8  judge (Qwen3.8-27B dp=8)
#     nodes 2-7 48 inference (dp=1/tp=1 each)
#
#   Before running, generate the MT datasets if not already done:
#     uv run python scripts/prepare_mtifeval_dolci.py
# =============================================================================

set -euo pipefail

# ─────────────────────────────────────────────────────────────────────────────
#   Paths
# ─────────────────────────────────────────────────────────────────────────────

PRIME_RL_DIR="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR unset — submit this with sbatch}"

POLICY_MODEL="${1:-/shared_silo/scratch/models/poro3-qwen3_5-35B-A3B-sft}"

RUN_NAME="poro3-35b-a3b-8env-enfi-bs512-r8-32k-cotlen-4node"
JUDGE_MODEL="/shared_silo/scratch/models/Qwen3.8-27B"
CONTAINER="/shared_silo/scratch/containers/primus_v26.2_moefix.sif"

DATASETS="/shared_silo/scratch/datasets/RL"
EN_MATH_DATASET="$DATASETS/klear_math_30k_en"
FI_MATH_DATASET="$DATASETS/klear_math_30k_fi"
EN_IFEVAL_DATASET="$DATASETS/Dolci-Think-RL-7B"
FI_IFEVAL_DATASET="$DATASETS/ifeval-fi/fi_dataset.jsonl"
EN_MTIFEVAL_DATASET="$DATASETS/mtifeval-en"
FI_MTIFEVAL_DATASET="$DATASETS/mtifeval-fi"
EN_JUDGE_DATASET="$DATASETS/Dolci-Think-RL-7B"
FI_JUDGE_DATASET="$DATASETS/Dolci-Think-RL-7B-prompt-ground-truth-translated-fi/Dolci-Think-RL-7B-prompt-ground-truth-translated-fi.jsonl"

LID_MODEL="$PRIME_RL_DIR/lid.176.bin"

# ─────────────────────────────────────────────────────────────────────────────
#   The recipe
# ─────────────────────────────────────────────────────────────────────────────

BATCH_SIZE=512
GROUP_SIZE=8

SEQ_LEN=32768
MAX_COMPLETION_TOKENS=32768
JUDGE_SEQ_LEN=32768

TEMPERATURE=1.0
OVERSAMPLING_FACTOR=2.0

LR=1e-6
KL_TAU=0
DPPO_MASK_LOW=0.2
DPPO_MASK_HIGH=0.2
ADV_TAU=1.0

MAX_OFF_POLICY_STEPS=8

LANGUAGE_REWARD_SCOPE=answer
LANGUAGE_REWARD_WEIGHT=0.2

# CoT length penalty. Applied globally; ifeval-en and ifeval-fi opt out below.
COT_LENGTH_PENALTY_WEIGHT=0.05

MAX_STEPS=2000
CKPT_INTERVAL=100
CKPT_KEEP_LAST=20

TRAINER_IMPL=custom
TRAINER_ATTN=flash_attention_2
TRAINER_EP=1

WANDB_PROJECT=reasoning

# ─────────────────────────────────────────────────────────────────────────────
#   Fixed infrastructure
# ─────────────────────────────────────────────────────────────────────────────

INF_PORT_BASE=8000
JUDGE_PORT=8100
BROADCAST_PORT=29501

[ -d "$POLICY_MODEL" ] || {
    echo "ERROR: policy model not found: $POLICY_MODEL"
    echo "       Edit POLICY_MODEL in this file, or pass the path as the first argument."
    exit 1
}
[ -d "$JUDGE_MODEL" ] || { echo "ERROR: judge model not found: $JUDGE_MODEL"; exit 1; }
[ -f "$PRIME_RL_DIR/.venv/bin/activate" ] || {
    echo "ERROR: no .venv in $PRIME_RL_DIR"
    echo "       Submit this from the prime-rl repo root, and run setup.sh first."
    exit 1
}
[ -f "$CONTAINER" ] || { echo "ERROR: container image not found: $CONTAINER"; exit 1; }
[ -d "$EN_MTIFEVAL_DATASET" ] || {
    echo "ERROR: MT IFEval EN dataset not found: $EN_MTIFEVAL_DATASET"
    echo "       Run: uv run python scripts/prepare_mtifeval_dolci.py --en-only"
    exit 1
}
[ -d "$FI_MTIFEVAL_DATASET" ] || {
    echo "ERROR: MT IFEval FI dataset not found: $FI_MTIFEVAL_DATASET"
    echo "       Run: uv run python scripts/prepare_mtifeval_dolci.py --fi-only"
    exit 1
}
export PATH="$HOME/.local/bin:$PATH"
UV=$(command -v uv) || { echo "ERROR: uv not found in PATH"; exit 1; }

# node 0 trainer, node 1 judge, nodes 2-3 inference.
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
[ "${#NODES[@]}" -eq 4 ] || { echo "ERROR: this recipe needs exactly 4 nodes, got ${#NODES[@]}"; exit 1; }
TRAIN_NODE="${NODES[0]}"
JUDGE_NODE="${NODES[1]}"
INF_NODES=("${NODES[@]:2}")
NUM_INF_INSTANCES=$(( ${#INF_NODES[@]} * 8 ))   # 16

node_ip() {
    local ip
    ip=$(srun --nodes=1 --ntasks=1 -w "$1" /usr/sbin/ip -4 addr show eno0 \
         | grep -oP 'inet \K[0-9.]+' || true)
    [ -n "$ip" ] || { echo "ERROR: could not resolve the eno0 address of $1" >&2; exit 1; }
    echo "$ip"
}
TRAIN_NODE_IP=$(node_ip "$TRAIN_NODE")
JUDGE_NODE_IP=$(node_ip "$JUDGE_NODE")
INF_NODE_IPS=()
for NODE in "${INF_NODES[@]}"; do INF_NODE_IPS+=("$(node_ip "$NODE")"); done

JUDGE_URL="http://${JUDGE_NODE_IP}:${JUDGE_PORT}"

INF_URLS=()
for n in "${!INF_NODES[@]}"; do
    for i in $(seq 0 7); do
        INF_URLS+=("http://${INF_NODE_IPS[$n]}:$((INF_PORT_BASE + i))/v1")
    done
done
BASE_URL_TOML="["
for URL in "${INF_URLS[@]}"; do BASE_URL_TOML="${BASE_URL_TOML}\"${URL}\", "; done
BASE_URL_TOML="${BASE_URL_TOML%, }]"

cd "$PRIME_RL_DIR"

JOB_MODEL_DIR="$PRIME_RL_DIR/models/job_${SLURM_JOB_ID}_model"
mkdir -p "$JOB_MODEL_DIR"
for f in "$POLICY_MODEL"/*; do
    if [ -f "$f" ]; then ln -sf "$f" "$JOB_MODEL_DIR/$(basename "$f")"; fi
done
rm -rf "$JOB_MODEL_DIR/prime"
MODEL="$JOB_MODEL_DIR"
[ -f "$MODEL/model.safetensors.index.json" ] || [ -f "$MODEL/model.safetensors" ] \
    || { echo "ERROR: $POLICY_MODEL has no safetensors — convert it before submitting"; exit 1; }

MARKER="$PRIME_RL_DIR/outputs/.jobdir-${SLURM_JOB_ID}"
if [ -f "$MARKER" ]; then
    OUTPUT_DIR=$(cat "$MARKER")
    echo "Requeue detected (restart #${SLURM_RESTART_COUNT:-?}): reusing $OUTPUT_DIR"
else
    OUTPUT_DIR="$PRIME_RL_DIR/outputs/${RUN_NAME}-$(date +%Y%m%d_%H%M%S)"
fi
FULL_RUN_NAME=$(basename "$OUTPUT_DIR")
mkdir -p "$OUTPUT_DIR/run_default"
echo "$OUTPUT_DIR" > "$MARKER"

echo "============================================"
echo "  Poro3 35B-A3B MTIFEval + CoT length (4-node): $FULL_RUN_NAME"
echo "============================================"
echo "Job:          $SLURM_JOB_ID"
echo "Trainer:      $TRAIN_NODE ($TRAIN_NODE_IP) GPUs 0-7, ep=$TRAINER_EP, impl=$TRAINER_IMPL"
echo "Judge:        $JUDGE_NODE ($JUDGE_NODE_IP) GPUs 0-7, dp=8, port $JUDGE_PORT"
for n in "${!INF_NODES[@]}"; do
    echo "Inference:    ${INF_NODES[$n]} (${INF_NODE_IPS[$n]}) GPUs 0-7, ports $INF_PORT_BASE-$((INF_PORT_BASE + 7))"
done
echo "Policy:       $NUM_INF_INSTANCES independent dp=1 instances"
echo "Broadcast:    nccl — trainer binds 0.0.0.0:$BROADCAST_PORT, workers dial $TRAIN_NODE_IP, world $((NUM_INF_INSTANCES + 1))"
echo "Envs:         english-math, finnish-math, ifeval-en, ifeval-fi, mtifeval-en, mtifeval-fi, rubric-judge-en, rubric-judge-fi"
echo "Lang reward:  weight $LANGUAGE_REWARD_WEIGHT, scope $LANGUAGE_REWARD_SCOPE (reasoning trace not scored)"
echo "CoT penalty:  num_output_tokens_weight=$COT_LENGTH_PENALTY_WEIGHT (all envs)"
echo "Model:        $POLICY_MODEL"
echo "Judge model:  $JUDGE_MODEL"
echo "Batch:        $BATCH_SIZE rollouts / $GROUP_SIZE per group, oversampling $OVERSAMPLING_FACTOR"
echo "Seq len:      $SEQ_LEN, temp $TEMPERATURE"
echo "Steps:        $MAX_STEPS, ckpt every $CKPT_INTERVAL (full state), resume in place"
echo "Output:       $OUTPUT_DIR"
echo "============================================"

# ─────────────────────────────────────────────────────────────────────────────
#   Inference configs — 48 identical servers, only the port differs
# ─────────────────────────────────────────────────────────────────────────────

for n in "${!INF_NODES[@]}"; do
    for i in $(seq 0 7); do
        cat > "$OUTPUT_DIR/infer_node_${n}_${i}.toml" << TOMLEOF
enable_fp32_lm_head = false

[model]
name = "$MODEL"
max_model_len = $SEQ_LEN

[parallel]
tp = 1

[server]
port = $((INF_PORT_BASE + i))

[weight_broadcast]
type = "nccl"
TOMLEOF
    done
done

cat > "$OUTPUT_DIR/judge_infer.toml" << TOMLEOF
[model]
name = "$JUDGE_MODEL"
max_model_len = $JUDGE_SEQ_LEN

[parallel]
tp = 1

[server]
port = $JUDGE_PORT
TOMLEOF

# ─────────────────────────────────────────────────────────────────────────────
#   Orchestrator config
# ─────────────────────────────────────────────────────────────────────────────

cat > "$OUTPUT_DIR/orch_config.toml" << TOMLEOF
batch_size = $BATCH_SIZE
group_size = $GROUP_SIZE
max_steps = $MAX_STEPS
max_off_policy_steps = $MAX_OFF_POLICY_STEPS
seq_len = $SEQ_LEN
oversampling_factor = $OVERSAMPLING_FACTOR

# Global default: GRPO with length penalty. All envs inherit this.
[algo]
type = "grpo"

[algo.length_penalty]
type = "linear"
num_output_tokens_weight = $COT_LENGTH_PENALTY_WEIGHT
num_input_tokens_weight = 0.0
num_turns_weight = 0.0
think_end_token_id = 248069

[model]
name = "$MODEL"

[model.client]
dp_rank_count = 1
base_url = $BASE_URL_TOML

[wandb]
project = "$WANDB_PROJECT"
name = "${FULL_RUN_NAME}-orch"
offline = false

[wandb.log_extras]
samples = false

[train.sampling]
temperature = $TEMPERATURE
max_completion_tokens = $MAX_COMPLETION_TOKENS

[renderer]
name = "qwen3.5"

[ckpt]
interval = $CKPT_INTERVAL
keep_last = $CKPT_KEEP_LAST
resume_step = -1
wait_for_weights_timeout = 1800
TOMLEOF

cat >> "$OUTPUT_DIR/orch_config.toml" << TOMLEOF

# Math envs inherit the global length penalty.

[[train.env]]
id = "math-env"
name = "english-math"

[train.env.args]
dataset_name = "$EN_MATH_DATASET"
dataset_subset = "default"
question_key = "problem"
answer_key = "answer"
math_verify_max_workers = 64
math_verify_timeout = 60

[[train.env]]
id = "math-env"
name = "finnish-math"

[train.env.args]
dataset_name = "$FI_MATH_DATASET"
dataset_subset = "default"
question_key = "translated_problem"
answer_key = "answer"
math_verify_max_workers = 64
math_verify_timeout = 60

[[train.env]]
id = "dolci-ifeval-env"
name = "ifeval-en"

[train.env.args]
dataset_name = "$EN_IFEVAL_DATASET"
reasoning_model = true
system_prompt = ""
language_reward_weight = $LANGUAGE_REWARD_WEIGHT
language_reward_scope = "$LANGUAGE_REWARD_SCOPE"

[[train.env]]
id = "dolci-ifeval-env-fi"
name = "ifeval-fi"

[train.env.args]
dataset_name = "$FI_IFEVAL_DATASET"
reasoning_model = true
system_prompt = ""
language_reward_weight = $LANGUAGE_REWARD_WEIGHT
language_reward_scope = "$LANGUAGE_REWARD_SCOPE"

# MTIFEval envs inherit the global length penalty.

[[train.env]]
id = "dolci-mtifeval-env"
name = "mtifeval-en"

[train.env.args]
dataset_name = "$EN_MTIFEVAL_DATASET"
reasoning_model = true
system_prompt = ""
language_reward_weight = $LANGUAGE_REWARD_WEIGHT
language_reward_scope = "$LANGUAGE_REWARD_SCOPE"

[[train.env]]
id = "dolci-mtifeval-env-fi"
name = "mtifeval-fi"

[train.env.args]
dataset_name = "$FI_MTIFEVAL_DATASET"
reasoning_model = true
system_prompt = ""
language_reward_weight = $LANGUAGE_REWARD_WEIGHT
language_reward_scope = "$LANGUAGE_REWARD_SCOPE"

# Rubric-judge envs inherit the global length penalty.

[[train.env]]
id = "rubric-judge-env"
name = "rubric-judge-en"

[train.env.args]
custom_rm = true
judge_model_path = "$JUDGE_MODEL"
rm_server_url = "$JUDGE_URL"
judge_prompt_style = "legacy"
max_judge_tokens = 64
dataset_path = "$EN_JUDGE_DATASET"
use_finnish = false
system_prompt = ""
language_reward_weight = $LANGUAGE_REWARD_WEIGHT
language_reward_scope = "$LANGUAGE_REWARD_SCOPE"

[[train.env]]
id = "rubric-judge-env"
name = "rubric-judge-fi"

[train.env.args]
custom_rm = true
judge_model_path = "$JUDGE_MODEL"
rm_server_url = "$JUDGE_URL"
judge_prompt_style = "legacy"
max_judge_tokens = 64
dataset_path = "$FI_JUDGE_DATASET"
use_finnish = true
system_prompt = ""
language_reward_weight = $LANGUAGE_REWARD_WEIGHT
language_reward_scope = "$LANGUAGE_REWARD_SCOPE"
TOMLEOF

cat >> "$OUTPUT_DIR/orch_config.toml" << TOMLEOF

[[pre_batch_filters]]
type = "gibberish"
enforce = false

[[pre_batch_filters]]
type = "repetition"
enforce = false

[[pre_batch_filters]]
type = "zero_advantage"
enforce = true

[weight_broadcast]
type = "nccl"
host = "$TRAIN_NODE_IP"
port = $BROADCAST_PORT
inference_world_size = $NUM_INF_INSTANCES
TOMLEOF

# ─────────────────────────────────────────────────────────────────────────────
#   Trainer config
# ─────────────────────────────────────────────────────────────────────────────

cat > "$OUTPUT_DIR/train_config.toml" << TOMLEOF
max_steps = $MAX_STEPS
matmul_precision = "highest"

[model]
name = "$MODEL"
seq_len = $SEQ_LEN
optim_cpu_offload = false
compile = "None"
impl = "$TRAINER_IMPL"
attn = "$TRAINER_ATTN"
ep = $TRAINER_EP

[model.ac]
freq = 1

[wandb]
project = "$WANDB_PROJECT"
name = "${FULL_RUN_NAME}-trainer"
offline = false

[ckpt]
interval = $CKPT_INTERVAL
keep_last = $CKPT_KEEP_LAST
weights_only = false
resume_step = -1

[loss]
type = "default"
kl_tau = $KL_TAU
dppo_mask_low = $DPPO_MASK_LOW
dppo_mask_high = $DPPO_MASK_HIGH
adv_tau = $ADV_TAU

[optim]
lr = $LR
max_norm = 1.0

[scheduler]
type = "constant"

[weight_broadcast]
type = "nccl"
host = "0.0.0.0"
port = $BROADCAST_PORT
inference_world_size = $NUM_INF_INSTANCES
TOMLEOF

# ─────────────────────────────────────────────────────────────────────────────
#   Container environment
# ─────────────────────────────────────────────────────────────────────────────

ENV_SETUP="$OUTPUT_DIR/env_setup.sh"
cat > "$ENV_SETUP" << ENVEOF
cd $PRIME_RL_DIR
export PATH="$(dirname "$UV"):\$PATH"
export TRITON_CACHE_DIR=/tmp/triton_\$(hostname)_\${SLURM_JOB_ID}
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_\$(hostname)_\${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/xdg_\$(hostname)_\${SLURM_JOB_ID}
export HOME=/tmp/home_\$(hostname)_\${SLURM_JOB_ID}
mkdir -p \$TRITON_CACHE_DIR \$TORCHINDUCTOR_CACHE_DIR \$XDG_CACHE_HOME \$HOME

export UV_PYTHON=$PRIME_RL_DIR/.venv/bin/python3
export UV_CACHE_DIR=/shared_silo/scratch/mmelnik/uv_cache
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.5
export RCCL_NET_GDR_LEVEL=2
export NCCL_SOCKET_IFNAME=eno0
export GLOO_SOCKET_IFNAME=eno0
export PYTHONUNBUFFERED=1
export FASTTEXT_LID_PATH=$LID_MODEL
ENVEOF
if [ -z "${WANDB_API_KEY:-}" ] && [ -f "$HOME/.bashrc" ]; then
    WANDB_API_KEY=$(grep -oP "(?<=WANDB_API_KEY=)['\"]?\K[^'\" ]+" "$HOME/.bashrc" | head -1 || true)
fi
if [ -n "${WANDB_API_KEY:-}" ]; then
    echo "export WANDB_API_KEY=$WANDB_API_KEY" >> "$ENV_SETUP"
fi

SING="/usr/bin/singularity exec --rocm --cleanenv --containall"
SING="$SING -B /shared_silo/scratch:/shared_silo/scratch:rw"
SING="$SING -B $HOME:$HOME:ro"
SING="$SING -B /usr/local/lib/libbnxt_re-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libbnxt_re-rdmav34.so"
SING="$SING -B /usr/share/libdrm:/usr/share/libdrm:ro"
[ -d /opt/amdgpu/share/libdrm ] && SING="$SING -B /opt/amdgpu/share/libdrm:/opt/amdgpu/share/libdrm:ro"
SING="$SING -B /tmp:/tmp:rw"
SING="$SING $CONTAINER"

$SING bash -c "source $ENV_SETUP && uv sync --all-extras"
$SING bash -c "source $ENV_SETUP && uv run python -c \"import nltk; nltk.download('punkt_tab', quiet=True)\""
$SING bash -c "source $ENV_SETUP && uv run python -m language_reward"
[ -f "$LID_MODEL" ] || { echo "ERROR: fastText LID model missing at $LID_MODEL"; exit 1; }

# ─────────────────────────────────────────────────────────────────────────────
#   Launch
# ─────────────────────────────────────────────────────────────────────────────

PIDS=()

for n in "${!INF_NODES[@]}"; do
    echo "Starting 8 inference instances on ${INF_NODES[$n]}..."
    srun --nodes=1 --ntasks=1 --nodelist="${INF_NODES[$n]}" --job-name=inference-$n --exclusive \
        $SING bash -c "
            source $ENV_SETUP
            for i in \$(seq 0 7); do
                HIP_VISIBLE_DEVICES=\$i uv run inference \
                    @ $OUTPUT_DIR/infer_node_${n}_\${i}.toml \
                    --parallel.dp 1 \
                    --gpu-memory-utilization 0.85 \
                    > $OUTPUT_DIR/inference_node_${n}_\${i}.log 2>&1 &
            done
            wait
        " &
    PIDS+=($!)
done

echo "Starting judge server on $JUDGE_NODE, GPUs 0-7..."
srun --nodes=1 --ntasks=1 --nodelist="$JUDGE_NODE" --job-name=judge --exclusive \
    $SING bash -c "
        source $ENV_SETUP
        export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        uv run inference \
            @ $OUTPUT_DIR/judge_infer.toml \
            --parallel.dp 8 \
            --gpu-memory-utilization 0.85
    " > "$OUTPUT_DIR/judge_inference.log" 2>&1 &
PIDS+=($!)

cleanup() { kill "${PIDS[@]}" 2>/dev/null || true; }

echo "Waiting for $NUM_INF_INSTANCES policy instances and the judge (up to 1200s each)..."
for URL in "${INF_URLS[@]}" "$JUDGE_URL/v1"; do
    HEALTH="${URL%/v1}/health"
    for _ in $(seq 1 600); do
        curl -sf "$HEALTH" &>/dev/null && break
        sleep 2
    done
    curl -sf "$HEALTH" &>/dev/null || { echo "ERROR: $HEALTH never became healthy"; cleanup; exit 1; }
    echo "  $HEALTH ready."
done

echo "Starting orchestrator and trainer on $TRAIN_NODE, GPUs 0-7..."
$SING bash -c "
    source $ENV_SETUP
    export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    mkdir -p wandb

    uv run orchestrator \
        @ $OUTPUT_DIR/orch_config.toml \
        --output-dir $OUTPUT_DIR/run_default &
    ORCH_PID=\$!

    echo 'Waiting for orchestrator...'
    for i in \$(seq 1 120); do
        [ -f $OUTPUT_DIR/run_default/control/orch.toml ] && break
        sleep 1
    done
    if [ ! -f $OUTPUT_DIR/run_default/control/orch.toml ]; then
        echo 'ERROR: orchestrator config not found after 120s'
        kill \$ORCH_PID 2>/dev/null
        exit 1
    fi
    sleep 5

    uv run torchrun \
        --standalone \
        --nproc-per-node 8 \
        --log-dir $OUTPUT_DIR/logs/trainer/torchrun \
        -m prime_rl.trainer.rl.train \
        @ $OUTPUT_DIR/train_config.toml \
        --output-dir $OUTPUT_DIR
"

cleanup
wait "${PIDS[@]}" 2>/dev/null || true
rm -rf "$JOB_MODEL_DIR"
echo "Done!"

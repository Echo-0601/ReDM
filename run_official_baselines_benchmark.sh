#!/usr/bin/env bash
# Official GUA / RL-S2V benchmark on CodeXGLUE GIN fold2 and BigVul GCN fold4, budgets E1/E3/E5.
# GUA is trained on CPU to run in parallel with GPU RL-S2V training/evaluation.
set -e

cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
export NUMBA_DISABLE_JIT=1

LOG_ROOT="logs/official_baselines_benchmark"
mkdir -p "$LOG_ROOT"

# ---------- Helpers ----------
train_rls2v() {
    local dataset=$1
    local target=$2
    local fold=$3
    local log=$4
    .venv_310/Scripts/python.exe scripts_train/train_rls2v_official.py \
        --dataset "$dataset" --target_model "$target" --fold "$fold" \
        --max_samples 500 --num_episodes 30 --batch_size 32 --device cuda \
        > "$log" 2>&1
}

train_gua() {
    local dataset=$1
    local target=$2
    local fold=$3
    local budget=$4
    local log=$5
    .venv_310/Scripts/python.exe scripts_train/train_gua_official.py \
        --dataset "$dataset" --target_model "$target" --fold "$fold" \
        --budget "$budget" --max_samples 500 --num_epochs 60 --samples_per_epoch 200 \
        --device cpu > "$log" 2>&1
}

eval_one() {
    local dataset=$1
    local target=$2
    local fold=$3
    local method=$4
    local budget=$5
    local log=$6

    export EVAL_DATASET="$dataset"
    export TARGET_MODEL="$target"
    export EVAL_FOLDS="$fold"
    export ATTACK_MODE="$method"
    export MAX_ADD_EDGES="$budget"
    if [ "$method" = "RLS2V_OFFICIAL" ]; then
        export RLS2V_CANDIDATE_POOL=4096
        export RLS2V_VERIFY_TOPK=64
        export RLS2V_FULL_POOL=1
    fi
    .venv_310/Scripts/python.exe scripts_eval/eval_master.py > "$log" 2>&1
}

# ---------- Training ----------
echo "========== CodeXGLUE GIN fold2 RL-S2V (Official) training (GPU) =========="
train_rls2v codexglue GIN_TARGET 2 "$LOG_ROOT/train_RLS2V_OFFICIAL_codexglue_gin_fold2.log"

echo "========== BigVul GCN fold4 RL-S2V (Official) training (GPU) =========="
train_rls2v baseline_sub GCN_TARGET 4 "$LOG_ROOT/train_RLS2V_OFFICIAL_bigvul_gcn_fold4.log"

for dataset_target in "codexglue GIN_TARGET 2" "baseline_sub GCN_TARGET 4"; do
    read -r dataset target fold <<< "$dataset_target"
    echo "========== GUA (Official) training on CPU for $dataset $target fold$fold =========="
    for budget in 1 3 5; do
        train_gua "$dataset" "$target" "$fold" "$budget" \
            "$LOG_ROOT/train_GUA_OFFICIAL_${dataset}_${target}_fold${fold}_E${budget}.log"
    done
done

# ---------- Evaluation ----------
for dataset_target in "codexglue GIN_TARGET 2" "baseline_sub GCN_TARGET 4"; do
    read -r dataset target fold <<< "$dataset_target"
    for method in RLS2V_OFFICIAL GUA_OFFICIAL; do
        for budget in 1 3 5; do
            echo "========== Evaluating $method E$budget on $dataset $target fold$fold =========="
            eval_one "$dataset" "$target" "$fold" "$method" "$budget" \
                "$LOG_ROOT/eval_${method}_${dataset}_${target}_fold${fold}_E${budget}.log"
        done
    done
done

echo "========== All official baseline experiments done =========="

#!/usr/bin/env bash
# GUA / FGA / RL-S2V benchmark on CodeXGLUE GIN fold2, budgets E1/E3/E5
set -e

cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
export NUMBA_DISABLE_JIT=1
export TARGET_MODEL=GIN_TARGET
export EVAL_DATASET=codexglue
export EVAL_FOLDS=2

LOG_ROOT="logs/three_baselines_benchmark"
mkdir -p "$LOG_ROOT"

# Ensure RL-S2V model is trained for fold 2
RLS2V_MODEL="models/codexglue/rls2v_target/rls2v_fold2.pth"
if [ ! -f "$RLS2V_MODEL" ]; then
    echo "Training RL-S2V model for fold 2 ..."
    .venv_310/Scripts/python.exe scripts_train/train_rls2v.py \
        --fold 2 --max_samples 2000 --num_episodes 0 --max_steps 5 \
        --candidate_pool 128 --batch_size 32 --device cuda \
        --warmup_epochs 3 --warmup_candidate_pool 128 \
        --warmup_max_samples 1000 --warmup_margin 0.05 --warmup_max_pairs 512 \
        > "$LOG_ROOT/RLS2V_train.log" 2>&1
fi

# RL-S2V uses a large, near-full candidate pool for faithful action space coverage.
export RLS2V_CANDIDATE_POOL=4096
export RLS2V_VERIFY_TOPK=64
export RLS2V_FULL_POOL=1

for METHOD in GUA FGA RLS2V; do
  for BUDGET in 1 3 5; do
    echo "========== Running $METHOD E$BUDGET =========="
    export ATTACK_MODE=$METHOD
    export MAX_ADD_EDGES=$BUDGET
    .venv_310/Scripts/python.exe scripts_eval/eval_master.py \
      > "$LOG_ROOT/${METHOD}_E${BUDGET}.log" 2>&1
  done
done

echo "========== All done =========="

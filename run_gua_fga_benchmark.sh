#!/usr/bin/env bash
# GUA & FGA benchmark on CodeXGLUE GIN fold2, budgets E1/E3/E5
set -e

cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
export NUMBA_DISABLE_JIT=1
export TARGET_MODEL=GIN_TARGET
export EVAL_DATASET=codexglue
export EVAL_FOLDS=2

LOG_ROOT="logs/gua_fga_benchmark"
mkdir -p "$LOG_ROOT"

for METHOD in GUA FGA; do
  for BUDGET in 1 3 5; do
    echo "========== Running $METHOD E$BUDGET =========="
    export ATTACK_MODE=$METHOD
    export MAX_ADD_EDGES=$BUDGET
    .venv_310/Scripts/python.exe scripts_eval/eval_master.py \
      > "$LOG_ROOT/${METHOD}_E${BUDGET}.log" 2>&1
  done
done

echo "========== All done =========="

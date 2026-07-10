#!/usr/bin/env bash
# Run official GUA / RL-S2V benchmark across CodeXGLUE GIN fold2 and BigVul GCN fold4,
# budgets E1/E3/E5. Controlled by environment variables:
#   METHOD_FILTER=GUA_OFFICIAL|RLS2V_OFFICIAL   (empty = both)
#   GUA_DEVICE=cpu|cuda                         (default = $DEVICE or cpu)
#   RL_DEVICE=cpu|cuda                          (default = $DEVICE or cuda)
#   DEVICE=cpu|cuda                             (fallback default)
set -e

cd "f:/Vulnerability Detection/Attack"

METHOD_FILTER=${METHOD_FILTER:-""}
DEVICE=${DEVICE:-cuda}
GUA_DEVICE=${GUA_DEVICE:-${DEVICE}}
RL_DEVICE=${RL_DEVICE:-${DEVICE}}

for DATASET in codexglue baseline_sub; do
  case "$DATASET" in
    codexglue)
      TARGET=GIN_TARGET
      FOLD=2
      ;;
    baseline_sub)
      TARGET=GCN_TARGET
      FOLD=4
      ;;
  esac

  for METHOD in GUA_OFFICIAL RLS2V_OFFICIAL; do
    if [ -n "$METHOD_FILTER" ] && [ "$METHOD" != "$METHOD_FILTER" ]; then
      continue
    fi

    if [ "$METHOD" = "GUA_OFFICIAL" ]; then
      RUN_DEVICE=$GUA_DEVICE
    else
      RUN_DEVICE=$RL_DEVICE
    fi

    for BUDGET in 1 3 5; do
      # RL-S2V checkpoint must exist; skip if training is still running.
      if [ "$METHOD" = "RLS2V_OFFICIAL" ]; then
        MODEL_PATH="models/${DATASET}/rls2v_official_target/rls2v_official_fold${FOLD}.pth"
        if [ ! -f "$MODEL_PATH" ]; then
          echo "SKIP: $MODEL_PATH not found"
          continue
        fi
      fi

      export EVAL_DATASET="$DATASET"
      export TARGET_MODEL="$TARGET"
      export ATTACK_MODE="$METHOD"
      export MAX_ADD_EDGES="$BUDGET"
      export EVAL_FOLDS="$FOLD"
      export FORCE_DEVICE="$RUN_DEVICE"

      echo "=== $(date '+%Y-%m-%d %H:%M:%S')  DATASET=$DATASET TARGET=$TARGET METHOD=$METHOD BUDGET=$BUDGET DEVICE=$RUN_DEVICE ==="
      .venv_310/Scripts/python.exe scripts_eval/eval_master.py
    done
  done
done

echo "=== Official benchmark finished at $(date '+%Y-%m-%d %H:%M:%S') ==="

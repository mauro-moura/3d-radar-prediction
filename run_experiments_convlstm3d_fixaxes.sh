#!/usr/bin/env bash
# ConvLSTM3D on the full 6-level cube with the axis bug fixed (--fix-axes:
# (lat, lon, alt) is transposed to (alt, lat, lon) instead of reshaped).
#
# Same protocol as the single-level CMAX run (run_experiments_cmax.sh), so the
# two are directly comparable: ONE training run, no grid search / CV, with the
# paper's best ConvLSTM3D hyperparameters (batch 8, 100 epochs, filters 16,8),
# all training windows, validation_split 0.15, EarlyStopping.
#
# Evaluations:
#   A. CMAX target (column max): 6-level fixed model reduced with max over
#      altitude vs the 1-level models already trained (EXP_1L=cmax) and the
#      legacy 6-level models  -> "does altitude help?"
#   B. Full 6-level target: fixed vs legacy ConvLSTM3D, per altitude.
#
# Launched on the fatnode with:
#   SCRIPT=run_experiments_convlstm3d_fixaxes.sh bash run_fatnode.sh
#
# Variables you can override:
#   PYTHON=python3  EXP=convlstm3d_fixaxes  EXP_1L=cmax
#   SKIP_TRAIN=1    only evaluate
#   SKIP_PYSTEPS=1  no PySTEPS baseline (it is slow on 6 levels)
#   SCALER=scaler_all_days.save (default if present, else scaler.save)
#   CONVLSTM_3D, DLINEAR_3D   legacy full-altitude models
#   CL_BATCH=8 CL_EPOCHS=100 CL_FILTERS=16,8
#   EVAL_ARGS="..."           extra args for evaluate_models.py (both evaluations)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
EXP=${EXP:-convlstm3d_fixaxes}
EXP_1L=${EXP_1L:-cmax}
TRAIN_3D=output_data/train_data.nc
TEST_3D=output_data/test_data.nc
TRAIN_1L=output_data/train_data_cmax.nc
TEST_1L=output_data/test_data_cmax.nc
if [[ -z "${SCALER:-}" ]]; then
    if [[ -e scaler_all_days.save ]]; then SCALER=scaler_all_days.save; else SCALER=scaler.save; fi
fi
CONVLSTM_3D=${CONVLSTM_3D:-outputs/ConvLSTM_12_test_run.h5}
DLINEAR_3D=${DLINEAR_3D:-outputs/DLinear_final_model_kernel_fix.keras}
CONVLSTM_FIX=outputs/ConvLSTM_final_model_${EXP}.keras
DLINEAR_1L=outputs/DLinear_final_model_${EXP_1L}.keras
CONVLSTM_1L=outputs/ConvLSTM_final_model_${EXP_1L}.keras
STAMP=$(date +%Y%m%d_%H%M%S)
OUT_CMAX=${OUT_CMAX:-outputs/eval_${EXP}_cmax_${STAMP}}
OUT_3D=${OUT_3D:-outputs/eval_${EXP}_6levels_${STAMP}}
CL_BATCH=${CL_BATCH:-8}; CL_EPOCHS=${CL_EPOCHS:-100}; CL_FILTERS=${CL_FILTERS:-16,8}
export TF_CPP_MIN_LOG_LEVEL=${TF_CPP_MIN_LOG_LEVEL:-2}

echo "== $(date) | host $(hostname) | python: $($PYTHON --version 2>&1) | scaler: $SCALER"
$PYTHON -c "import tensorflow as tf; print('TF', tf.__version__, '| GPUs:', tf.config.list_physical_devices('GPU'))"

if [[ "${SKIP_TRAIN:-0}" != 1 ]]; then
    echo "== [1/3] ConvLSTM3D, 6 levels, fixed axes (single run: batch $CL_BATCH, epochs $CL_EPOCHS, filters $CL_FILTERS) — $(date)"
    $PYTHON model_train_grid_search_convlstm_cli.py --data-path "$TRAIN_3D" --exp-name "$EXP" --no-cv --fix-axes \
        --filters "$CL_FILTERS" --batch-sizes "$CL_BATCH" --epochs "$CL_EPOCHS"
else
    echo "== [1/3] skipped training"
fi

PYSTEPS_FLAG=""
if [[ "${SKIP_PYSTEPS:-0}" != 1 ]] && $PYTHON -c "import pysteps, cv2" >/dev/null 2>&1; then
    PYSTEPS_FLAG="--pysteps"
fi

if [[ ! -e "$TEST_1L" ]]; then
    $PYTHON make_cmax_data.py --inputs "$TRAIN_3D" "$TEST_3D" --outputs "$TRAIN_1L" "$TEST_1L"
fi

echo "== [2/3] Evaluation A: CMAX target — $(date)"
# shellcheck disable=SC2086
$PYTHON evaluate_models.py \
    --out-dir "$OUT_CMAX" \
    --test-data "$TEST_1L" --test-data-3d "$TEST_3D" --scaler "$SCALER" \
    --model "DLinear (1 level)=${DLINEAR_1L}:dlinear" \
    --model "ConvLSTM (1 level)=${CONVLSTM_1L}:convlstm" \
    --model "DLinear (6 levels, max)=${DLINEAR_3D}:dlinear:colmax" \
    --model "ConvLSTM3D legacy (6 levels, max)=${CONVLSTM_3D}:convlstm:colmax" \
    --model "ConvLSTM3D fixed (6 levels, max)=${CONVLSTM_FIX}:convlstm:colmax:fixaxes" \
    --samples 200 --alt-idx 0 --vmin 0 --vmax 70 \
    --save-preds $PYSTEPS_FLAG ${EVAL_ARGS:-}

echo "== [3/3] Evaluation B: full 6-level target — $(date)"
# shellcheck disable=SC2086
$PYTHON evaluate_models.py \
    --out-dir "$OUT_3D" \
    --test-data "$TEST_3D" --scaler "$SCALER" \
    --model "ConvLSTM3D legacy=${CONVLSTM_3D}:convlstm" \
    --model "ConvLSTM3D fixed=${CONVLSTM_FIX}:convlstm:fixaxes" \
    --samples 200 --alt-idx 0 2 4 --vmin 0 --vmax 70 \
    $PYSTEPS_FLAG ${EVAL_ARGS:-}

echo "== Finished $(date). Results: $OUT_CMAX and $OUT_3D"

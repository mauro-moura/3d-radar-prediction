#!/usr/bin/env bash
# Single-level experiment: how much does the altitude dimension help?
#
# The 6-level cubes are reduced to ONE level, the column maximum (CMAX) over
# altitude, and DLinear + ConvLSTM are retrained on it with the same grids and
# CV as the full-altitude models. Everything is evaluated against the CMAX
# test target, including the full-altitude models (prediction reduced with max
# over altitude, ":colmax"), so all rows of metrics.csv are comparable.
#
# Launched on the fatnode with:
#   SCRIPT=run_experiments_cmax.sh bash run_fatnode.sh
#
# Variables you can override:
#   PYTHON=python3
#   EXP=cmax                    experiment name (model/JSON file suffix)
#   SKIP_TRAIN=1                only evaluate
#   SKIP_DLINEAR=1 / SKIP_CONVLSTM=1   skip one of the trainings
#   SCALER=scaler_all_days.save (default if present, else scaler.save)
#   CONVLSTM_3D, DLINEAR_3D     full-altitude models for the comparison
#   EVAL_ARGS="..."             extra args for evaluate_models.py
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
EXP=${EXP:-cmax}
TRAIN_3D=output_data/train_data.nc
TEST_3D=output_data/test_data.nc
TRAIN_1L=output_data/train_data_cmax.nc
TEST_1L=output_data/test_data_cmax.nc
if [[ -z "${SCALER:-}" ]]; then
    if [[ -e scaler_all_days.save ]]; then SCALER=scaler_all_days.save; else SCALER=scaler.save; fi
fi
CONVLSTM_3D=${CONVLSTM_3D:-outputs/ConvLSTM_12_test_run.h5}
DLINEAR_3D=${DLINEAR_3D:-outputs/DLinear_final_model_kernel_fix.keras}
DLINEAR_1L=outputs/DLinear_final_model_${EXP}.keras
CONVLSTM_1L=outputs/ConvLSTM_final_model_${EXP}.keras
OUT_DIR=${OUT_DIR:-outputs/eval_${EXP}_$(date +%Y%m%d_%H%M%S)}
export TF_CPP_MIN_LOG_LEVEL=${TF_CPP_MIN_LOG_LEVEL:-2}

echo "== $(date) | host $(hostname) | python: $($PYTHON --version 2>&1) | scaler: $SCALER"
$PYTHON -c "import tensorflow as tf; print('TF', tf.__version__, '| GPUs:', tf.config.list_physical_devices('GPU'))"

echo "== [1/4] Column-max (CMAX) cubes"
if [[ ! -e "$TRAIN_1L" || ! -e "$TEST_1L" || "${REMAKE_DATA:-0}" == 1 ]]; then
    $PYTHON make_cmax_data.py --inputs "$TRAIN_3D" "$TEST_3D" --outputs "$TRAIN_1L" "$TEST_1L"
else
    echo "   reusing $TRAIN_1L and $TEST_1L (REMAKE_DATA=1 to rebuild)"
fi

if [[ "${SKIP_TRAIN:-0}" != 1 && "${SKIP_DLINEAR:-0}" != 1 ]]; then
    echo "== [2/4] DLinear grid search on CMAX — $(date)"
    $PYTHON model_train_grid_search_dlinear.py --data-path "$TRAIN_1L" --exp-name "$EXP" --kernels 3 5
else
    echo "== [2/4] skipped DLinear training"
fi

if [[ "${SKIP_TRAIN:-0}" != 1 && "${SKIP_CONVLSTM:-0}" != 1 ]]; then
    echo "== [3/4] ConvLSTM grid search on CMAX — $(date)"
    $PYTHON model_train_grid_search_convlstm_cli.py --data-path "$TRAIN_1L" --exp-name "$EXP"
else
    echo "== [3/4] skipped ConvLSTM training"
fi

PYSTEPS_FLAG=""
if $PYTHON -c "import pysteps, cv2" >/dev/null 2>&1; then
    PYSTEPS_FLAG="--pysteps"
else
    echo "WARNING: pysteps/opencv not installed -> PySTEPS baseline skipped"
fi

echo "== [4/4] Evaluation on the CMAX test target — $(date)"
# shellcheck disable=SC2086
$PYTHON evaluate_models.py \
    --out-dir "$OUT_DIR" \
    --test-data "$TEST_1L" --test-data-3d "$TEST_3D" --scaler "$SCALER" \
    --model "DLinear (1 level)=${DLINEAR_1L}:dlinear" \
    --model "ConvLSTM (1 level)=${CONVLSTM_1L}:convlstm" \
    --model "DLinear (6 levels, max)=${DLINEAR_3D}:dlinear:colmax" \
    --model "ConvLSTM3D (6 levels, max)=${CONVLSTM_3D}:convlstm:colmax" \
    --samples 200 --alt-idx 0 \
    --vmin 0 --vmax 70 \
    --save-preds $PYSTEPS_FLAG ${EVAL_ARGS:-}

echo "== Finished $(date). Results: $OUT_DIR (metrics.csv, metrics_table.tex, *.png)"

"""
Grid search + final training for ConvLSTM3D, configurable from the command line.

Same grid, CV protocol (shuffled 5-fold KFold over sliding windows, seed 42)
and data preparation (utils.prepare_data) as model_train_grid_search_convlstm.py,
which produced the paper's model. Differences:
  * data path / experiment name / grid are arguments (used for the
    single-level CMAX experiment: --data-path output_data/train_data_cmax.nc);
  * the final model is trained on ALL training windows with the best params
    (the original script reused the last fold's X_train);
  * per-fold validation MSE is saved to JSON; models are saved as .keras.

Usage:
    python model_train_grid_search_convlstm_cli.py --data-path output_data/train_data_cmax.nc --exp-name cmax
"""
import os
import json
import argparse

import numpy as np
import xarray as xr
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import KFold, ParameterGrid

from models.conv_lstm import build_model as build_convlstm
from utils import prepare_data


def make_callbacks():
    return [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
    ]


def build_model(input_shape, filters):
    model = build_convlstm(input_shape=input_shape, filters=filters)
    model.optimizer.learning_rate = 1e-3
    return model


def parse_filters(s):
    return [int(v) for v in s.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-path", default="output_data/train_data.nc")
    parser.add_argument("--target-var", default="dbzh")
    parser.add_argument("--output-path", default="outputs/")
    parser.add_argument("--exp-name", default="cmax")
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--pred-len", type=int, default=1)
    parser.add_argument("--filters", type=parse_filters, nargs="+", default=[[16, 8], [32, 16]],
                        help='e.g. --filters 16,8 32,16')
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--epochs", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-fold-models", action="store_true")
    parser.add_argument("--no-cv", action="store_true",
                        help="Skip the grid search/CV: train only the final model (grid must have one combination)")
    parser.add_argument("--fix-axes", action="store_true",
                        help="Transpose (lat,lon,alt)->(alt,lat,lon) instead of the legacy reshape (see utils.prepare_data)")
    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)
    cfg = {"architecture": "ConvLSTM", "fix_axes": args.fix_axes}

    ds = xr.open_dataset(args.data_path)
    arr = ds[args.target_var].values
    X, y = prepare_data(arr, args.seq_len, args.pred_len, cfg=cfg)
    print("fix_axes:", args.fix_axes, "| Data:", args.data_path, arr.shape, "| X shape:", X.shape, "| y shape:", y.shape)

    grid = list(ParameterGrid({
        "filters": args.filters,
        "batch_size": args.batch_sizes,
        "epochs": args.epochs,
    }))
    print(f"Total combinations: {len(grid)}")
    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    json_path = os.path.join(args.output_path, f"ConvLSTM_grid_{args.exp_name}.json")

    if args.no_cv:
        if len(grid) != 1:
            raise SystemExit(f"--no-cv needs exactly one combination, got {len(grid)}")
        print("--no-cv: skipping cross-validation, training the final model with", grid[0])
        best = {"params": grid[0]}

    results = []
    for gi, params in enumerate([] if args.no_cv else grid):
        print(f"[{gi + 1}/{len(grid)}] Testing params: {params}")
        fold_mse = []
        for fi, (train_idx, val_idx) in enumerate(kf.split(X)):
            model = build_model(X.shape[1:], params["filters"])
            model.fit(
                X[train_idx], y[train_idx],
                validation_data=(X[val_idx], y[val_idx]),
                epochs=params["epochs"],
                batch_size=params["batch_size"],
                callbacks=make_callbacks(),
                verbose=2,
            )
            val_mse = float(model.evaluate(X[val_idx], y[val_idx], verbose=0))
            fold_mse.append(val_mse)
            print(f"   fold {fi + 1}: val MSE (normalized) = {val_mse:.6f}")
            if args.save_fold_models:
                model.save(os.path.join(args.output_path, f"ConvLSTM_{args.exp_name}_g{gi}_f{fi}.keras"))

        results.append({
            "params": params,
            "fold_mse": fold_mse,
            "mse": float(np.mean(fold_mse)),
            "mse_std_across_folds": float(np.std(fold_mse, ddof=1)),
        })
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

    if not args.no_cv:
        results = sorted(results, key=lambda r: r["mse"])
        best = results[0]
        print("Grid search completed. Best:", best)
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

    bp = best["params"]
    model = build_model(X.shape[1:], bp["filters"])
    hist = model.fit(X, y, epochs=bp["epochs"], batch_size=bp["batch_size"],
                     validation_split=0.15, callbacks=make_callbacks(), verbose=2)
    final_path = os.path.join(args.output_path, f"ConvLSTM_final_model_{args.exp_name}.keras")
    model.save(final_path)
    np.save(os.path.join(args.output_path, f"ConvLSTM_final_model_hist_{args.exp_name}.npy"), hist.history)
    print("Final model saved to", final_path)


if __name__ == "__main__":
    main()

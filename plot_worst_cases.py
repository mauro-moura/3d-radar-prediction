"""Paper Fig. 5: highest-RMSE test window (and altitude) for DLinear and ConvLSTM3D.

Shows the observed and predicted reflectivity fields, one row per case. Windows that are not
temporally contiguous or contain an entirely empty volume (missing scan) are excluded.

    python plot_worst_cases.py [--eval-dir outputs/eval_kernel_fix_20261202_122225]
"""
import argparse, os
import numpy as np, xarray as xr, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--eval-dir', default='outputs/eval_kernel_fix_20261202_122225',
                help='evaluate_models.py output folder with predictions_dBZ.npz')
ap.add_argument('--test-data', default='output_data/test_data.nc')
ap.add_argument('--out', default='paper/figs/test_worst_cases.png')
args = ap.parse_args()

z = np.load(os.path.join(args.eval_dir, 'predictions_dBZ.npz'))
obs = z['obs']
names = {'Persistence': 'Persistence', 'PySTEPS (LK)': 'PySTEPS_(LK)', 'DLinear (paper)': 'DLinear_(paper)',
         'DLinear (k fixed)': 'DLinear_(k_fixed)', 'ConvLSTM3D': 'ConvLSTM3D'}
preds = {k: z[v].astype(np.float64) for k, v in names.items()}
ds = xr.open_dataset(args.test_data)
lats, lons, alts = ds.lat.values, ds.lon.values, ds.altitude.values
times = ds.time.values[10:]
full = ds['dbzh'].values
empty = np.all(full <= full.min() + 1e-9, axis=(1, 2, 3))
tall = ds.time.values
n = obs.shape[0]
contig = np.array([np.all(np.diff(tall[i:i + 11]) == np.timedelta64(10, 'm')) for i in range(n)])
valid = contig & np.array([not empty[i:i + 11].any() for i in range(n)])

cases = []
for model, label in [('DLinear (paper)', '(a) DLinear worst case'), ('ConvLSTM3D', '(b) ConvLSTM3D worst case')]:
    rmse = np.sqrt(np.nanmean((preds[model] - obs) ** 2, axis=(1, 2)))
    rmse[~valid] = np.nan
    i, a = np.unravel_index(np.nanargmax(rmse), rmse.shape)
    cases.append((i, a, f'{label}\n{str(times[i])[:16].replace("T", " ")} UTC, {alts[a]:g} m'))

extent = [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]
origin = 'lower' if lats[0] < lats[-1] else 'upper'
cols = ['Observed'] + list(preds)
fig, axes = plt.subplots(2, len(cols), figsize=(13, 4.9), constrained_layout=True, sharex=True, sharey=True)
for r, (i, a, label) in enumerate(cases):
    for j, name in enumerate(cols):
        f = obs[i, :, :, a] if j == 0 else preds[name][i, :, :, a]
        ax = axes[r, j]
        im = ax.imshow(f, origin=origin, extent=extent, cmap='viridis', vmin=0, vmax=70, aspect='auto')
        t = name if j == 0 else f'{name}\nRMSE = {np.sqrt(np.nanmean((f - obs[i, :, :, a]) ** 2)):.1f} dBZ'
        ax.set_title(t, fontsize=9)
        ax.tick_params(labelsize=7)
        if j == 0:
            ax.set_ylabel(label + '\nLatitude (°)', fontsize=9)
        if r == 1:
            ax.set_xlabel('Longitude (°)', fontsize=8)
fig.colorbar(im, ax=axes.ravel().tolist(), label='Reflectivity (dBZ)', shrink=0.8, pad=0.01)
fig.savefig(args.out, dpi=200)
print(cases)

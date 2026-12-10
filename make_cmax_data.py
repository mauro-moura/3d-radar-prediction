"""
Build single-level (column-maximum, CMAX) versions of the train/test cubes.

For every (time, lat, lon) the reflectivity is reduced with max over the
altitude axis. The cubes are already min-max normalized with one global scaler,
which is monotonic, so max(normalized) == normalized(max dBZ): the same scaler
inverts the CMAX cube to dBZ.

The altitude dimension is kept with size 1 so that utils.prepare_data, the
training scripts and evaluate_models.py work unchanged.

Usage:
    python make_cmax_data.py                       # train + test with defaults
    python make_cmax_data.py --inputs a.nc --outputs a_cmax.nc
"""
import argparse

import xarray as xr


def to_cmax(src, dst, var):
    ds = xr.open_dataset(src)
    da = ds[var]
    if "altitude" not in da.dims:
        raise SystemExit(f"{src}: '{var}' has no 'altitude' dim ({da.dims})")
    alts = ds["altitude"].values
    cmax = da.max("altitude", skipna=True).expand_dims(altitude=[0.0], axis=da.get_axis_num("altitude"))
    cmax.attrs = dict(da.attrs)
    cmax["altitude"].attrs = {"long_name": "column maximum", "source_levels_m": alts.tolist()}
    out = cmax.to_dataset(name=var)
    out.attrs = dict(ds.attrs, level="column_max", source_file=str(src))
    out.to_netcdf(dst)
    print(f"{src} {da.shape} -> {dst} {cmax.shape} (max over {len(alts)} levels: {alts.tolist()})")
    ds.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", nargs="+", default=["output_data/train_data.nc", "output_data/test_data.nc"])
    p.add_argument("--outputs", nargs="+", default=["output_data/train_data_cmax.nc", "output_data/test_data_cmax.nc"])
    p.add_argument("--target-var", default="dbzh")
    args = p.parse_args()
    if len(args.inputs) != len(args.outputs):
        raise SystemExit("--inputs and --outputs must have the same length")
    for src, dst in zip(args.inputs, args.outputs):
        to_cmax(src, dst, args.target_var)


if __name__ == "__main__":
    main()

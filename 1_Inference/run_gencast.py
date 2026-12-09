#!/usr/bin/env python3
"""GenCast 0p25deg — 120h (10-step) ensemble forecast from ERA5.

Usage:
    python run_gencast.py

Runs a 100-member ensemble forecast for each date listed in T_ZERO_LIST, in order.
Missing ERA5 data are downloaded automatically through the CDS API.

CDS credentials:
    Put the following in ~/.cdsapirc before running:
        url: https://cds.climate.copernicus.eu/api
        key: <YOUR_CDS_API_KEY>
    API key: https://cds.climate.copernicus.eu/profile
"""

import os
# Must be set before importing JAX so that only GPUs 0-3 are used
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'

import dataclasses
import dataclasses as dc_stdlib
import time
from pathlib import Path
import numpy as np
import xarray
import jax
import haiku as hk
from google.cloud import storage

from graphcast import rollout, xarray_jax, normalization, checkpoint
from graphcast import data_utils, gencast, nan_cleaning

# ===========================
# Config
# ===========================
ERA5_DIR      = "./data/ERA5/hourly"
INVARIANT_DIR = "./data/ERA5/invariant"
ERA5_CACHE_DIR = "./data/era5_download"   # download-only directory (writable)

T_ZERO_LIST = list(
    np.arange(
        np.datetime64("2022-08-27"),
        np.datetime64("2022-08-28"),  # end date is exclusive, so this runs through 10/1
        np.timedelta64(1, "D")
    )
)


NUM_STEPS           = 30    # number of steps (12 h each -> 120 h in total)
NUM_ENSEMBLE_TOTAL  = 500   # total number of ensemble members
ENSEMBLE_BATCH_SIZE = 2     # members run at once (multiple of the number of GPUs = 4)

GENCAST_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

NUM_BATCHES = NUM_ENSEMBLE_TOTAL // ENSEMBLE_BATCH_SIZE  # 5

# ===========================
# ERA5 utilities
# ===========================

def _month_str(dt):
    return np.datetime_as_string(np.datetime64(dt, "M"), unit="M").replace("-", "")


def _file_has_times(filepath, times_needed):
    """True if filepath exists and contains every timestamp in times_needed."""
    p = Path(filepath)
    if not p.exists():
        return False
    try:
        ds = xarray.open_dataset(filepath)
        time_dim = "valid_time" if "valid_time" in ds.dims else "time"
        existing = set(
            np.datetime64(str(t)[:19], "s") for t in ds[time_dim].values
        )
        needed = set(np.datetime64(str(t)[:19], "s") for t in times_needed)
        ds.close()
        return needed.issubset(existing)
    except Exception:
        return False


def _normalize_nc(tmp_path, out_path):
    """Normalize a CDS download to the existing ERA5 format (valid_time / pressure_level)."""
    ds = xarray.open_dataset(tmp_path)
    # rename time -> valid_time
    if "valid_time" not in ds.dims:
        if "time" in ds.dims:
            if "valid_time" in ds.coords and ds["valid_time"].dims == ("time",):
                ds = ds.swap_dims({"time": "valid_time"}).drop_vars("time")
            else:
                ds = ds.rename({"time": "valid_time"})
    # rename level -> pressure_level
    if "level" in ds.dims and "pressure_level" not in ds.dims:
        ds = ds.rename({"level": "pressure_level"})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    ds.load().to_netcdf(out_path)
    ds.close()
    Path(tmp_path).unlink(missing_ok=True)


def _era5_path(subdir, filename):
    """Return the cache path if the file is cached, otherwise the original ERA5_DIR path."""
    cache = Path(f"{ERA5_CACHE_DIR}/{subdir}/{filename}")
    return str(cache) if cache.exists() else f"{ERA5_DIR}/{subdir}/{filename}"


def ensure_era5_data(t_zero_list):
    """Download from CDS any ERA5 files needed for the forecasts in t_zero_list."""
    # collect required timestamps (T_ZERO + T_MINUS12)
    needed_times = sorted({
        t
        for t_zero in t_zero_list
        for t in [t_zero, t_zero - np.timedelta64(12, "h")]
    })

    SINGLE_LEVEL_VARS = [
        ("2t",  "ERA5_2t",  "2m_temperature"),
        ("msl", "ERA5_msl", "mean_sea_level_pressure"),
        ("10u", "ERA5_10u", "10m_u_component_of_wind"),
        ("10v", "ERA5_10v", "10m_v_component_of_wind"),
        ("sst", "ERA5_sst", "sea_surface_temperature"),
    ]
    
    PRESSURE_LEVEL_VARS = [
        ("t", "temperature"),
        ("z", "geopotential"),
        ("u", "u_component_of_wind"),
        ("v", "v_component_of_wind"),
        ("w", "vertical_velocity"),
        ("q", "specific_humidity"),
    ]

    months = sorted(set(_month_str(t) for t in needed_times))

    def _has_times(var_dir, filename, times_mo):
        """Check for the file in the cache, then in ERA5_DIR."""
        return (
            _file_has_times(f"{ERA5_CACHE_DIR}/{var_dir}/{filename}", times_mo)
            or _file_has_times(f"{ERA5_DIR}/{var_dir}/{filename}", times_mo)
        )

    # first check whether any files are missing
    any_missing = False
    for month in months:
        times_mo = [t for t in needed_times if _month_str(t) == month]
        for var_dir, prefix, _ in SINGLE_LEVEL_VARS:
            if not _has_times(var_dir, f"{prefix}_{month}.nc", times_mo):
                any_missing = True
                break
        if any_missing:
            break
        for var_dir, _ in PRESSURE_LEVEL_VARS:
            if not _has_times(var_dir, f"ERA5_{var_dir}_{month}.nc", times_mo):
                any_missing = True
                break
        if any_missing:
            break

    if not any_missing:
        print("[0] ERA5 data check complete: all required files exist.")
        return
    else:
        assert ERA5_CACHE_DIR.startswith("./data/era5_cache"), "Check that the download path is correct."

    # print("[0] Some ERA5 data are missing. Starting download from CDS...")

    # try:
    #     import cdsapi
    # except ImportError:
    #     import subprocess
    #     print("   installing cdsapi...")
    #     subprocess.check_call(["pip", "install", "-q", "cdsapi"])
    #     import cdsapi

    # cdsapirc = Path.home() / ".cdsapirc"
    # if not cdsapirc.exists() or "<YOUR_CDS_API_KEY>" in cdsapirc.read_text():
    #     raise RuntimeError(
    #         f"\n~/.cdsapirc does not contain a valid CDS API key.\n"
    #         f"  {cdsapirc}\n\n"
    #         "Use the following format:\n"
    #         "  url: https://cds.climate.copernicus.eu/api\n"
    #         "  key: <YOUR_CDS_API_KEY>\n\n"
    #         "API key: https://cds.climate.copernicus.eu/profile"
    #     )

    # client = cdsapi.Client()

    # for month in months:
    #     year, mo = month[:4], month[4:]
    #     times_mo = [t for t in needed_times if _month_str(t) == month]

    #     # extract required days and hours
    #     days  = sorted({str(np.datetime64(t, "D")).split("-")[2] for t in times_mo})
    #     hours = sorted({
    #         f"{(np.datetime64(t, 'h') - np.datetime64(np.datetime64(t, 'D'), 'h')).astype(int):02d}:00"
    #         for t in times_mo
    #     })
    #     print(f"\n   [{month}] days={days}, hours={hours}")

    #     # Single-level variables
    #     for var_dir, prefix, cds_name in SINGLE_LEVEL_VARS:
    #         fname = f"{prefix}_{month}.nc"
    #         if _has_times(var_dir, fname, times_mo):
    #             print(f"   {fname}: skipped (already exists)")
    #             continue
    #         out_path = f"{ERA5_CACHE_DIR}/{var_dir}/{fname}"
    #         Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    #         tmp = out_path + ".download"
    #         print(f"   downloading: {fname}  ({cds_name})", flush=True)
    #         client.retrieve(
    #             "reanalysis-era5-single-levels",
    #             {
    #                 "product_type": ["reanalysis"],
    #                 "variable": [cds_name],
    #                 "year": year,
    #                 "month": mo,
    #                 "day": days,
    #                 "time": hours,
    #                 "data_format": "netcdf",
    #                 "download_format": "unarchived",
    #             },
    #             tmp,
    #         )
    #         _normalize_nc(tmp, out_path)
    #         print(f"   done: {fname}  ->  {out_path}")

    #     # Pressure-level variables
    #     for var_dir, cds_name in PRESSURE_LEVEL_VARS:
    #         fname = f"ERA5_{var_dir}_{month}.nc"
    #         if _has_times(var_dir, fname, times_mo):
    #             print(f"   {fname}: skipped (already exists)")
    #             continue
    #         out_path = f"{ERA5_CACHE_DIR}/{var_dir}/{fname}"
    #         Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    #         tmp = out_path + ".download"
    #         print(f"   downloading: {fname}  ({cds_name})", flush=True)
    #         client.retrieve(
    #             "reanalysis-era5-pressure-levels",
    #             {
    #                 "product_type": ["reanalysis"],
    #                 "variable": [cds_name],
    #                 "pressure_level": [str(lv) for lv in GENCAST_LEVELS],
    #                 "year": year,
    #                 "month": mo,
    #                 "day": days,
    #                 "time": hours,
    #                 "data_format": "netcdf",
    #                 "download_format": "unarchived",
    #             },
    #             tmp,
    #         )
    #         _normalize_nc(tmp, out_path)
    #         print(f"   done: {fname}  ->  {out_path}")

    # print("\n[0] ERA5 download complete!")


# ===========================
# 0. Check / download ERA5 data
# ===========================
ensure_era5_data(T_ZERO_LIST)

# ===========================
# 1. Load model checkpoint
# ===========================
print("\n[1/5] Loading checkpoint...")
gcs_client = storage.Client.create_anonymous_client()
gcs_bucket = gcs_client.get_bucket("dm_graphcast")
prefix = "gencast/"

with gcs_bucket.blob(prefix + "params/GenCast 0p25deg <2019.npz").open("rb") as f:
    ckpt = checkpoint.load(f, gencast.CheckPoint)

params = ckpt.params; state = {}
task_config          = ckpt.task_config
sampler_config       = ckpt.sampler_config
noise_config         = ckpt.noise_config
noise_encoder_config = ckpt.noise_encoder_config

_sparse = ckpt.denoiser_architecture_config.sparse_transformer_config
denoiser_architecture_config = dc_stdlib.replace(
    ckpt.denoiser_architecture_config,
    sparse_transformer_config=dc_stdlib.replace(_sparse, attention_type="triblockdiag_mha"),
)
print("   attention: splash_mha -> triblockdiag_mha")

# ===========================
# 2. Load normalization stats
# ===========================
print("[2/5] Loading normalization stats...")
def load_gcs_nc(path):
    with gcs_bucket.blob(path).open("rb") as f:
        return xarray.load_dataset(f).compute()

diffs_stddev_by_level = load_gcs_nc(prefix + "stats/diffs_stddev_by_level.nc")
mean_by_level         = load_gcs_nc(prefix + "stats/mean_by_level.nc")
stddev_by_level       = load_gcs_nc(prefix + "stats/stddev_by_level.nc")
min_by_level          = load_gcs_nc(prefix + "stats/min_by_level.nc")

# ===========================
# 3. Load invariant data (shared; loaded once)
# ===========================
print("[3/5] Loading lat/lon and invariant data...")

_ref_month = _month_str(T_ZERO_LIST[0])
_ds_ref = xarray.open_dataset(_era5_path("2t", f"ERA5_2t_{_ref_month}.nc"))
TARGET_LAT = _ds_ref.latitude.values[::-1].astype(np.float32)   # -90..90
TARGET_LON = _ds_ref.longitude.values.astype(np.float32)         # 0..359.75
_ds_ref.close()
LAT_N, LON_N = len(TARGET_LAT), len(TARGET_LON)   # 721, 1440

ds_lsm  = xarray.open_dataset(f"{INVARIANT_DIR}/lsm.nc")
ds_zsfc = xarray.open_dataset(f"{INVARIANT_DIR}/z.nc")
lsm_data = (ds_lsm["lsm"].isel(time=0)
            .interp(latitude=TARGET_LAT[::-1].astype(float),
                    longitude=TARGET_LON.astype(float), method="nearest")
            .values[::-1, :].astype(np.float32))
zsfc_data = (ds_zsfc["z"].isel(time=0)
             .interp(latitude=TARGET_LAT[::-1].astype(float),
                     longitude=TARGET_LON.astype(float), method="nearest")
             .values[::-1, :].astype(np.float32))

# ===========================
# 4. Build model (shared; built once)
# ===========================
print("[4/5] Building model...")
pmap_devices = jax.local_devices()
print(f"   Using: {pmap_devices}")

def construct_wrapped_gencast():
    predictor = gencast.GenCast(
        sampler_config=sampler_config, task_config=task_config,
        denoiser_architecture_config=denoiser_architecture_config,
        noise_config=noise_config, noise_encoder_config=noise_encoder_config,
    )
    predictor = normalization.InputsAndResiduals(
        predictor, diffs_stddev_by_level=diffs_stddev_by_level,
        mean_by_level=mean_by_level, stddev_by_level=stddev_by_level,
    )
    predictor = nan_cleaning.NaNCleaner(
        predictor=predictor, reintroduce_nans=True,
        fill_value=min_by_level, var_to_clean="sea_surface_temperature",
    )
    return predictor

@hk.transform_with_state
def run_forward(inputs, targets_template, forcings):
    return construct_wrapped_gencast()(inputs, targets_template=targets_template, forcings=forcings)

run_forward_jitted = jax.jit(
    lambda rng, i, t, f: run_forward.apply(params, state, rng, i, t, f)[0])
run_forward_pmap = xarray_jax.pmap(run_forward_jitted, dim="sample")

# ===========================
# ERA5 loading function (used in the loop)
# ===========================
def _dedup_valid_time(ds):
    """If an ERA5 file has duplicate valid_time values, keep only the first."""
    _, unique_idx = np.unique(ds["valid_time"].values, return_index=True)
    if len(unique_idx) < len(ds["valid_time"]):
        ds = ds.isel(valid_time=sorted(unique_idx))
    return ds

def load2d(var_dir, era5_file_prefix, era5_varname, times):
    months = sorted(set(_month_str(t) for t in times))
    chunks = []
    for mo in months:
        path = _era5_path(var_dir, f"{era5_file_prefix}_{mo}.nc")
        ds = _dedup_valid_time(xarray.open_dataset(path))
        t_mo = [t for t in times if _month_str(t) == mo]
        chunks.append(ds[era5_varname].sel(valid_time=t_mo))
    arr = xarray.concat(chunks, dim="valid_time").sel(valid_time=times).values
    return arr[:, ::-1, :].astype(np.float32)   # (2, 721, 1440)

def load3d(var_name, era5_varname, times):
    months = sorted(set(_month_str(t) for t in times))
    levels_float = [float(l) for l in GENCAST_LEVELS]
    chunks = []
    for mo in months:
        path = _era5_path(var_name, f"ERA5_{var_name}_{mo}.nc")
        ds = _dedup_valid_time(xarray.open_dataset(path))
        t_mo = [t for t in times if _month_str(t) == mo]
        chunks.append(ds[era5_varname].sel(valid_time=t_mo, pressure_level=levels_float))
    arr = xarray.concat(chunks, dim="valid_time").sel(valid_time=times).values
    return arr[:, :, ::-1, :].astype(np.float32)  # (2, 13, 721, 1440)

# ===========================
# 5. Forecast loop over dates
# ===========================
print(f"\n[5/5] Starting forecasts for {len(T_ZERO_LIST)} dates...")
rng = jax.random.PRNGKey(42)
rngs_all = np.stack([jax.random.fold_in(rng, i) for i in range(NUM_ENSEMBLE_TOTAL)], axis=0)

t_all_start = time.time()

for date_idx, T_ZERO in enumerate(T_ZERO_LIST):
    T_MINUS12   = T_ZERO - np.timedelta64(12, "h")
    INPUT_TIMES = [T_MINUS12, T_ZERO]

    _t_str     = np.datetime_as_string(T_ZERO, unit="h").replace("-", "").replace("T", "")
    OUTPUT_DIR = Path(f"./output/gencast/gencast_{_t_str}_{NUM_STEPS*12}h")
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print(f"Date {date_idx+1}/{len(T_ZERO_LIST)}  |  Init: {T_ZERO}")
    print(f"Ensemble: {NUM_ENSEMBLE_TOTAL} members  ({NUM_BATCHES} batches × {ENSEMBLE_BATCH_SIZE})")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"GPUs: {pmap_devices}")
    print("=" * 60)

    # --- load ERA5 ---
    print("  [ERA5] loading 2D variables...")
    t2m_in = load2d("2t",  "ERA5_2t",  "t2m", INPUT_TIMES)
    msl_in = load2d("msl", "ERA5_msl", "msl", INPUT_TIMES)
    u10_in = load2d("10u", "ERA5_10u", "u10", INPUT_TIMES)
    v10_in = load2d("10v", "ERA5_10v", "v10", INPUT_TIMES)
    sst_in = load2d("sst", "ERA5_sst", "sst", INPUT_TIMES)

    print("  [ERA5] loading 3D variables...")
    t_in = load3d("t", "t", INPUT_TIMES)
    z_in = load3d("z", "z", INPUT_TIMES)
    u_in = load3d("u", "u", INPUT_TIMES)
    v_in = load3d("v", "v", INPUT_TIMES)
    w_in = load3d("w", "w", INPUT_TIMES)
    q_in = load3d("q", "q", INPUT_TIMES)

    # --- build example_batch ---
    all_dt = [T_MINUS12 + np.timedelta64(12 * i, "h") for i in range(2 + NUM_STEPS)]
    time_coord     = np.array(
        [int((t - all_dt[0]) / np.timedelta64(1, "h")) * 3_600_000_000_000 for t in all_dt],
        dtype="timedelta64[ns]")
    datetime_coord = np.array(all_dt, dtype="datetime64[ns]").reshape(1, -1)

    nan2d = np.full((NUM_STEPS, LAT_N, LON_N), np.nan, dtype=np.float32)
    nan3d = np.full((NUM_STEPS, 13,    LAT_N, LON_N), np.nan, dtype=np.float32)

    def s2(x): return np.concatenate([x, nan2d], axis=0)[np.newaxis]
    def s3(x): return np.concatenate([x, nan3d], axis=0)[np.newaxis]

    example_batch = xarray.Dataset({
        "2m_temperature":           (["batch","time","lat","lon"], s2(t2m_in)),
        "mean_sea_level_pressure":  (["batch","time","lat","lon"], s2(msl_in)),
        "10m_u_component_of_wind":  (["batch","time","lat","lon"], s2(u10_in)),
        "10m_v_component_of_wind":  (["batch","time","lat","lon"], s2(v10_in)),
        "sea_surface_temperature":  (["batch","time","lat","lon"], s2(sst_in)),
        "temperature":              (["batch","time","level","lat","lon"], s3(t_in)),
        "geopotential":             (["batch","time","level","lat","lon"], s3(z_in)),
        "u_component_of_wind":      (["batch","time","level","lat","lon"], s3(u_in)),
        "v_component_of_wind":      (["batch","time","level","lat","lon"], s3(v_in)),
        "vertical_velocity":        (["batch","time","level","lat","lon"], s3(w_in)),
        "specific_humidity":        (["batch","time","level","lat","lon"], s3(q_in)),
        "total_precipitation_12hr": (["batch","time","lat","lon"],
                                      np.full((1, 2+NUM_STEPS, LAT_N, LON_N), np.nan, dtype=np.float32)),
        "geopotential_at_surface":  (["lat","lon"], zsfc_data),
        "land_sea_mask":            (["lat","lon"], lsm_data),
    }, coords={
        "lon":      ("lon",            TARGET_LON),
        "lat":      ("lat",            TARGET_LAT),
        "level":    ("level",          np.array(GENCAST_LEVELS, dtype=np.int32)),
        "time":     ("time",           time_coord),
        "datetime": (["batch","time"], datetime_coord),
    })

    eval_inputs, eval_targets, eval_forcings = data_utils.extract_inputs_targets_forcings(
        example_batch,
        target_lead_times=slice("12h", f"{NUM_STEPS * 12}h"),
        **dataclasses.asdict(task_config),
    )
    print(f"  inputs: {dict(eval_inputs.sizes)}, targets: {dict(eval_targets.sizes)}")

    # --- run ensemble ---
    print(f"\n  Running {NUM_BATCHES} batches ({NUM_ENSEMBLE_TOTAL} members)...")
    t_date_start = time.time()

    for batch_idx in range(NUM_BATCHES):
        member_start = batch_idx * ENSEMBLE_BATCH_SIZE
        member_end   = member_start + ENSEMBLE_BATCH_SIZE
        batch_rngs   = rngs_all[member_start:member_end]

        member_files = [OUTPUT_DIR / f"ens_{m:04d}.nc" for m in range(member_start, member_end)]

        if all(f.exists() for f in member_files):
            print(f"  Batch {batch_idx+1:02d}/{NUM_BATCHES}  members {member_start:3d}-{member_end-1:3d}"
                  f"  -> already exists, skipped")
            continue

        print(f"\n  Batch {batch_idx+1:02d}/{NUM_BATCHES}  members {member_start:3d}-{member_end-1:3d}",
              flush=True)
        t_batch = time.time()

        chunks = []
        for step_idx, chunk in enumerate(rollout.chunked_prediction_generator_multiple_runs(
            predictor_fn=run_forward_pmap,
            rngs=batch_rngs,
            inputs=eval_inputs,
            targets_template=eval_targets * np.nan,
            forcings=eval_forcings,
            num_steps_per_chunk=1,
            num_samples=ENSEMBLE_BATCH_SIZE,
            pmap_devices=pmap_devices,
        )):
            if step_idx < NUM_STEPS:
                ar_step = step_idx + 1
                print(f"    AR step {ar_step:2d}/{NUM_STEPS}  (+{ar_step*12:3d}h)"
                      f"  [{time.time()-t_batch:.0f}s]", flush=True)
            chunks.append(chunk)

        batch_pred = xarray.combine_by_coords(chunks)
        batch_pred = batch_pred.assign_coords(sample=np.arange(member_start, member_end))

        # Extract T+0h ERA5 initial state (shared across all members).
        # batch_pred uses lead-time-from-T_ZERO coords (12h, 24h, ...).
        # Set T+0h coord to 0 so the concat produces [0, 12h, 24h, ...].
        t0_vars = [v for v in eval_inputs.data_vars if v in batch_pred.data_vars]
        t0_slice = (
            eval_inputs[t0_vars]
            .isel(time=slice(-1, None))          # T+0h, keeps time dim
            .squeeze("batch", drop=True)
            .drop_vars("datetime", errors="ignore")
            .assign_coords(time=[np.timedelta64(0, "ns")])  # lead time = 0
        )

        for local_idx, member_idx in enumerate(range(member_start, member_end)):
            out_file = OUTPUT_DIR / f"ens_{member_idx:04d}.nc"

            member_fc = (
                batch_pred
                .isel(sample=local_idx, drop=True)
                .squeeze(drop=True)
                .drop_vars(["datetime", "sample", "batch"], errors="ignore")
            )

            member_with_t0 = xarray.concat([t0_slice, member_fc], dim="time")

            member_with_t0 = (
                member_with_t0
                .squeeze(drop=True)
                .drop_vars(["datetime", "sample", "batch"], errors="ignore")
            )

            member_with_t0.to_netcdf(out_file)
            print(f"    saved -> {out_file.name}", flush=True)

        print(f"  batch done  [{time.time()-t_batch:.0f}s]")

    print(f"\n  {T_ZERO} done  ({(time.time()-t_date_start)/60:.1f} min)")

print(f"\nAll done!  Total time: {(time.time()-t_all_start)/60:.1f} min")
print(f"Output directory: ./output/gencast/")

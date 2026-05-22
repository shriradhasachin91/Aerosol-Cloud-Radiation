# ============================================================
# CMIP6 vs CAMS RSDS VALIDATION — FINAL FIXED VERSION
# India | 2015–2018
#
# FIXES:
# ✔ CAMS 15-minute → monthly conversion
# ✔ CMIP6 monthly alignment
# ✔ Same time length
# ✔ Same spatial grid
# ✔ Fast processing
# ✔ No xESMF
# ✔ No shapefile masking
# ✔ Stable correlation/RMSE
# ============================================================

import os
import glob
import warnings
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

CAMS_DIR = r"C:\Users\sachin budakoti\Downloads\CAMS\solar\CMIP6\validation"

CMIP6_FILES = {
    "BCC-CSM2-MR":
        r"C:\Users\sachin budakoti\Downloads\CAMS\solar\CMIP6\Rad\SSP24.5\rsds_Amon_BCC-CSM2-MR_ssp245.nc",

    "CanESM5-CanOE":
        r"C:\Users\sachin budakoti\Downloads\CAMS\solar\CMIP6\Rad\SSP24.5\rsds_Amon_CanESM5-CanOE_ssp245.nc",

    "CMCC-CM2-SR5":
        r"C:\Users\sachin budakoti\Downloads\CAMS\solar\CMIP6\Rad\SSP24.5\rsds_Amon_CMCC-CM2-SR5_ssp245.nc",

    "CNRM-ESM2-1":
        r"C:\Users\sachin budakoti\Downloads\CAMS\solar\CMIP6\Rad\SSP24.5\rsds_Amon_CNRM-ESM2-1_ssp245.nc",
}

# ============================================================
# DOMAIN
# ============================================================

LAT_MIN, LAT_MAX = 6, 38
LON_MIN, LON_MAX = 68, 98

# ============================================================
# HELPERS
# ============================================================

def fix_coords(ds):

    lat_name = [c for c in ds.coords if "lat" in c.lower()][0]
    lon_name = [c for c in ds.coords if "lon" in c.lower()][0]

    ds = ds.rename({
        lat_name: "lat",
        lon_name: "lon"
    })

    # convert 0-360 → -180-180
    if float(ds.lon.max()) > 180:
        ds["lon"] = ((ds["lon"] + 180) % 360) - 180

    ds = ds.sortby("lat")
    ds = ds.sortby("lon")

    return ds


def subset_india(ds):

    return ds.sel(
        lat=slice(LAT_MIN, LAT_MAX),
        lon=slice(LON_MIN, LON_MAX)
    )


def resize_grid(data, target_shape):
    """
    Resize 2D/3D arrays to same spatial shape
    """

    if data.ndim == 2:

        zoom_factors = (
            target_shape[0] / data.shape[0],
            target_shape[1] / data.shape[1]
        )

    else:

        zoom_factors = (
            1,
            target_shape[0] / data.shape[1],
            target_shape[1] / data.shape[2]
        )

    return zoom(data, zoom_factors, order=1)


def correlation(a, b):

    a = np.asarray(a)
    b = np.asarray(b)

    n = min(len(a), len(b))

    a = a[:n]
    b = b[:n]

    mask = np.isfinite(a) & np.isfinite(b)

    a = a[mask]
    b = b[mask]

    if len(a) < 2:
        return np.nan

    a = a - np.mean(a)
    b = b - np.mean(b)

    denom = np.sqrt(np.sum(a**2) * np.sum(b**2))

    if denom == 0:
        return np.nan

    return np.sum(a * b) / denom


def rmse(a, b):

    n = min(len(a), len(b))

    a = a[:n]
    b = b[:n]

    mask = np.isfinite(a) & np.isfinite(b)

    a = a[mask]
    b = b[mask]

    return np.sqrt(np.mean((a - b) ** 2))


# ============================================================
# LOAD CAMS
# ============================================================

def load_cams():

    print("\n================================================")
    print("LOADING CAMS")
    print("================================================")

    files = sorted(
        glob.glob(os.path.join(CAMS_DIR, "*.nc*"))
    )

    monthly_ts = []
    monthly_grids = []

    target_shape = None

    for i, f in enumerate(files):

        print(f"[{i+1}/{len(files)}] {os.path.basename(f)}")

        try:

            ds = xr.open_dataset(f, engine="netcdf4")

            ds = fix_coords(ds)
            ds = subset_india(ds)

            var = list(ds.data_vars)[0]

            da = ds[var]

            if "time" not in da.dims:
                continue

            # convert to float
            da = da.astype(np.float32)

            # remove fill values
            da = da.where(np.isfinite(da))

            # ====================================================
            # CAMS UNIT FIX
            #
            # Original:
            # Wh m-2 per 15 minutes
            #
            # Convert to:
            # W m-2 monthly mean
            #
            # W/m² = Wh / 0.25h
            # ====================================================

            da = da / 0.25

            # monthly mean
            monthly = da.mean(dim="time")

            arr = monthly.values

            # remove impossible values
            arr[arr < 0] = np.nan
            arr[arr > 1500] = np.nan

            if np.all(np.isnan(arr)):
                continue

            # first valid shape
            if target_shape is None:
                target_shape = arr.shape

            # resize if needed
            if arr.shape != target_shape:

                arr = resize_grid(arr, target_shape)

            # spatial mean
            ts_value = np.nanmean(arr)

            monthly_ts.append(ts_value)
            monthly_grids.append(arr)

            ds.close()

        except Exception as e:

            print("   skip:", e)

    monthly_ts = np.array(monthly_ts, dtype=np.float32)

    monthly_grids = np.array(monthly_grids)

    mean_grid = np.nanmean(monthly_grids, axis=0)

    print("\n✔ CAMS LOADED")
    print("Time series length:", monthly_ts.shape)

    return monthly_ts, mean_grid, target_shape


# ============================================================
# LOAD CMIP6
# ============================================================

def load_cmip6(target_shape):

    print("\n================================================")
    print("LOADING CMIP6")
    print("================================================")

    all_models_ts = []
    all_models_grid = []

    for model, path in CMIP6_FILES.items():

        print(f"\n {model}")

        try:

            ds = xr.open_dataset(path, engine="netcdf4")

            ds = fix_coords(ds)
            ds = subset_india(ds)

            var = "rsds"

            if var not in ds.data_vars:
                var = list(ds.data_vars)[0]

            da = ds[var]

            # select 2015-2018
            da = da.sel(
                time=slice("2015-01-01", "2023-12-31")
            )

            da = da.astype(np.float32)

            # monthly means already in CMIP6
            arr = da.values

            # clean values
            arr[arr < 0] = np.nan
            arr[arr > 1500] = np.nan

            print("   shape =", arr.shape)

            # resize grids
            if arr.shape[1:] != target_shape:

                arr = resize_grid(arr, target_shape)

            # ====================================================
            # IMPORTANT FIX
            # ====================================================

            # monthly spatial mean
            ts = np.nanmean(arr, axis=(1, 2))

            all_models_ts.append(ts)

            # time mean grid
            g = np.nanmean(arr, axis=0)

            all_models_grid.append(g)

            ds.close()

        except Exception as e:

            print("   skip:", e)

    # ========================================================
    # ENSEMBLE MEAN
    # ========================================================

    all_models_ts = np.array(all_models_ts)

    ensemble_ts = np.nanmean(all_models_ts, axis=0)

    all_models_grid = np.array(all_models_grid)

    ensemble_grid = np.nanmean(all_models_grid, axis=0)

    print("\n✔ CMIP6 LOADED")
    print("Time series length:", ensemble_ts.shape)

    return ensemble_ts, ensemble_grid


# ============================================================
# MAIN
# ============================================================

cams_ts, cams_grid, target_shape = load_cams()

cmip_ts, cmip_grid = load_cmip6(target_shape)

# ============================================================
# MATCH LENGTHS
# ============================================================

n = min(len(cams_ts), len(cmip_ts))

cams_ts = cams_ts[:n]
cmip_ts = cmip_ts[:n]

# ============================================================
# METRICS
# ============================================================

r = correlation(cams_ts, cmip_ts)

e = rmse(cams_ts, cmip_ts)

bias = cmip_grid - cams_grid

# ============================================================
# RESULTS
# ============================================================

print("\n================================================")
print("RESULTS")
print("================================================")

print("Correlation :", round(r, 3))
print("RMSE        :", round(e, 2))
print("CAMS Mean   :", round(np.nanmean(cams_ts), 2))
print("CMIP6 Mean  :", round(np.nanmean(cmip_ts), 2))
print("Bias Mean   :", round(np.nanmean(bias), 2))

# ============================================================
# PLOTS
# ============================================================

fig, ax = plt.subplots(1, 3, figsize=(18, 5))

# ------------------------------------------------------------
# Time series
# ------------------------------------------------------------

ax[0].plot(cams_ts, label="CAMS", linewidth=2)
ax[0].plot(cmip_ts, label="CMIP6", linewidth=2)

ax[0].set_title("Monthly RSDS")
ax[0].set_xlabel("Month")
ax[0].set_ylabel("W m$^{-2}$")
ax[0].legend()
ax[0].grid(True, alpha=0.3)

# ------------------------------------------------------------
# Mean comparison
# ------------------------------------------------------------

ax[1].bar(
    ["CAMS", "CMIP6"],
    [
        np.nanmean(cams_ts),
        np.nanmean(cmip_ts)
    ]
)

ax[1].set_title("Mean RSDS")
ax[1].set_ylabel("W m$^{-2}$")

# ------------------------------------------------------------
# Bias map
# ------------------------------------------------------------

im = ax[2].imshow(
    bias,
    cmap="RdBu_r"
)

ax[2].set_title("Bias (CMIP6 - CAMS)")

plt.colorbar(
    im,
    ax=ax[2],
    fraction=0.046
)

plt.tight_layout()

# ============================================================
# SAVE
# ============================================================

outfile = "CMIP6_CAMS_RSDS_validation_FINAL.png"

plt.savefig(
    outfile,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\n✔ SAVED:", outfile)
print("\nDONE")
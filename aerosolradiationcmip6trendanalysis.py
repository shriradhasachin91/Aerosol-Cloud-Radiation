# ============================================================
# CMIP6 AEROSOL–CLOUD–RADIATION TREND ANALYSIS
# INDIA LANDMASK ONLY | SSP5-8.5
# MANN-KENDALL + SEN'S SLOPE + 95% SIGNIFICANCE HATCHING
# ============================================================

import os
import glob
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import regionmask

import matplotlib.pyplot as plt
import seaborn as sns

import pymannkendall as mk
from scipy.stats import theilslopes

warnings.filterwarnings("ignore")

# ============================================================
# FIGURE SETTINGS
# ============================================================

plt.rcParams.update({

    "font.family": "sans-serif",

    "font.size": 18,
    "font.weight": "bold",

    "axes.labelsize": 20,
    "axes.labelweight": "bold",

    "axes.titlesize": 22,
    "axes.titleweight": "bold",

    "axes.linewidth": 2,

    "xtick.labelsize": 15,
    "ytick.labelsize": 15,

    "xtick.major.width": 2,
    "ytick.major.width": 2,

    "xtick.major.size": 6,
    "ytick.major.size": 6,

    "figure.dpi": 300,
    "savefig.dpi": 600,
    "savefig.bbox": "tight"
})

# ============================================================
# FUTURE PERIODS
# ============================================================

NEAR_FUTURE = slice("2015-01-01", "2050-12-31")
FAR_FUTURE  = slice("2070-01-01", "2100-12-31")

# ============================================================
# INDIA REGION
# ============================================================

LAT_MIN = 6
LAT_MAX = 38

LON_MIN = 68
LON_MAX = 98

# ============================================================
# OUTPUT DIRECTORY
# ============================================================

output_dir = r"C:/Users/sachin budakoti/Downloads/CAMS/solar/CMIP6/outputSSP245"

os.makedirs(output_dir, exist_ok=True)

# ============================================================
# INDIA SHAPEFILE
# ============================================================

india_shapefile = r"C:\Users\sachin budakoti\Downloads\india_boundary 1\india_boundary\india_states.gpkg"

india = gpd.read_file(india_shapefile)

# ============================================================
# VARIABLE INFORMATION
# ============================================================

variable_info = {

    "rsds": {

        "path": r"C:/Users/sachin budakoti/Downloads/CAMS/solar/CMIP6/Rad/SSP24.5",

        "cmip_var": "rsds",

        "label": "Surface Solar Radiation",

        "unit": "W m$^{-2}$"
    },

    "tas": {

        "path": r"C:/Users/sachin budakoti/Downloads/CAMS/solar/CMIP6/tas/ssp24.5",

        "cmip_var": "tas",

        "label": "Air Temperature",

        "unit": "K"
    },

    "tcc": {

        "path": r"C:/Users/sachin budakoti/Downloads/CAMS/solar/CMIP6/tcc/SSP24.5",

        "cmip_var": "clt",

        "label": "Cloud Cover",

        "unit": "%"
    },

    "hus": {

        "path": r"C:/Users/sachin budakoti/Downloads/CAMS/solar/CMIP6/huss/ssp24.5",

        "cmip_var": "huss",

        "label": "Specific Humidity",

        "unit": "kg kg$^{-1}$"
    },

    "abs550aer": {

        "path": r"C:/Users/sachin budakoti/Downloads/CAMS/solar/CMIP6/Aod/SSP24.5",

        "cmip_var": "abs550aer",

        "label": "Aerosol Optical Depth",

        "unit": "-"
    }
}

# ============================================================
# LOAD CMIP6 DATA
# ============================================================

def load_variable(var):

    folder = variable_info[var]["path"]

    cmip_var = variable_info[var]["cmip_var"]

    print("\n================================================")
    print(f"Searching variable: {var}")
    print(f"Directory: {folder}")

    files = glob.glob(
        os.path.join(folder, "**", "*.nc*"),
        recursive=True
    )

    print(f"Found {len(files)} files")

    datasets = []

    for f in files:

        print(f"Loading: {os.path.basename(f)}")

        try:

            ds = xr.open_dataset(f)

            # =================================================
            # DETECT COORDINATES
            # =================================================

            lat_name = [c for c in ds.coords if "lat" in c.lower()][0]
            lon_name = [c for c in ds.coords if "lon" in c.lower()][0]

            ds = ds.rename({
                lat_name: "lat",
                lon_name: "lon"
            })

            # =================================================
            # FIX LONGITUDE
            # =================================================

            if ds.lon.max() > 180:

                ds["lon"] = (((ds["lon"] + 180) % 360) - 180)

                ds = ds.sortby("lon")

            # =================================================
            # INDIA SUBSET
            # =================================================

            ds = ds.sel(
                lat=slice(LAT_MIN, LAT_MAX),
                lon=slice(LON_MIN, LON_MAX)
            )

            # =================================================
            # EXTRACT VARIABLE
            # =================================================

            if cmip_var in ds.data_vars:

                da = ds[cmip_var]

            else:

                da = list(ds.data_vars.values())[0]

            # =================================================
            # RENAME VARIABLE
            # =================================================

            if da.name != var:

                da = da.rename(var)

            # =================================================
            # CONVERT TIME TO STANDARD DATETIME
            # =================================================

            try:

                da["time"] = da.indexes["time"].to_datetimeindex()

            except:

                da["time"] = pd.to_datetime(
                    [str(t) for t in da.time.values]
                )

            datasets.append(da)

        except Exception as e:

            print(f"ERROR: {e}")

    return datasets

# ============================================================
# LOAD ALL VARIABLES
# ============================================================

data = {}

for var in variable_info.keys():

    datasets = load_variable(var)

    if len(datasets) > 0:

        data[var] = datasets

print("\n================================================")
print("SUCCESSFULLY LOADED VARIABLES:")
print(list(data.keys()))

# ============================================================
# INDIA LANDMASK
# ============================================================

def apply_india_landmask(da):

    mask = regionmask.mask_geopandas(
        india,
        da.lon,
        da.lat
    )

    return da.where(~np.isnan(mask))

# ============================================================
# TREND ANALYSIS FUNCTION
# ============================================================

def compute_trend_maps(var, period):

    arrays = []

    # ========================================================
    # SELECT PERIOD + MASK
    # ========================================================

    for da in data[var]:

        try:

            da = da.sel(time=period)

            da = apply_india_landmask(da)

            arrays.append(da)

        except Exception as e:

            print(e)

    # ========================================================
    # CHECK DATA
    # ========================================================

    if len(arrays) == 0:

        raise ValueError(f"No datasets available for {var}")

    # ========================================================
    # COMMON GRID
    # ========================================================

    reference = arrays[0]

    aligned = []

    for da in arrays:

        # ----------------------------------------------------
        # SPATIAL INTERPOLATION
        # ----------------------------------------------------

        da_interp = da.interp(
            lat=reference.lat,
            lon=reference.lon
        )

        # ----------------------------------------------------
        # TEMPORAL INTERPOLATION
        # ----------------------------------------------------

        da_interp = da_interp.interp(
            time=reference.time
        )

        aligned.append(da_interp)

    # ========================================================
    # ENSEMBLE MEAN
    # ========================================================

    ensemble = xr.concat(
        aligned,
        dim="model"
    ).mean(dim="model")

    # ========================================================
    # ANNUAL MEAN
    # ========================================================

    annual = ensemble.groupby("time.year").mean("time")

    years = annual.year.values

    lat = annual.lat.values
    lon = annual.lon.values

    # ========================================================
    # OUTPUT ARRAYS
    # ========================================================

    slope_map = np.full(
        (len(lat), len(lon)),
        np.nan
    )

    p_map = np.full(
        (len(lat), len(lon)),
        np.nan
    )

    # ========================================================
    # GRIDWISE TREND ANALYSIS
    # ========================================================

    for i in range(len(lat)):

        print(f"{var}: Processing row {i+1}/{len(lat)}")

        for j in range(len(lon)):

            ts = annual[:, i, j].values

            # ------------------------------------------------
            # SKIP INVALID GRIDS
            # ------------------------------------------------

            if np.isnan(ts).all():

                continue

            if np.sum(~np.isnan(ts)) < 10:

                continue

            try:

                # --------------------------------------------
                # INTERPOLATE MISSING VALUES
                # --------------------------------------------

                ts_clean = pd.Series(ts).interpolate().values

                # --------------------------------------------
                # MANN-KENDALL TEST
                # --------------------------------------------

                mk_result = mk.original_test(ts_clean)

                # --------------------------------------------
                # SEN'S SLOPE
                # --------------------------------------------

                slope, intercept, low, high = theilslopes(
                    ts_clean,
                    years,
                    0.95
                )

                slope_map[i, j] = slope
                p_map[i, j] = mk_result.p

            except:

                continue

    # ========================================================
    # CONVERT TO XARRAY
    # ========================================================

    slope_da = xr.DataArray(

        slope_map,

        coords={
            "lat": lat,
            "lon": lon
        },

        dims=["lat", "lon"]
    )

    p_da = xr.DataArray(

        p_map,

        coords={
            "lat": lat,
            "lon": lon
        },

        dims=["lat", "lon"]
    )

    return slope_da, p_da

# ============================================================
# COMPUTE TREND MAPS
# ============================================================

near_trends = {}
far_trends  = {}

for var in data.keys():

    print("\n================================================")
    print(f"Computing trends for: {var}")

    # ========================================================
    # NEAR FUTURE
    # ========================================================

    near_slope, near_p = compute_trend_maps(
        var,
        NEAR_FUTURE
    )

    near_trends[var] = {

        "slope": near_slope,
        "p": near_p
    }

    # ========================================================
    # FAR FUTURE
    # ========================================================

    far_slope, far_p = compute_trend_maps(
        var,
        FAR_FUTURE
    )

    far_trends[var] = {

        "slope": far_slope,
        "p": far_p
    }

# ============================================================
# TREND PLOT FUNCTION
# ============================================================

def plot_trend_map(
    slope_da,
    p_da,
    var,
    title,
    filename
):

    fig, ax = plt.subplots(figsize=(10, 8))

    # ========================================================
    # SYMMETRIC COLORBAR
    # ========================================================

    vmax = np.nanmax(np.abs(slope_da.values))

    levels = np.linspace(
        -vmax,
        vmax,
        21
    )

    # ========================================================
    # FILLED CONTOUR
    # ========================================================

    cf = ax.contourf(

        slope_da.lon,
        slope_da.lat,
        slope_da,

        levels=levels,

        cmap="RdBu_r",

        extend="both"
    )

    # ========================================================
    # SIGNIFICANT AREAS (p < 0.05)
    # ========================================================

    significance = p_da < 0.05

    ax.contourf(

        slope_da.lon,
        slope_da.lat,
        significance,

        levels=[0.5, 1],

        hatches=["////"],

        colors="none"
    )

    # ========================================================
    # INDIA BOUNDARY
    # ========================================================

    india.boundary.plot(
        ax=ax,
        color="black",
        linewidth=1.5
    )

    # ========================================================
    # LABELS
    # ========================================================

    ax.set_title(
        title,
        fontsize=22,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel(
        "Longitude (°E)",
        fontsize=18,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Latitude (°N)",
        fontsize=18,
        fontweight="bold"
    )

    ax.tick_params(
        axis="both",
        labelsize=14,
        width=2,
        length=6
    )

    # ========================================================
    # COLORBAR
    # ========================================================

    cbar = plt.colorbar(
        cf,
        ax=ax,
        shrink=0.8,
        pad=0.03
    )

    cbar.set_label(
        f"Sen's Slope ({variable_info[var]['unit']} year$^{{-1}}$)",
        fontsize=16,
        fontweight="bold"
    )

    cbar.ax.tick_params(
        labelsize=13,
        width=2,
        length=5
    )

    # ========================================================
    # AXIS STYLE
    # ========================================================

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, filename),
        dpi=600
    )

    plt.show()

# ============================================================
# PLOT TREND MAPS
# ============================================================

for var in near_trends.keys():

    # ========================================================
    # NEAR FUTURE
    # ========================================================

    plot_trend_map(

        near_trends[var]["slope"],
        near_trends[var]["p"],

        var,

        f"{variable_info[var]['label']} Trend (2015–2050)",

        f"{var}_near_future_trend.png"
    )

    # ========================================================
    # FAR FUTURE
    # ========================================================

    plot_trend_map(

        far_trends[var]["slope"],
        far_trends[var]["p"],

        var,

        f"{variable_info[var]['label']} Trend (2070–2100)",

        f"{var}_far_future_trend.png"
    )

# ============================================================
# COMPLETED
# ============================================================

print("\n================================================")
print("CMIP6 TREND ANALYSIS COMPLETED")
print("================================================")
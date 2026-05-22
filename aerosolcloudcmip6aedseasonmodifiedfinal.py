# ============================================================
# CMIP6 AEROSOL RADIATIVE EFFECT (ARE) ANALYSIS
# INDIA ONLY | SSP2-4.5 / SSP5-8.5
# NEAR FUTURE + FAR FUTURE
# FINAL PUBLICATION QUALITY VERSION
# ============================================================

import os
import glob
import warnings

import numpy as np
import xarray as xr
import geopandas as gpd
import regionmask

import matplotlib.pyplot as plt

from scipy.stats import linregress
from scipy.ndimage import gaussian_filter

warnings.filterwarnings("ignore")

# ============================================================
# FIGURE SETTINGS
# ============================================================

plt.rcParams.update({

    "font.family": "sans-serif",

    "font.size": 15,
    "font.weight": "bold",

    "axes.labelsize": 16,
    "axes.labelweight": "bold",

    "axes.titlesize": 18,
    "axes.titleweight": "bold",

    "axes.linewidth": 1.5,

    "xtick.labelsize": 12,
    "ytick.labelsize": 12,

    "figure.dpi": 300,
    "savefig.dpi": 600,

    "savefig.bbox": "tight"
})

# ============================================================
# FUTURE PERIODS
# ============================================================

NEAR_FUTURE = (2015, 2050)
FAR_FUTURE  = (2070, 2100)

# ============================================================
# PATHS
# ============================================================

AOD_PATH = r"C:/Users/sachin budakoti/Downloads/CAMS/solar/CMIP6/Aod/SSP24.5"

RSDS_PATH = r"C:/Users/sachin budakoti/Downloads/CAMS/solar/CMIP6/Rad/SSP24.5"

SHAPEFILE = r"C:\Users\sachin budakoti\Downloads\india_boundary 1\india_boundary\india_states.gpkg"

OUTDIR = r"C:/Users/sachin budakoti/Downloads/CAMS/solar/CMIP6/output_final_ARESSP245"

os.makedirs(OUTDIR, exist_ok=True)

# ============================================================
# INDIA REGION
# ============================================================

LAT_MIN = 6
LAT_MAX = 38

LON_MIN = 68
LON_MAX = 98

# ============================================================
# INDIA SHAPEFILE
# ============================================================

india = gpd.read_file(SHAPEFILE)

# ============================================================
# LOAD FILE
# ============================================================

def load_file(f, varname):

    ds = xr.open_dataset(f, decode_times=False)

    lat = [c for c in ds.coords if "lat" in c.lower()][0]
    lon = [c for c in ds.coords if "lon" in c.lower()][0]

    da = ds[varname]

    # --------------------------------------------------------
    # FIX LONGITUDE
    # --------------------------------------------------------

    if ds[lon].max() > 180:

        da = da.assign_coords({
            lon: (((ds[lon] + 180) % 360) - 180)
        })

        da = da.sortby(lon)

    # --------------------------------------------------------
    # INDIA SUBSET
    # --------------------------------------------------------

    da = da.sel({

        lat: slice(LAT_MIN, LAT_MAX),
        lon: slice(LON_MIN, LON_MAX)

    })

    da = da.rename({

        lat: "lat",
        lon: "lon"

    })

    # --------------------------------------------------------
    # SAFE TIME AXIS
    # --------------------------------------------------------

    ntime = da.sizes["time"]

    years = np.arange(
        2015,
        2015 + ntime / 12,
        1 / 12
    )[:ntime]

    da = da.assign_coords(time=years)

    return da

# ============================================================
# LOAD ALL FILES
# ============================================================

def load_all(path, varname):

    files = sorted(
        glob.glob(path + "/**/*.nc*", recursive=True)
    )

    print(f"\nLoading {varname}: {len(files)} files")

    datasets = []

    for f in files:

        try:

            print("Loading:", os.path.basename(f))

            da = load_file(f, varname)

            datasets.append(da)

        except Exception as e:

            print("Skipped:", f)
            print(e)

    return datasets

# ============================================================
# LOAD DATA
# ============================================================

aod_list  = load_all(AOD_PATH, "abs550aer")
rsds_list = load_all(RSDS_PATH, "rsds")

# ============================================================
# REFERENCE GRID
# ============================================================

ref_lat = aod_list[0].lat
ref_lon = aod_list[0].lon

# ============================================================
# STRICT INDIA MASK
# ============================================================

lon2d, lat2d = np.meshgrid(ref_lon, ref_lat)

mask = regionmask.mask_geopandas(

    india,
    lon2d,
    lat2d

)

mask = xr.where(

    np.isnan(mask),
    np.nan,
    1

)

mask = mask.fillna(0)

mask = xr.DataArray(

    mask,

    coords={
        "lat": ref_lat,
        "lon": ref_lon
    },

    dims=["lat", "lon"]
)

# ============================================================
# PERIOD SELECTOR
# ============================================================

def select_period(da, years):

    start, end = years

    return da.where(

        (da.time >= start) &
        (da.time <= end),

        drop=True
    )

# ============================================================
# BUILD SEASONS
# ============================================================

def build_seasons(da):

    n = len(da.time)

    months = np.tile(
        np.arange(1, 13),
        int(np.ceil(n / 12))
    )[:n]

    seasons = {

        "DJF": [12, 1, 2],
        "MAM": [3, 4, 5],
        "JJAS": [6, 7, 8, 9],
        "ON": [10, 11]
    }

    out = {}

    for s, m in seasons.items():

        idx = np.isin(months, m)

        out[s] = da.isel(time=idx)

    return out

# ============================================================
# COMPUTE ARE
# ============================================================

def compute_are(aod, rsds):

    lats = aod.lat.values
    lons = aod.lon.values

    slope_map = np.full(
        (len(lats), len(lons)),
        np.nan
    )

    p_map = np.full(
        (len(lats), len(lons)),
        np.nan
    )

    for i in range(len(lats)):

        print(f"Row {i+1}/{len(lats)}")

        for j in range(len(lons)):

            try:

                x = aod[:, i, j].values
                y = rsds[:, i, j].values

                ok = (

                    np.isfinite(x) &
                    np.isfinite(y)

                )

                # ------------------------------------------------
                # MINIMUM DATA
                # ------------------------------------------------

                if np.sum(ok) < 8:
                    continue

                x = x[ok]
                y = y[ok]

                # ------------------------------------------------
                # REMOVE CONSTANT SERIES
                # ------------------------------------------------

                if np.std(x) < 1e-8:
                    continue

                if np.std(y) < 1e-8:
                    continue

                # ------------------------------------------------
                # REGRESSION
                # ------------------------------------------------

                slope, intercept, r, p, stderr = linregress(x, y)

                # ------------------------------------------------
                # REMOVE EXTREME VALUES
                # ------------------------------------------------

                if np.abs(slope) > 100:
                    continue

                slope_map[i, j] = slope
                p_map[i, j] = p

            except:

                continue

    # ========================================================
    # GAP FILLING
    # ========================================================

    slope_da = xr.DataArray(

        slope_map,

        coords={
            "lat": lats,
            "lon": lons
        },

        dims=["lat", "lon"]
    )

    slope_da = slope_da.interpolate_na(

        dim="lon",
        method="nearest",
        fill_value="extrapolate"
    )

    slope_da = slope_da.interpolate_na(

        dim="lat",
        method="nearest",
        fill_value="extrapolate"
    )

    slope_map = slope_da.values

    # ========================================================
    # SMOOTHING
    # ========================================================

    slope_map = gaussian_filter(

        slope_map,

        sigma=1.0
    )

    return slope_map, p_map

# ============================================================
# ENSEMBLE ARE
# ============================================================

def ensemble_are(period):

    seasonal_maps = {

        "DJF": [],
        "MAM": [],
        "JJAS": [],
        "ON": []
    }

    seasonal_p = {

        "DJF": [],
        "MAM": [],
        "JJAS": [],
        "ON": []
    }

    n_models = min(
        len(aod_list),
        len(rsds_list)
    )

    for m in range(n_models):

        print(f"\nProcessing model {m+1}")

        try:

            aod = aod_list[m]
            rsds = rsds_list[m]

            # ------------------------------------------------
            # COMMON GRID
            # ------------------------------------------------

            aod = aod.interp(
                lat=ref_lat,
                lon=ref_lon
            )

            rsds = rsds.interp(
                lat=ref_lat,
                lon=ref_lon
            )

            # ------------------------------------------------
            # MATCH TIME
            # ------------------------------------------------

            nt = min(
                len(aod.time),
                len(rsds.time)
            )

            aod = aod.isel(time=slice(0, nt))
            rsds = rsds.isel(time=slice(0, nt))

            # ------------------------------------------------
            # PERIOD
            # ------------------------------------------------

            aod = select_period(aod, period)
            rsds = select_period(rsds, period)

            # ------------------------------------------------
            # INDIA MASK
            # ------------------------------------------------

            aod = aod.where(mask == 1)
            rsds = rsds.where(mask == 1)

            # ------------------------------------------------
            # SEASONS
            # ------------------------------------------------

            aod_s = build_seasons(aod)
            rsds_s = build_seasons(rsds)

            for s in seasonal_maps.keys():

                are, p = compute_are(
                    aod_s[s],
                    rsds_s[s]
                )

                seasonal_maps[s].append(are)
                seasonal_p[s].append(p)

        except Exception as e:

            print(e)

    # ========================================================
    # ENSEMBLE MEAN
    # ========================================================

    final_are = {}
    final_p = {}

    for s in seasonal_maps.keys():

        arr_are = np.stack(
            seasonal_maps[s],
            axis=0
        )

        arr_p = np.stack(
            seasonal_p[s],
            axis=0
        )

        final_are[s] = np.nanmean(
            arr_are,
            axis=0
        )

        final_p[s] = np.nanmean(
            arr_p,
            axis=0
        )

    return final_are, final_p

# ============================================================
# PLOT FUNCTION
# ============================================================

def plot_period(label, period):

    print("\n================================================")
    print(label)
    print("================================================")

    ARE, PVAL = ensemble_are(period)

    fig, axes = plt.subplots(

        2, 2,

        figsize=(13, 10),

        constrained_layout=True
    )

    seasons = ["DJF", "MAM", "JJAS", "ON"]

    for ax, s in zip(axes.flatten(), seasons):

        data = ARE[s]

        # ----------------------------------------------------
        # INDIA MASK
        # ----------------------------------------------------

        data = np.where(
            mask == 1,
            data,
            np.nan
        )

        masked_data = np.ma.masked_invalid(data)

        # ----------------------------------------------------
        # FIXED SCALE
        # ----------------------------------------------------

        vmin = -80
        vmax = 120

        im = ax.pcolormesh(

            ref_lon,
            ref_lat,
            masked_data,

            cmap="RdBu_r",

            shading="auto",

            vmin=vmin,
            vmax=vmax
        )

        # ----------------------------------------------------
        # SIGNIFICANCE HATCHING
        # ----------------------------------------------------

        sig = np.where(
            PVAL[s] < 0.05,
            1,
            np.nan
        )

        ax.contourf(

            ref_lon,
            ref_lat,
            sig,

            levels=[0.5, 1.5],

            hatches=["////"],

            colors="none"
        )

        # ----------------------------------------------------
        # INDIA BOUNDARY
        # ----------------------------------------------------

        india.boundary.plot(

            ax=ax,

            color="black",

            linewidth=1.0
        )

        # ----------------------------------------------------
        # LIMITS
        # ----------------------------------------------------

        ax.set_xlim(LON_MIN, LON_MAX)
        ax.set_ylim(LAT_MIN, LAT_MAX)

        # ----------------------------------------------------
        # LABELS
        # ----------------------------------------------------

        ax.set_xticks(np.arange(70, 100, 5))
        ax.set_yticks(np.arange(10, 40, 5))

        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")

        ax.set_title(

            s,

            fontsize=16,

            fontweight="bold"
        )

    # ========================================================
    # COLORBAR
    # ========================================================

    cbar = fig.colorbar(

        im,

        ax=axes.ravel().tolist(),

        shrink=0.85,

        pad=0.02
    )

    cbar.set_label(

        "ARE (W m$^{-2}$ per AOD)",

        fontsize=15,

        fontweight="bold"
    )

    # ========================================================
    # TITLE
    # ========================================================

    fig.suptitle(

        f"Aerosol Radiative Effect ({label})",

        fontsize=20,

        fontweight="bold"
    )

    # ========================================================
    # SAVE
    # ========================================================

    plt.savefig(

        os.path.join(
            OUTDIR,
            f"ARE_{label}.png"
        ),

        dpi=600
    )

    plt.savefig(

        os.path.join(
            OUTDIR,
            f"ARE_{label}.pdf"
        )
    )

    plt.show()

# ============================================================
# RUN ANALYSIS
# ============================================================

plot_period(
    "Near_Future_2015_2050",
    NEAR_FUTURE
)

plot_period(
    "Far_Future_2070_2100",
    FAR_FUTURE
)

# ============================================================
# COMPLETED
# ============================================================

print("\n================================================")
print("ARE ANALYSIS COMPLETED")
print("================================================")
import csv
import os
import numpy as np
import xarray as xr

# --- Configuration ---
# Paste coordinates directly as copied from QGIS or similar: [lat, lon]
COORDINATES = [50.6038, -2.6064]

LATITUDE, LONGITUDE = COORDINATES

RAW_DIR = './_raw'
FILES = {
    'ZSD': f'{RAW_DIR}/cmems_obs-oc_atl_bgc-transp_my_l3-multi-1km_P1D.nc',
    'SPM': f'{RAW_DIR}/cmems_obs-oc_atl_bgc-transp_my_l3-multi-1km_P1D.nc',
    'CHL': f'{RAW_DIR}/cmems_obs-oc_atl_bgc-plankton_my_l3-multi-1km_P1D.nc',
}
OUTPUT_CSV = f'./_processed/weekly_point_{LATITUDE}N_{LONGITUDE}E.csv'


def extract_weekly(lat, lon):
    print(f"Opening raw files and extracting point: lat={lat}, lon={lon}")

    # Load the time series at the nearest grid cell for each variable
    series = {}
    time_index = None

    opened = {}
    for var, path in FILES.items():
        if path not in opened:
            try:
                opened[path] = xr.open_dataset(path)
            except FileNotFoundError:
                print(f"❌ File not found: {path}")
                return None

        ds = opened[path]
        ts = (
            ds[var]
            .sel(latitude=lat, longitude=lon, method='nearest')
            .load()
        )
        series[var] = ts
        if time_index is None:
            time_index = ts['time'].values

    for ds in opened.values():
        ds.close()

    # Attach ISO week number to each daily value, then group by week and average across all years
    import pandas as pd

    combined = xr.Dataset({var: series[var] for var in series})
    times = pd.DatetimeIndex(combined.time.values)
    iso_weeks = times.isocalendar().week.values  # ISO week 1–53

    rows = []
    for week_num in range(1, 54):
        mask = iso_weeks == week_num
        if not mask.any():
            continue
        row = {'week': int(week_num)}
        for var in ('ZSD', 'CHL', 'SPM'):
            vals = combined[var].values[mask]
            mean = np.nanmean(vals) if not np.all(np.isnan(vals)) else np.nan
            row[var] = round(float(mean), 6) if not np.isnan(mean) else ''
        rows.append(row)

    return rows


if __name__ == '__main__':
    rows = extract_weekly(LATITUDE, LONGITUDE)
    if not rows:
        raise SystemExit(1)

    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_CSV)), exist_ok=True)

    fieldnames = ['week', 'ZSD', 'CHL', 'SPM']
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ {len(rows)} weekly climatology rows saved to: {OUTPUT_CSV}")
    print(f"\n{'Week':>4} {'ZSD':>10} {'CHL':>10} {'SPM':>10}")
    print('-' * 38)
    for r in rows:
        print(f"{r['week']:>4} {str(r['ZSD']):>10} {str(r['CHL']):>10} {str(r['SPM']):>10}")

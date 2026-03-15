import csv
import xarray as xr

# --- Configuration ---
# Paste coordinates directly as copied from QGIS or similar: [lat, lon]
COORDINATES = [50.6038, -2.6064]

LATITUDE, LONGITUDE = COORDINATES

PROCESSED_DIR = './_processed'
FILES = {
    'ZSD': f'{PROCESSED_DIR}/zsd_averaged.nc',
    'SPM': f'{PROCESSED_DIR}/SPM_averaged.nc',
    'CHL': f'{PROCESSED_DIR}/chl_averaged.nc',
}
OUTPUT_CSV = f'./_processed/monthly_point_{LATITUDE}N_{LONGITUDE}E.csv'

MONTH_NAMES = [
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December',
]

# --- Extract ---
def extract(lat, lon):
    rows = []

    datasets = {}
    for var, path in FILES.items():
        try:
            datasets[var] = xr.open_dataset(path)
        except FileNotFoundError:
            print(f"❌ File not found: {path}")
            return

    for month in range(1, 13):
        label = f'month_{str(month).zfill(2)}'
        row = {'month': month, 'month_name': MONTH_NAMES[month - 1]}

        for var, ds in datasets.items():
            var_name = f'{var}_avg_{label}'
            try:
                value = float(
                    ds[var_name]
                    .sel(lat=lat, lon=lon, method='nearest')
                    .values
                )
            except KeyError:
                # Try alternative dimension names (latitude/longitude)
                value = float(
                    ds[var_name]
                    .sel(latitude=lat, longitude=lon, method='nearest')
                    .values
                )
            row[var] = round(value, 6) if value == value else ''  # NaN → blank

        rows.append(row)

    for ds in datasets.values():
        ds.close()

    return rows


if __name__ == '__main__':
    print(f"Extracting point: lat={LATITUDE}, lon={LONGITUDE}")
    rows = extract(LATITUDE, LONGITUDE)
    if not rows:
        raise SystemExit(1)

    fieldnames = ['month', 'month_name', 'ZSD', 'CHL', 'SPM']
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ CSV saved to: {OUTPUT_CSV}")
    print(f"\n{'Month':<12} {'ZSD':>10} {'CHL':>10} {'SPM':>10}")
    print('-' * 44)
    for r in rows:
        print(f"{r['month_name']:<12} {str(r['ZSD']):>10} {str(r['CHL']):>10} {str(r['SPM']):>10}")

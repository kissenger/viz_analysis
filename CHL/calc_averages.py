
import os
import xarray as xr
import numpy as np

# --- Configuration ---
INPUT_FILE = '../_raw/cmems_obs-oc_atl_bgc-plankton_my_l3-multi-1km_P1D.nc'
OUTPUT_FILE = '../_processed/chl_averaged.nc'
VARIABLE_NAME = 'CHL'
CHUNK_SIZE = 50  # Number of time steps to load per iteration (controls peak memory)

# --- Script ---

def compute_qgis_compatible_final(input_file, output_file, var_name, chunk_size):
    """
    Computes 12 monthly climatologies and the annual mean/count, saving all 26 
    results as pure 2D variables (lat, lon) for maximum compatibility with GIS software.
    Uses a single vectorised pass over time chunks to keep memory usage bounded.
    """
    print(f"Starting QGIS-compatible computation for variable: {var_name}")

    final_dataarrays = []
    output_encoding = {}

    # 1. Open dataset
    try:
        ds = xr.open_dataset(input_file, decode_times=True)
        data_var = ds[var_name]
    except Exception as e:
        print(f"\n❌ Error opening file or finding variable '{var_name}': {e}")
        return

    # Get spatial dimensions and coordinates once
    spatial_dims = data_var.dims[1:]
    spatial_coords = {dim: ds.coords[dim] for dim in spatial_dims}
    spatial_shape = data_var.shape[1:]
    time_dim_size = data_var.sizes['time']

    # Pre-load the month index (tiny — just integers)
    months_index = data_var['time.month'].values

    # Accumulators for monthly (12, lat, lon) and annual (lat, lon)
    monthly_sum   = np.zeros((12, *spatial_shape), dtype=np.float64)
    monthly_count = np.zeros((12, *spatial_shape), dtype=np.int64)
    annual_sum    = np.zeros(spatial_shape, dtype=np.float64)
    annual_count  = np.zeros(spatial_shape, dtype=np.int64)

    # --- 2 & 3. Single pass: accumulate monthly and annual stats per chunk ---
    print("\nAccumulating monthly and annual statistics (single pass)...")

    for i in range(0, time_dim_size, chunk_size):
        chunk = data_var.isel(time=slice(i, i + chunk_size)).load().values  # (C, lat, lon)
        chunk_months = months_index[i:i + chunk_size]

        valid = ~np.isnan(chunk)
        chunk_filled = np.where(valid, chunk, 0.0)

        # Annual accumulators (vectorised over all timesteps in chunk)
        annual_sum   += chunk_filled.sum(axis=0)
        annual_count += valid.sum(axis=0)

        # Monthly accumulators (vectorised within each month present in chunk)
        for m in range(1, 13):
            mask = chunk_months == m
            if mask.any():
                monthly_sum[m - 1]   += chunk_filled[mask].sum(axis=0)
                monthly_count[m - 1] += valid[mask].sum(axis=0)

        print(f"  Processed time steps {i} to {min(i + chunk_size, time_dim_size)}")

    # Compute final means (NaN where count == 0)
    monthly_mean = np.divide(
        monthly_sum, monthly_count,
        out=np.full_like(monthly_sum, np.nan),
        where=monthly_count != 0
    )
    annual_mean = np.divide(
        annual_sum, annual_count,
        out=np.full_like(annual_sum, np.nan),
        where=annual_count != 0
    )

    # --- Build output DataArrays: monthly ---
    print("\nPreparing 12 Monthly Climatology layers...")
    for month in range(1, 13):
        label = f"month_{str(month).zfill(2)}"

        mean_da = xr.DataArray(
            monthly_mean[month - 1],
            coords=spatial_coords,
            dims=spatial_dims,
            name=f'{var_name}_avg_{label}',
            attrs={**data_var.attrs.copy(), 'grid_mapping': 'crs'}
        )
        final_dataarrays.append(mean_da)
        output_encoding[mean_da.name] = {'zlib': True, 'complevel': 4}

        count_da = xr.DataArray(
            monthly_count[month - 1],
            coords=spatial_coords,
            dims=spatial_dims,
            name=f'{var_name}_count_{label}',
            attrs={'long_name': f'Number of valid observations for {label} average', 'units': '1', 'grid_mapping': 'crs'}
        )
        final_dataarrays.append(count_da)
        output_encoding[count_da.name] = {'zlib': True, 'complevel': 4, '_FillValue': -1, 'dtype': 'int32'}

        print(f"  ✅ Prepared 2D layer for Month {month}.")

    # --- Build output DataArrays: annual ---
    label = "overall_annual"

    mean_da = xr.DataArray(
        annual_mean,
        coords=spatial_coords,
        dims=spatial_dims,
        name=f'{var_name}_avg_{label}',
        attrs={**data_var.attrs.copy(), 'grid_mapping': 'crs'}
    )
    final_dataarrays.append(mean_da)
    output_encoding[mean_da.name] = {'zlib': True, 'complevel': 4}

    count_da = xr.DataArray(
        annual_count,
        coords=spatial_coords,
        dims=spatial_dims,
        name=f'{var_name}_count_{label}',
        attrs={'long_name': f'Number of valid observations for {label} average', 'units': '1', 'grid_mapping': 'crs'}
    )
    final_dataarrays.append(count_da)
    output_encoding[count_da.name] = {'zlib': True, 'complevel': 4, '_FillValue': -1, 'dtype': 'int32'}

    print("  ✅ Prepared layer for Annual Average.")

    # 4. Combine and Save
    ds_out = xr.Dataset({da.name: da for da in final_dataarrays})

    # Attach WGS84 / EPSG:4326 CRS using CF Conventions grid_mapping variable
    _wgs84_wkt = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
                  'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433,'
                  'AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]]')
    ds_out['crs'] = xr.DataArray(
        np.int32(0),
        attrs={
            'grid_mapping_name': 'latitude_longitude',
            'longitude_of_prime_meridian': 0.0,
            'semi_major_axis': 6378137.0,
            'inverse_flattening': 298.257223563,
            'crs_wkt': _wgs84_wkt,
            'spatial_ref': _wgs84_wkt,
            'epsg_code': 'EPSG:4326',
        }
    )
    ds_out.attrs['Conventions'] = 'CF-1.8'

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

    print(f"\nSaving all 26 variables to {output_file}...")
    try:
        ds_out.to_netcdf(output_file, encoding=output_encoding)
        print(f"\n✅ Success! All 26 variables saved to: {output_file}")
    except Exception as e:
        print(f"  ❌ Error saving the combined file: {e}")

if __name__ == "__main__":
    compute_qgis_compatible_final(INPUT_FILE, OUTPUT_FILE, VARIABLE_NAME, CHUNK_SIZE)
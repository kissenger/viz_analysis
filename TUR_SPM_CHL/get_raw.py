import os
import copernicusmarine 
from dotenv import load_dotenv

load_dotenv()

if not copernicusmarine.login(check_credentials_valid=True):
  copernicusmarine.login(
    username = os.getenv("USRNAME"),
    password = os.getenv("PASSWD")
  )

# copernicusmarine.describe()

# OCEANCOLOUR_ATL_BGC_L3_MY_009_113
# > cmems_obs-oc_atl_bgc-transp_my_l3-multi-1km_P1D
# > https://data.marine.copernicus.eu/product/OCEANCOLOUR_ATL_BGC_L3_MY_009_113/services
dataset_id_multi = 'cmems_obs_oc_nws_bgc_tur-spm-chl_nrt_l4-hr-mosaic_P1D-m'
copernicusmarine.subset(
  dataset_id=dataset_id_multi,
  variables=["TUR", "SPM", "CHL"],
  minimum_longitude=float(os.getenv("MINIMUM_LONGITUDE")),
  maximum_longitude=float(os.getenv("MAXIMUM_LONGITUDE")),
  minimum_latitude=float(os.getenv("MINIMUM_LATITUDE")),
  maximum_latitude=float(os.getenv("MAXIMUM_LATITUDE")),
  start_datetime="2025-01-01T00:00:00",
  end_datetime="2025-12-31T23:59:59",
  output_filename = dataset_id_multi + ".nc",
  output_directory = "../_raw"    
)
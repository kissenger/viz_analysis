import os
import copernicusmarine 
from dotenv import load_dotenv

load_dotenv()

# Data source:
# https://data.marine.copernicus.eu/product/OCEANCOLOUR_ATL_BGC_L3_MY_009_113/services

if not copernicusmarine.login(check_credentials_valid=True):
  copernicusmarine.login(
    username = os.getenv("USRNAME"),
    password = os.getenv("PASSWD")
  )

dataset_id = 'cmems_obs-oc_atl_bgc-plankton_my_l3-olci-300m_P1D'
copernicusmarine.subset(
  dataset_id=dataset_id,
  variables=["CHL"],
  minimum_longitude=float(os.getenv("MINIMUM_LONGITUDE")),
  maximum_longitude=float(os.getenv("MAXIMUM_LONGITUDE")),
  minimum_latitude=float(os.getenv("MINIMUM_LATITUDE")),
  maximum_latitude=float(os.getenv("MAXIMUM_LATITUDE")),
  start_datetime="2017-01-01T00:00:00",
  end_datetime="2025-12-31T23:59:59",
  output_filename=dataset_id + ".nc",
  output_directory="../_raw"
)

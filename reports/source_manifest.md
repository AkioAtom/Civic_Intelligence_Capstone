# Source Manifest — Civic Intelligence Capstone

Generated: 2026-12-31T14:00:57+00:00

This manifest records what is known and explicitly marks what is unknown. Missing source URLs and original download dates were **not** invented.

## Environment

- Python: `3.14.10` (CPython)
- Platform: `Linux-7.3.10-arch1-1-x86_64-with-glibc2.44`
- Isolated environment: `.venv (isolated; global Python not modified)`
- Installed packages (23): `certifi==2026.11.20`, `charset-normalizer==3.5.3`, `geopandas==1.2.1`, `idna==3.22`, `iniconfig==2.3.1`, `networkx==3.7`, `numpy==2.6.0`, `osmnx==2.2.0`, `packaging==26.4`, `pandas==3.1.2`, `pip==26.3.1`, `pluggy==1.7.0`, `Pygments==2.21.1`, `pyogrio==0.13.0`, `pyproj==3.8.0`, `pytest==9.2.0`, `python-dateutil==4.0.0`, `requests==2.34.2`, `setuptools==84.2.1`, `shapely==2.2.0`, `tzdata==2026.6`, `urllib3==2.8.1`, `wheel==0.48.0`

## Original raw files (read-only)

| Category | File | Bytes | SHA-256 | Source URL | Retrieval date |
|---|---|---:|---|---|---|
| complaints | `data/raw/bbmp/413fa9ec-8d06-4ecb-884e-1436c5a0f5dd.csv` | 13,037,238 | `ddb1cf8081dca5ed02ad0390e0cec4c86f96f73c3919c3d6cfed0e0eab49bcd2` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |
| complaints | `data/raw/bbmp/9e7e6892-06b6-4fdc-967a-e4787562f155.csv` | 14,323,109 | `35406ac3fe5d222565dbcb2cbd234db14a227f47e2904ac737bd0cdf60f3700b` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |
| complaints | `data/raw/bbmp/b4dd8dd1-1628-4f35-9247-ef5afaad214d.csv` | 16,082,496 | `cdba2ced038cebc3df2a65406f3c1b007d9be3ecbb95e07ba736a3c6a5d65448` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |
| complaints | `data/raw/bbmp/d4419a76-e2af-44b3-aa25-369c85126f0f.csv` | 15,892,656 | `c942902b429cacc49371695c25c8ce89ca5092868243d0bbb3ef498e6c0120e2` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |
| complaints | `data/raw/bbmp/82f88d50-71c5-4203-92ac-5ccb5cabc7a2.csv` | 28,098,048 | `a627f7d8fc806f3cb8e84723040ea7e3ac10f5c9836c8c9fa3db44001c5bde33` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |
| complaints | `data/raw/bbmp/b0d6e9ff-5eef-48bf-ba86-985dbe8112d1.csv` | 18,272,067 | `56793f672e0bef58bd0dd256245c6fae7047bb3bb1d59426ffed052385121db8` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |
| boundaries | `data/raw/boundaries/1c5bbd4e-006c-4130-b278-fd6680fef91b.kml` | 3,745,694 | `83ef157474a60708df41a3b97e3a2b06d8356313485b90a8c7f6bf107833474f` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |
| boundaries | `data/raw/boundaries/806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml` | 1,195,953 | `44c721814b0bcf9faab48a09f621cb1a27cf5fc081c49d5dc1ecba0c85bee4cc` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |
| boundaries | `data/raw/boundaries/gba-369-wards-december-2025.kml` | 4,054,904 | `b61575248b0492a65d7fb06773c11a21b0e46539f4dff46f1b3021894c146c28` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |
| population | `data/raw/population/3bfa8af5-49dc-479f-8ec2-c7dbde791eef.csv` | 6,722 | `92fd5bbc15de3c2ddc3861e19d0be59295fad2fcf111d5e35b29a84853ac2b1f` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |
| population | `data/raw/population/83390055-d933-420f-82b7-608e139336c2.csv` | 16,236 | `06a1b1d6c4641c79373fa29c812f7e0746e626bd8b7c0249c97dc7ac7b1e0116` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |
| population | `data/raw/population/92ec504c-877e-44bf-a580-5ef8111d799f.csv` | 17,545 | `742cb96cfb96c0f011775e2bacab0a730a6fb07a6e5c07b4cb64964a6a286c0d` | unknown / not supplied | 2026-12-31 (filesystem mtime; original date unknown) |

## OSM retrieval and attribution

- Endpoint: `https://overpass-api.de/api/interpreter`
- Attribution: © OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright)
- License: Open Database License (ODbL) 1.0
- Query bbox (south, west, north, east): `[12.834012, 77.460103, 13.143666, 77.784051]`
- Retrieval timestamps (UTC): `2026-12-31T13:50:15+00:00` to `2026-12-31T13:51:21+00:00`

| Group | Elements | Raw JSON MB | Retrieved (UTC) | Overpass snapshot (UTC) | Cache file |
|---|---:|---:|---|---|---|
| roads | 193,333 | 114.9 | 2026-12-31T13:50:15+00:00 | 2026-12-31T13:47:53Z | `data/raw/osm/osm_roads.json.gz` |
| landuse | 20,585 | 18.9 | 2026-12-31T13:50:30+00:00 | 2026-12-31T13:48:58Z | `data/raw/osm/osm_landuse.json.gz` |
| amenity | 27,652 | 11.3 | 2026-12-31T13:50:38+00:00 | 2026-12-31T13:48:58Z | `data/raw/osm/osm_amenity.json.gz` |
| shop | 11,791 | 3.0 | 2026-12-31T13:50:53+00:00 | 2026-12-31T13:48:58Z | `data/raw/osm/osm_shop.json.gz` |
| leisure | 7,733 | 6.0 | 2026-12-31T13:51:01+00:00 | 2026-12-31T13:48:58Z | `data/raw/osm/osm_leisure.json.gz` |
| natural_water | 18,400 | 11.9 | 2026-12-31T13:51:13+00:00 | 2026-12-31T13:48:58Z | `data/raw/osm/osm_natural_water.json.gz` |
| transport | 10,600 | 6.8 | 2026-12-31T13:51:21+00:00 | 2026-12-31T13:48:58Z | `data/raw/osm/osm_transport.json.gz` |

## Open-Meteo settings and retrieval

- Endpoint: `https://archive-api.open-meteo.com/v1/archive`
- Period: `2020-02-08` to `2025-06-19`; timezone `Asia/Kolkata`
- Representative point (lon, lat): `[77.62261029, 12.98829098]` — one study-area series, **not ward-specific weather**
- Units: `{'temperature': 'degC', 'precipitation': 'mm', 'precipitation_hours': 'h', 'wind_speed': 'km/h', 'relative_humidity': '%'}`
- Models: ERA5-Land hourly for temperature and relative humidity; ERA5 daily fallback for precipitation and wind (ERA5-Land precipitation/wind returned null from Open-Meteo during testing).
- Raw chunks cached: 12 files under `data/raw/weather/`

| Chunk | Model | Time steps | Raw nulls | Retrieved (UTC) | Response grid (lat, lon, elevation m) |
|---|---|---:|---|---|---|
| `era5_land_hourly__2020-02-08_2020-12-31` | era5_land | 7,872 | 0 | 2026-12-31T13:52:23+00:00 | 13.0, 77.600006, 901.0 |
| `era5_land_hourly__2021-01-01_2021-12-31` | era5_land | 8,760 | 0 | 2026-12-31T13:52:28+00:00 | 13.0, 77.600006, 901.0 |
| `era5_land_hourly__2022-01-01_2022-12-31` | era5_land | 8,760 | 0 | 2026-12-31T13:52:34+00:00 | 13.0, 77.600006, 901.0 |
| `era5_land_hourly__2023-01-01_2023-12-31` | era5_land | 8,760 | 0 | 2026-12-31T13:52:39+00:00 | 13.0, 77.600006, 901.0 |
| `era5_land_hourly__2024-01-01_2024-12-31` | era5_land | 8,784 | 0 | 2026-12-31T13:52:45+00:00 | 13.0, 77.600006, 901.0 |
| `era5_land_hourly__2025-01-01_2025-06-19` | era5_land | 4,080 | 0 | 2026-12-31T13:52:52+00:00 | 13.0, 77.600006, 901.0 |
| `era5_daily__2020-02-08_2020-12-31` | era5 | 328 | 0 | 2026-12-31T13:52:25+00:00 | 13.0, 77.5, 901.0 |
| `era5_daily__2021-01-01_2021-12-31` | era5 | 365 | 0 | 2026-12-31T13:52:31+00:00 | 13.0, 77.5, 901.0 |
| `era5_daily__2022-01-01_2022-12-31` | era5 | 365 | 0 | 2026-12-31T13:52:36+00:00 | 13.0, 77.5, 901.0 |
| `era5_daily__2023-01-01_2023-12-31` | era5 | 365 | 0 | 2026-12-31T13:52:42+00:00 | 13.0, 77.5, 901.0 |
| `era5_daily__2024-01-01_2024-12-31` | era5 | 366 | 0 | 2026-12-31T13:52:48+00:00 | 13.0, 77.5, 901.0 |
| `era5_daily__2025-01-01_2025-06-19` | era5 | 170 | 0 | 2026-12-31T13:52:55+00:00 | 13.0, 77.5, 901.0 |

## Generated output checksums

| File | Bytes | SHA-256 |
|---|---:|---|
| `data/processed/alias_sensitivity_by_year.csv` | 870 | `fe1b8c7f9cac97118e982d297a46dee3ef39e68d017a62abe2427baad49633aa` |
| `data/processed/alias_sensitivity_correlations.csv` | 552 | `cb29b3f414dd83d857de263b26ed9b5e8f7bec7324ff14dd44b128e30eabe637` |
| `data/processed/alias_sensitivity_summary.json` | 3,731 | `2c408dfc6dea6adfdefab7872426578098e7186fc2fc849ff4fcd1f4785de1fc` |
| `data/processed/alias_sensitivity_wards.csv` | 817 | `4b2062e8b258d933c29f46451a8c055011d80f95390964ec4614f26bc75392d1` |
| `data/processed/boundary_preparation_summary.json` | 987 | `99434de8359d6e805cdb2b62c1f6aabf827e5ef0e80e3ba10836853bc9300e93` |
| `data/processed/complaint_daily_ward_counts.csv.gz` | 738,152 | `995f44c259e74b64b2166a4b4b18d0fe9e5ec331135a313c994e643143004721` |
| `data/processed/complaint_processing_summary.json` | 2,477 | `fe7ca9aca732e34feb92f7847cd9c14845819618a239b857ddb36de1b4050425` |
| `data/processed/complaint_ward_label_counts.csv` | 16,915 | `fe40e48d1b5f68e0ce8eeb07c53a04f2ca6e56ec4328c41850ac9a05bf8013f4` |
| `data/processed/non_ward_records.csv` | 635 | `2e702df60f081d51f1b45fb2aab00b71e4c80c82a50e66cb09304ec36771e0f4` |
| `data/processed/osm_group_coverage.csv` | 805 | `788137ed333e4e3603b143466d22487c02d880c5989fd9966d8c04dc8659de10` |
| `data/processed/osm_processing_summary.json` | 5,481 | `7d911d27c03db18bfce78d7a182d1ef3ba6b14cfa690a6996ac74807d968e01c` |
| `data/processed/panel_build_summary.json` | 1,294 | `03bc970d084f3b57450402b84c74d1c3e503db5fc1426437bea2e0aacca516fb` |
| `data/processed/panel_ward_day.csv.gz` | 7,678,475 | `3eeeabc950a2e4cbb6f85c0d85f442febd39786fc4487948d222b8d4e7b4021e` |
| `data/processed/population_alignment_summary.json` | 3,695 | `136dd587bef534fe5b487de97fd0d730765cfb74726664f2863e231eec51705a` |
| `data/processed/supplementary_area_road_comparison.csv` | 37,999 | `be0d4b21dfc147e759797b8f45197ea20e76dcedcc3149dc10f4b80a180fc2ab` |
| `data/processed/unassigned_complaint_labels.csv` | 472 | `4c3819599df7a5ede2f49aeaf540f8043faed8d54b0b2e2ce4373c69b802d0e0` |
| `data/processed/ward_complaint_counts.csv` | 19,434 | `f30dcf702014cd8c90c64108492e4ccd042ca144157244d58676c922786cd053` |
| `data/processed/ward_features.csv` | 185,770 | `ccd6b283f949a00dd4d70fdae82ff96134ed170a728e38417936e659dceb7ef8` |
| `data/processed/ward_osm_features.csv` | 91,573 | `cf702aee5c98d165bdf1975c6a4a0a2cb794338a4f732047f8ed72f69cc53857` |
| `data/processed/ward_population_alignment.csv` | 30,664 | `b6feef80e7bb0b76aa1f71a88552f81247a88a8c5044c90a3f14c2f867d28512` |
| `data/processed/wards_boundaries.gpkg` | 2,621,440 | `f56eda72b68d0bc207413acb5f0d8288d71d00836ff2e58c1918527e2683fd6e` |
| `data/processed/wards_crosswalk.csv` | 17,557 | `74dc2460b618a05087b27f5fff47ec6ffd97f7c84585d917622d98e4d53fa15c` |
| `data/processed/weather_daily_representative.csv` | 356,525 | `babaca5219e7a2e9164f3c712825dc6b8ed93f6cc288bdf1d0cd94434fe5a3d8` |
| `data/processed/weather_processing_summary.json` | 7,401 | `2f7e557f68254103028e83436fcd5ffcd73db05dcbcd4ba843e23b1dd201fa94` |
| `reports/data_acquisition_inventory.md` | 45,246 | `402196a68f556bb7f78e140c21993d2c3488aac98f62dc823ecba3a5a63f12b0` |
| `reports/phase_b_to_e_execution_report.md` | 19,575 | `6be088fc3353398424819c7f9068ece4803c934ea055d9f09a6bf815461a6291` |

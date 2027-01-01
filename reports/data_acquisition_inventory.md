# Data Acquisition Inventory — Civic Intelligence Capstone

**Project:** AI-Based Spatio-Temporal Civic Complaint Demand Forecasting and Capacity-Constrained Resource Allocation
**Audit date:** 2026-12-31
**Phase:** A — Project and Data Audit
**Mode:** Read-only inspection of the 12 raw files. No raw file was modified, moved, renamed, or deleted.
**Status:** Complete. Geographic processing is **paused** pending confirmation of the boundary selection and two ward-name aliases (see Section 6).

---

## 0. Executive summary

| Question | Finding |
|---|---|
| Complaint files | 6 CSV files, identical 8-column schema, **766,648 rows** total, **766,648 unique Complaint IDs** (no duplicates across or within files). |
| Complaint period | **2020-02-08 01:01:00** to **2025-06-19 12:59:00**. Each file covers one calendar year (2020 starts 8 Feb; 2025 ends 19 Jun). |
| Complaint geography | **Names only** — no ward code, no latitude/longitude, no zone column. **199 unique labels** = 198 regular wards + `NON Ward` (2 rows). |
| Boundary files | 3 KMLs: **one 198-ward BBMP file** and **two 369-ward GBA (Dec 2025) files**. |
| Compatible boundary | **`806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml` (198 BBMP wards)**. 115/198 names match after basic normalization, 81 more are spelling/transliteration variants, and the remaining 2 are semantic aliases supported by field-staff/division evidence (Section 4.4). **Needs your confirmation.** |
| Incompatible boundaries | Both 369-ward files are a newer, finer ward scheme (many old wards split) and have non-unique `ward_id` values (only 112 unique IDs for 369 polygons). **Not suitable** for linking to 2020–2025 historical complaints. |
| Census/population files | 3 files, all **ward-level** with exactly 198 ward rows each (population-level data exists, contrary to a possible concern). **`83390055-...csv`** aligns with the 198 BBMP wards (196/198 exact names, 198/198 ≥ 0.8 similarity) and totals 8,443,675 people — consistent with Census 2011 BBMP. **`3bfa8af5-...csv`** is area/road length and also aligns. **`92ec504c-...csv`** uses a *different* 198-ward layout and must **not** be joined by ward number. No file embeds an explicit "Census 2011" label or source URL. |
| Existing notebooks/scripts | **None.** `notebooks/`, `src/`, `reports/`, `dashboard/`, `models/`, `tests/`, `data/processed/`, `data/raw/osm/`, `data/raw/weather/` were all empty. |
| `README.md` | Exists as an **empty directory**, not a file. Needs correction before Phase E (question 6). |
| Reproducibility gap | Raw filenames are UUIDs/descriptive KML names with no embedded URLs or retrieval metadata. File modification times are all **2026-12-31** (17:09–18:54), which we record as the workspace retrieval date. Original source URLs should be added to a manifest if you have them. |

**Decision required before Phase B:** confirm the 198-ward boundary, the two aliases (`Someshwara → Atturu`, `Subedarapalya → Kadu Malleshwar Ward`), and how to treat the 2 `NON Ward` rows. Details and all other open items are in Section 6.

---

## 1. Project structure and environment (as found)

### 1.1 Directory contents

```text
Civic_Intelligence_Capstone/
├── dashboard/                      (empty)
├── data/
│   ├── processed/                  (empty)
│   └── raw/
│       ├── bbmp/                   6 CSV files
│       ├── boundaries/             3 KML files
│       ├── osm/                    (empty)
│       ├── population/             3 CSV files
│       └── weather/                (empty)
├── models/                         (empty)
├── notebooks/                      (empty)
├── README.md                       (empty DIRECTORY, not a file)
├── reports/                        (empty at audit time)
├── src/                            (empty)
└── tests/                          (empty)
```

- No `.git` repository was present.
- No existing notebooks, Python scripts, or reports were found anywhere in the project.
- No `requirements.txt` existed before Phase E is started.
- No data dictionary, source-URL manifest, or download log was present.

### 1.2 Runtime environment

- Python **3.14.10** (`/usr/bin/python3`), pip 26.3.1.
- Installed data/ML packages at audit time: **only `numpy` 2.5.5**. `pandas`, `geopandas`, `shapely`, `osmnx`, `pyproj`, `pytest`, `requests` etc. are **not yet installed**.
- Network probes (2026-12-31):
  - Open-Meteo archive API: **HTTP 200** (returns data).
  - Overpass API status endpoint with bare `curl`: HTTP 406 (no User-Agent sent) — needs a proper User-Agent when Phase B is reached; not yet tested with OSMnx.
  - `data.opencity.in`: HTTP 403 behind Cloudflare — raw files are already local, so no download is needed.
  - `pip download pandas==2.3.3` succeeded (cp314 wheel available), so installing dependencies for Phases B–D appears feasible.

---

## 2. Raw file manifest

All sizes and hashes below were computed from the files as found. Full SHA-256 checksums are in Appendix B.

| Category | Filename (relative to project root) | Size (bytes) | Size (MiB) | File mtime (local) |
|---|---|---:|---:|---|
| Complaint | `data/raw/bbmp/413fa9ec-8d06-4ecb-884e-1436c5a0f5dd.csv` | 13,037,238 | 12.43 | 2026-12-31 17:09:07 |
| Complaint | `data/raw/bbmp/9e7e6892-06b6-4fdc-967a-e4787562f155.csv` | 14,323,109 | 13.66 | 2026-12-31 17:09:41 |
| Complaint | `data/raw/bbmp/b4dd8dd1-1628-4f35-9247-ef5afaad214d.csv` | 16,082,496 | 15.34 | 2026-12-31 17:09:46 |
| Complaint | `data/raw/bbmp/d4419a76-e2af-44b3-aa25-369c85126f0f.csv` | 15,892,656 | 15.16 | 2026-12-31 17:09:55 |
| Complaint | `data/raw/bbmp/82f88d50-71c5-4203-92ac-5ccb5cabc7a2.csv` | 28,098,048 | 26.80 | 2026-12-31 17:10:14 |
| Complaint | `data/raw/bbmp/b0d6e9ff-5eef-48bf-ba86-985dbe8112d1.csv` | 18,272,067 | 17.43 | 2026-12-31 17:10:15 |
| Boundary | `data/raw/boundaries/806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml` | 1,195,953 | 1.14 | 2026-12-31 17:26:00 |
| Boundary | `data/raw/boundaries/gba-369-wards-december-2025.kml` | 4,054,904 | 3.87 | 2026-12-31 17:29:26 |
| Boundary | `data/raw/boundaries/1c5bbd4e-006c-4130-b278-fd6680fef91b.kml` | 3,745,694 | 3.57 | 2026-12-31 17:29:31 |
| Population | `data/raw/population/83390055-d933-420f-82b7-608e139336c2.csv` | 16,236 | 0.02 | 2026-12-31 18:52:19 |
| Population | `data/raw/population/3bfa8af5-49dc-479f-8ec2-c7dbde791eef.csv` | 6,722 | 0.01 | 2026-12-31 18:54:30 |
| Population | `data/raw/population/92ec504c-877e-44bf-a580-5ef8111d799f.csv` | 17,545 | 0.02 | 2026-12-31 18:54:39 |

**Source and retrieval date (current record):**
- Source: as stated by the project owner — BBMP complaint exports, boundary files downloaded from **OpenCity** (including BBMP/GBA boundary data), and Bengaluru Census 2011 data. The files themselves contain no URL, licence, or retrieval metadata.
- Retrieval date: the only recorded date is the filesystem modification date, **2026-12-31** (audit date). This is recorded as the workspace retrieval date, not necessarily the original download date.
- All three KMLs declare the KML 2.2 namespace; coordinates are longitude, latitude in **WGS 84 (EPSG:4326)**. The 198-ward file uses `<MultiGeometry>`/`<Polygon>`, and the 369-ward files use `<MultiGeometry>` with one or more polygons per ward.

---

## 3. Complaint data audit

### 3.1 Schema

All six CSVs share exactly these 8 columns (UTF-8 with BOM; comma-delimited; CRLF line endings):

| Column | Observed content / issues |
|---|---|
| `Complaint ID` | Unique integer-like string; 766,648 unique across all files. |
| `Category` | 21–31 distinct values per file (e.g., Electrical, Solid Waste (Garbage) Related, Road Maintenance(Engg)). |
| `Sub Category` | Free text, verbose. |
| `Grievance Date` | Timestamp string `YYYY-MM-DD HH:MM:SS.nnnnnnnnn` (**9 fractional digits / nanoseconds**). Parsing with Python's `%f` fails; use the first 19 characters (`YYYY-MM-DD HH:MM:SS`) or `datetime.fromisoformat` after truncation. All 766,648 values parsed cleanly. |
| `Ward Name` | Text name only; **no ward code/number and no coordinates** are present in any complaint file. |
| `Grievance Status` | e.g., Closed, Registered, Rejected, Resolved, Non Relevant, ReOpen, In Progress. 74 rows contain the literal string `null` (2020: 3, 2021: 17, 2025: 54). |
| `Staff Remarks` | Free text. |
| `Staff Name` | Free text, e.g., `Suresh/AEE`; includes generic handles. |

- No field was blank in any of the 766,648 rows.
- Observed timestamp hours range only from **01 to 12** (no 13–24 hours), which is a property of the export worth remembering for later time-of-day feature engineering.

### 3.2 Per-file date coverage and row counts

| File (short ID) | Year | Rows | Date min | Date max | Unique ward labels | Missing calendar days inside span |
|---|---:|---:|---|---|---:|---|
| `413fa9ec` | 2020 | 91,620 | 2020-02-08 01:01:00 | 2020-12-31 12:57:00 | 198 | 0 (starts 8 Feb) |
| `9e7e6892` | 2021 | 103,504 | 2021-01-01 01:04:00 | 2021-12-31 12:58:00 | 198 | 0 |
| `b4dd8dd1` | 2022 | 118,394 | 2022-01-01 01:07:00 | 2022-12-31 12:59:00 | 198 | 0 |
| `d4419a76` | 2023 | 119,140 | 2023-01-01 01:18:00 | 2023-12-31 12:03:00 | 198 | 1: `2023-02-20` |
| `82f88d50` | 2024 | 207,016 | 2024-01-01 01:00:00 | 2024-12-31 12:59:00 | 198 | 4: `2024-08-30`, `2024-08-31`, `2024-09-01`, `2024-09-02` |
| `b0d6e9ff` | 2025 | 126,974 | 2025-01-01 01:00:00 | 2025-06-19 12:59:00 | 199 (198 + `NON Ward`) | 0 (ends 19 Jun) |
| **Total** | **2020–2025** | **766,648** | **2020-02-08 01:01:00** | **2025-06-19 12:59:00** | **199 overall** | **5 days** |

**Overall coverage**
- Earliest complaint: **2020-02-08 01:01:00**; latest complaint: **2025-06-19 12:59:00**.
- Inclusive calendar span: **1,959 dates** (2020-02-08 through 2025-06-19 inclusive; 1,958-day elapsed interval). **1,954 distinct dates** have at least one complaint; the **5 dates with no complaint** are the 1 missing date in 2023 and 4 missing dates in 2024 listed above.
- No complaints exist for 2020-01-01 to 2020-02-07, and none after 2025-06-19.
- Every one of the six files contains all 198 regular ward names; only `b0d6e9ff` (2025) has an extra label, `NON Ward`, with 2 rows (2025-05-15 and 2025-05-22, both E-Khata / Kaveri technical issues).
- **No duplicate `Complaint ID`** within any file or across the six files.

### 3.3 Ward labels in complaint data

- **199 unique `Ward Name` values overall**: 198 regular wards + `NON Ward`.
- No numeric ward identifier is present in the complaints; all geographic linkage must be done through the 198 names.
- Complaint counts per regular ward range from **464** (`Subhash Nagar`) to **18,323** (`Jnanabharathi Ward`).
- Highest-volume wards: Jnanabharathi Ward (18,323), Horamavu (17,437), Rajarajeshwari Nagar (17,047), Begur (16,353), Thanisandra (14,846), Hemmigepura (14,396), Bellandur (13,255), Jakkur (12,700), Uttarahalli (12,114), Someshwara (11,376).
- Lowest-volume regular wards: Subhash Nagar (464), Padarayanapura (465), Lakshmidevi Nagar (661), Rayapuram (663), Okalipuram (722), Dayananda Nagar (749), Muneshwara Nagar (760), Devarajeevanahalli (762), Prakash Nagar (817), Chalavadipalya (839).
- The complete name list and its mapping to the 198 ward numbers are in **Appendix A** (198 rows).

---

## 4. Boundary files audit

### 4.1 Inventory and geometry counts

| File | Title / structure | Placemarks (wards) | Total `<Polygon>` elements | Unique ward names | Unique IDs | Bounding box (lon/lat) | Verdict |
|---|---|---:|---:|---:|---|---|---|
| `806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml` | Document name `BBMP Wards`; flat Placemark list; `<ExtendedData><Data>` | **198** | **204** | 198 (`Ward Name`) | 198 placemark names `Ward 1` … `Ward 198` (contains NBSP) | 77.460103–77.784051 E, 12.834012–13.143666 N | **Compatible — recommended** |
| `1c5bbd4e-006c-4130-b278-fd6680fef91b.kml` | KML `<Schema name="wards">`; Folder `wards`; `<SimpleData>` | **369** | **374** | 369 (`ward_name`) | **`ward_id` only 112 unique** (values 1–112, 72 repeated values, up to 5× each); `id` has 369 unique values `ward_369_final.1…369` | (369-cluster GBA extent) | Not compatible |
| `gba-369-wards-december-2025.kml` | Same schema style as above, 29 attributes incl. population, zone, RO/ARO | **369** | **374** | 369 (`ward_name`) | **`ward_id` only 112 unique** (same issue); `id` has 369 unique values | (369-cluster GBA extent) | Not compatible |

### 4.2 198-ward BBMP KML (`806d6b9c…kml`)

- **Ward count:** 198 placemarks, 198 unique `Ward Name` values.
- **Ward number:** encoded only in the Placemark `<name>` as `Ward N` (with a non-breaking space), N = 1…198, contiguous with no gaps. There is no separate numeric ID field in `ExtendedData`.
- **Polygon structure:** 204 Polygon elements for 198 wards. Three wards are multi-polygon:
  - Ward 54 `Hudi` — 4 polygons
  - Ward 197 `Vasanthpura` — 2 polygons
  - Ward 198 `Hemmigepura` — 3 polygons
  - All other 195 wards are single polygons.
- **Attributes (`ExtendedData`):** `Ward Name`, `Zone`, `Division`, `Subdivision`, `Assembly (MLA) Constituency ` (note trailing space in key), `Parliament (MP) Constituency`.
- **Zones reported in file:** East 44, West 44, South 44, Mahadevapura 17, Bommanahalli 16, Rajarajeswari Nagar 12, Yelahanka 11, Dasarahalli 8, Rajarajeshwari Nagar 2 (note the two spellings of Rajarajeshwari Nagar).
- **CRS:** KML default WGS 84 (EPSG:4326), coordinate order lon,lat. Reproject to a metre-based CRS (e.g., UTM zone 43N / EPSG:32643 or a Bengaluru-local projected CRS) before length/area calculations.
- **Example wards:** Ward 1 `Kempegowda Ward`; Ward 4 `Yelahanka Satellite Town`; Ward 24 `HBR Layout`; Ward 45 `Malleswaram`; Ward 65 `Kadu Malleshwar Ward`; Ward 198 `Hemmigepura`.

### 4.3 369-ward GBA KMLs — why they are not usable for historical complaints

1. **Different ward scheme and count:** 369 wards versus 198 historical complaints. Many old wards are split (e.g., `Kormangala East` / `Kormangala West`, `Adugodi` vs `A Adugodi`, `Marenahalli` split into South/West, `Chikpete` vs `Chickpete`), so exact name matching covers only **81/198** (file `1c5bbd4e`) and **79/198** (Dec 2025) of complaint names; normalized matching covers 87 and 86 respectively.
2. **Period mismatch:** complaints run 2020-02-08 → 2025-06-19 and the 2025 file still uses the 198-ward names; `gba-369-wards-december-2025.kml` is explicitly a December 2025 GBA delimitation.
3. **Broken `ward_id`:** in both files only **112 distinct `ward_id` values** exist across 369 rows (72 IDs repeat, up to 5 wards per ID). Joining by `ward_id` would merge distinct wards.
4. **Unstable `id`/geometry alignment across the two files:** both files use `id` values `ward_369_final.1…369`, but the geometry attached to a given `id` differs between the two files (only **1 of 369** has the same bounding box; only **1 of 369** has the same `ward_name` at the same `id`). Attributes and geometries appear to have been exported in different orders in the two files. Use neither for historical joins without an authoritative lookup.
5. **Extra fields in Dec 2025 file:** `TOT_P`, `TOT_M`, `TOT_F`, `SC_P`, `SC_M`, `SC_F`, `ST_P`, `ST_M`, `ST_F`, `low_range`, `high_range`, `RO_Code`, `RO_Division`, `ARO_Code`, `ARO_ Sub Division`, `zone`, `zone_name`. `TOT_P` sums to **8,402,887**, which does not equal the 198-ward population total 8,443,675, and no census year is stated.

### 4.4 Compatibility of the 198-ward KML with complaint wards

Matching complaint `Ward Name` values (198 regular labels) to the 198 KML `Ward Name` values:

| Match type | Count | Notes |
|---|---:|---|
| Exact after case/punctuation/whitespace normalization | 115 | e.g., `Adugodi`, `Koramangala`, `Hemmigepura`; full list in Appendix A. |
| Spelling / transliteration variants (same name, different spelling) | 81 | e.g., `Jakkur` ↔ `Jakkuru`, `Bellandur` ↔ `Bellanduru`, `Ulsoor` ↔ `Halsoor`, `Hoodi` ↔ `Hudi`, `Yelahanka old Satellite Town` ↔ `Yelahanka Satellite Town`. All are recognizably the same place name. |
| Semantic aliases (name differs, evidence from staff/division) | 2 | `Someshwara` ↔ KML ward 3 `Atturu`; `Subedarapalya` ↔ KML ward 65 `Kadu Malleshwar Ward`. **Not name matches — needs confirmation.** |

After applying the crosswalk, the mapping is a **one-to-one bijection** over all 198 wards: every complaint ward maps to exactly one KML ward and every KML ward is used once.

**Evidence for the two aliases (2024 file, staff/division pattern):**

- **Complaint `Someshwara` (11,376 complaints across 2020–2025) → KML Ward 3 `Atturu`**
  - Its staff are the Yelahanka cluster: `SWM AEE Ward 1 to 4/AEE` (1,312), `Yelahanka AEE Electrical/AEE` (832), `BBMP Whatsapp/Customer Support Representative` (347), `Mutturaju KP/DYRFO` (137), `MOH-Yelahanka/MOH` (77).
  - Staff-profile overlap with complaint wards `Yelahanka old Satellite Town` = 0.71, `Kempegowda Ward` = 0.70, `Chowdeshwari Ward` = 0.57.
  - The complaint data contains wards 1 (`Kempegowda Ward`), 2 (`Chowdeshwari Ward`) and 4 (`Yelahanka old Satellite Town`), but has **no** complaint label `Atturu`; `Someshwara` is the only remaining Yelahanka-cluster ward.
- **Complaint `Subedarapalya` (2,038 complaints) → KML Ward 65 `Kadu Malleshwar Ward`**
  - Its staff are the West/Malleshwaram cluster: `Suresh/AEE` (240), `Rekka/AEE` (75), `Dr.Suchetha/MOH` (42), `sudarshan/DYRFO` (34), `Naveen/AE` (23).
  - Staff-profile overlap with `Mathikere` = 0.84, `Malleshwaram` = 0.84, `Rajamahal` = 0.81, `Gayathri Nagar` = 0.79, `Aramane Nagar` = 0.79, `Subramanya Nagar` = 0.74.
  - The only KML ward in that cluster not otherwise claimed by a complaint name is Ward 65 `Kadu Malleshwar Ward`; complaint data has no `Kadu Malleshwar` label. (`Subedarpalya` is also a locality in the Malleshwaram area.)

These two mappings are **strongly supported by the data**, but they are still inferred aliases rather than authoritative name matches. They must be confirmed before any spatial join; otherwise 13,414 complaint rows (1.75% of the dataset) would be misassigned or unassigned.

### 4.5 `NON Ward`

Two 2025 rows have `Ward Name = "NON Ward"` (Complaint IDs 20741953 and 20735198, both E-Khata/Kaveri technical issues). They cannot be assigned to any ward polygon and must be excluded from ward-level features or kept in a separate "unassigned" bucket.

---

## 5. Census / population data audit

All three population CSVs are at **ward level** (no village/sub-ward rows, no coordinates). None contains an explicit "Census 2011" label, year column, or source note; the year attribution below is an inference from the project brief and from the aggregate totals, and should be confirmed.

| File | Rows | Geography (ward layout) | Columns | Key totals / notes | Alignment with 198-ward KML |
|---|---:|---|---|---|---|
| `83390055-d933-420f-82b7-608e139336c2.csv` | 198 wards | 198 BBMP wards, ward numbers 1–198 | `Ward Num`, `Ward Name`, `Population`, `Male`, `Female`, `SC Population`, `SC male`, `SC Female`, `ST Population`, `ST Male`, `ST Female`, `Assembly constituency` | Population **8,443,675**; Male 4,391,723; Female 4,051,952; SC 960,327; ST 154,938. Complete, no blanks. | **Aligned:** 196/198 names exactly equal at same ward number (2 differ only by extra space / truncated suffix: ward 46 `Jayachamarajendra  Nagar`, ward 119 `Dharmaraya Swamy Temple wa`); 198/198 similarity ≥ 0.8. **Recommended population table**, pending source confirmation. |
| `3bfa8af5-49dc-479f-8ec2-c7dbde791eef.csv` | 199 rows (198 wards + 1 `Total` row) | 198 BBMP wards, ward numbers 1–198 | `Ward_No`, `Ward Name`, `Area (sq km)`, `Road length (kms)` | Sum of wards: area 709.1 sq km, road length 13,478 km. `Total` row says 709.49 sq km and 13,483 km. **No population column.** | **Aligned by ward number:** 147/198 exact names, 198/198 similarity ≥ 0.8 (minor spelling variants). Unknown year/provenance; not Census data. |
| `92ec504c-877e-44bf-a580-5ef8111d799f.csv` | 198 wards | **Different 198-ward layout** (ward numbers reassigned; names include Kogilu, Amrutahalli, Whitefield, Kudlu, Chunchaghatta, etc.) | `Ward No.`, `Ward Name`, `Ward Area (in sq.km)`, `Total Population`, `Male Population`, `Female Population`, `SC Population`, `ST Population`, `Assembly constituency`, `Parliamentary constituency` | Same aggregate totals as `83390055` (Population 8,443,675; male/female/SC/ST identical), but redistributed across a different set of 198 wards. Sum of ward areas 708.61 sq km. | **Not aligned:** only 9/198 ward names match the 198-ward KML at the same number. **Do not join by ward number** to the historical boundaries. Likely Census totals re-aggregated to a newer ward scheme; year/source unconfirmed. |

**Additional note:** the December 2025 GBA KML also carries `TOT_P` etc., summing to 8,402,887 — not the same as the 8,443,675 Census total. It is neither complete nor documented enough to use as the Census source.

**Geographic resolution answer:** Yes — ward-level population *is* present, in files `83390055` and `92ec504c` (198 wards each). It is not missing. What is ambiguous is **which ward geometry/layout each file belongs to**: only `83390055` matches the historical 198 BBMP wards. There is no household or sub-ward population, and no population projection beyond the single Census year.

---

## 6. Missing / ambiguous information and decisions needed

1. **Boundary selection (blocking).** Confirm the selected study boundary is **`data/raw/boundaries/806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml`** (198 BBMP wards, `Ward 1`…`Ward 198`). The 369-ward GBA files are rejected for historical complaint linkage. (Section 4.)
2. **Two ward-name aliases (blocking).** Confirm or correct:
   - complaint **`Someshwara`** → KML ward **3 `Atturu`**
   - complaint **`Subedarapalya`** → KML ward **65 `Kadu Malleshwar Ward`**
   If you have an official BBMP ward-name/number lookup or the original complaint-portal ward master, please share it; that would replace the staff-cluster inference with an authoritative match.
3. **`NON Ward` rows.** Confirm the 2 rows in 2025 should be excluded from ward-level aggregations (they have no assignable ward).
4. **Census/population choice.** Confirm that `83390055-…csv` is the Census 2011 ward population aligned to the 198 BBMP wards and may be used for ward-level population features; confirm whether `92ec504c-…csv` should be ignored for ward joins; clarify what `3bfa8af5-…csv` (area and road length, unknown year) is and whether it is used at all. Since the Census year and source are not embedded in the files, please confirm both.
5. **Original source URLs / retrieval dates.** The raw files contain no URLs or download metadata. Please provide the original OpenCity/BBMP URLs (and original download dates) if available; otherwise the report and later manifest will record "source: user-provided raw files; retrieval/workspace date: 2026-12-31 (file mtime)".
6. **`README.md` is a directory.** The project root has an empty directory named `README.md`, so a `README.md` file cannot be written there unless that empty directory is removed. Do you approve removing the empty directory and creating `README.md` as a file in Phase E?
7. **Planned Phase B/C parameters (for confirmation; not yet executed):**
   - OSM extent = union of the 198 selected ward polygons (single Overpass query for the overall extent, local spatial joins to wards).
   - Weather period = **2020-02-08 to 2025-06-19** inclusive (full span of the complaint data), model **ERA5-Land**, timezone Asia/Kolkata, representative point derived from the selected study-area boundary (geographic centroid / representative point).
   - Dependencies (`pandas`, `geopandas`, `shapely`, `osmnx`, `pyproj`, `requests`, `pytest`, …) will need to be installed (only `numpy` is currently installed).

---

## 7. Reproducibility / provenance notes

- **Do not edit raw files:** all 12 raw files were read-only during this audit; their SHA-256 checksums are recorded in Appendix B so future changes can be detected.
- **Filename → meaning mapping** used in this report:
  - Complaints: `413fa9ec` = 2020, `9e7e6892` = 2021, `b4dd8dd1` = 2022, `d4419a76` = 2023, `82f88d50` = 2024, `b0d6e9ff` = 2025.
  - Boundaries: `806d6b9c…kml` = 198-ward BBMP (recommended); `1c5bbd4e…kml` = 369-ward GBA (attributes only 12 fields, no explicit date); `gba-369-wards-december-2025.kml` = 369-ward GBA December 2025 with population/zone attributes.
  - Population: `83390055…csv` = 198-ward population with sex/SC/ST breakdown (aligned to 198 BBMP wards); `3bfa8af5…csv` = 198-ward area/road length + Total row; `92ec504c…csv` = population/area on a different 198-ward layout.
- **Retrieval date:** 2026-12-31 (filesystem mtime; all files fall on this date). Original download date/URL is unknown.
- **Next phases (not started):** Phase B OSM extraction, Phase C historical weather, Phase D tests, Phase E documentation. None of these should start until questions 1–3 (and ideally 4–6) are answered.

---

## Appendix A — Complete ward crosswalk (198 historical BBMP wards)

Sorted by the 198-ward KML ward number. `Match basis` describes how the complaint `Ward Name` was linked to the KML `Ward Name`; the two alias rows are flagged. The last column shows the aligned `Ward Name` in `83390055-d933-420f-82b7-608e139336c2.csv`.

| KML ward no. | KML Ward Name | Complaint `Ward Name` | Complaint rows | Match basis | Population 83390055 `Ward Name` |
|---:|---|---|---:|---|---|
| 1 | Kempegowda Ward | Kempegowda Ward | 3,860 | exact (normalized) | Kempegowda Ward |
| 2 | Chowdeswari Ward | Chowdeshwari Ward | 1,669 | spelling/transliteration variant | Chowdeswari Ward |
| 3 | Atturu | Someshwara | 11,376 | **alias (staff/division evidence — confirm)** | Atturu |
| 4 | Yelahanka Satellite Town | Yelahanka old Satellite Town | 4,426 | spelling/transliteration variant | Yelahanka Satellite Town |
| 5 | Jakkuru | Jakkur | 12,700 | spelling/transliteration variant | Jakkuru |
| 6 | Thanisandra | Thanisandra | 14,846 | exact (normalized) | Thanisandra |
| 7 | Byatarayanapura | Byatarayanapura | 7,617 | exact (normalized) | Byatarayanapura |
| 8 | Kodigehalli | Kodigehalli | 6,511 | exact (normalized) | Kodigehalli |
| 9 | Vidyaranyapura | Vidyaranyapura | 9,949 | exact (normalized) | Vidyaranyapura |
| 10 | Dodda Bommasandra | Doddabommasandra | 2,054 | spelling/transliteration variant | Dodda Bommasandra |
| 11 | Kuvempu Nagar | Kuvempu Nagar | 5,012 | exact (normalized) | Kuvempu Nagar |
| 12 | Shettihalli | Shettyhalli | 6,848 | spelling/transliteration variant | Shettihalli |
| 13 | Mallasandra | Mallasandra | 1,533 | exact (normalized) | Mallasandra |
| 14 | Bagalakunte | Bagalagunte | 5,603 | spelling/transliteration variant | Bagalakunte |
| 15 | T Dasarahalli | T-Dasarahalli | 1,660 | exact (normalized) | T Dasarahalli |
| 16 | Jalahalli | Jalahalli | 1,758 | exact (normalized) | Jalahalli |
| 17 | J P Park | J.P.Park | 2,119 | exact (normalized) | J P Park |
| 18 | Radhakrishna Temple Ward | Radhakrishna Temple | 3,613 | spelling/transliteration variant | Radhakrishna Temple Ward |
| 19 | Sanjaya Nagar | Sanjay Nagar | 3,988 | spelling/transliteration variant | Sanjaya Nagar |
| 20 | Ganga Nagar | Ganga Nagar | 1,931 | exact (normalized) | Ganga Nagar |
| 21 | Hebbala | Hebbal | 3,263 | spelling/transliteration variant | Hebbala |
| 22 | Vishwanath Nagenahalli | Vishwanathnagenahalli | 5,631 | spelling/transliteration variant | Vishwanath Nagenahalli |
| 23 | Nagavara | Nagavara | 2,844 | exact (normalized) | Nagavara |
| 24 | HBR Layout | HBR Layout | 8,284 | exact (normalized) | HBR Layout |
| 25 | Horamavu | Horamavu | 17,437 | exact (normalized) | Horamavu |
| 26 | Ramamurthy Nagar | Ramamurthy Nagar | 10,929 | exact (normalized) | Ramamurthy Nagar |
| 27 | Banasavadi | Banaswadi | 9,431 | spelling/transliteration variant | Banasavadi |
| 28 | Kammanahalli | Kammanahalli | 2,152 | exact (normalized) | Kammanahalli |
| 29 | Kacharkanahalli | Kacharakanahalli | 2,704 | spelling/transliteration variant | Kacharkanahalli |
| 30 | Kadugondanahalli | Kadugondanahalli | 2,051 | exact (normalized) | Kadugondanahalli |
| 31 | Kushal Nagar | Kushal Nagar | 1,154 | exact (normalized) | Kushal Nagar |
| 32 | Kaval Bairasandra | Kavalbyrasandra | 7,817 | spelling/transliteration variant | Kaval Bairasandra |
| 33 | Manorayanapalya | Manorayanapalya | 3,369 | exact (normalized) | Manorayanapalya |
| 34 | Gangenahalli | Gangenahalli | 1,169 | exact (normalized) | Gangenahalli |
| 35 | Aramane Nagara | Aramane Nagar | 2,468 | spelling/transliteration variant | Aramane Nagara |
| 36 | Mattikere | Mathikere | 1,844 | spelling/transliteration variant | Mattikere |
| 37 | Yeshwanthpura | Yeshwanthpur | 1,339 | spelling/transliteration variant | Yeshwanthpura |
| 38 | HMT Ward | H.M.T | 2,019 | spelling/transliteration variant | HMT Ward |
| 39 | Chokkasandra | Chokkasandra | 3,114 | exact (normalized) | Chokkasandra |
| 40 | Dodda Bidarakallu | Dodda Bidarkallu | 9,760 | spelling/transliteration variant | Dodda Bidarakallu |
| 41 | Peenya Industrial Area | Peenya Industrial Area | 2,501 | exact (normalized) | Peenya Industrial Area |
| 42 | Lakshmi Devi Nagar | Lakshmidevi Nagar | 661 | spelling/transliteration variant | Lakshmi Devi Nagar |
| 43 | Nandini Layout | Nandini Layout | 2,438 | exact (normalized) | Nandini Layout |
| 44 | Marappana Palya | Marappana Palya | 1,429 | exact (normalized) | Marappana Palya |
| 45 | Malleswaram | Malleshwaram | 2,869 | spelling/transliteration variant | Malleswaram |
| 46 | Jayachamarajendra Nagar | Jayachamarajendra Nagar | 2,121 | exact (normalized) | Jayachamarajendra  Nagar |
| 47 | Devara Jeevanahalli | Devarajeevanahalli | 762 | spelling/transliteration variant | Devara Jeevanahalli |
| 48 | Muneshwara Nagar | Muneshwara Nagar | 760 | exact (normalized) | Muneshwara Nagar |
| 49 | Lingarajapura | Lingarajapuram | 1,811 | spelling/transliteration variant | Lingarajapura |
| 50 | Benniganahalli | Benniganahalli | 4,898 | exact (normalized) | Benniganahalli |
| 51 | Vijnanapura | Vijanapura | 2,750 | spelling/transliteration variant | Vijnanapura |
| 52 | K R Puram | K.R.Puram | 5,451 | exact (normalized) | K R Puram |
| 53 | Basavanapura | Basavanapura | 6,686 | exact (normalized) | Basavanapura |
| 54 | Hudi | Hoodi | 10,628 | spelling/transliteration variant | Hudi |
| 55 | Devasandra | Devasandra | 1,464 | exact (normalized) | Devasandra |
| 56 | A Narayanapura | A.Narayanapura | 2,541 | exact (normalized) | A Narayanapura |
| 57 | C V Raman Nagar | C.V.Raman Nagar | 3,129 | exact (normalized) | C V Raman Nagar |
| 58 | New Tippasandara | Newthippasandra | 4,586 | spelling/transliteration variant | New Tippasandara |
| 59 | Maruthi Seva Nagar | Maruthi Seva Nagar | 3,857 | exact (normalized) | Maruthi Seva Nagar |
| 60 | Sagayarapuram | Sagayapuram | 1,838 | spelling/transliteration variant | Sagayarapuram |
| 61 | S K Garden | S.K.Garden | 928 | exact (normalized) | S K Garden |
| 62 | Ramaswamy Palya | Ramaswamy Palya | 1,252 | exact (normalized) | Ramaswamy Palya |
| 63 | Jayamahal | Jayamahal | 1,299 | exact (normalized) | Jayamahal |
| 64 | Rajamahal Guttahalli | Rajamahal | 1,619 | spelling/transliteration variant | Rajamahal Guttahalli |
| 65 | Kadu Malleshwar Ward | Subedarapalya | 2,038 | **alias (staff/division evidence — confirm)** | Kadu Malleshwar Ward |
| 66 | Subramanya Nagar | Subramanya Nagar | 1,664 | exact (normalized) | Subramanya Nagar |
| 67 | Nagapura | Nagapura | 3,179 | exact (normalized) | Nagapura |
| 68 | Mahalakshimpuram | Mahalakshmipuram | 2,141 | spelling/transliteration variant | Mahalakshimpuram |
| 69 | Laggere | Laggere | 3,002 | exact (normalized) | Laggere |
| 70 | Rajagopal Nagar | Rajagopala Nagar | 2,190 | spelling/transliteration variant | Rajagopal Nagar |
| 71 | Hegganahalli | Hegganahalli | 2,286 | exact (normalized) | Hegganahalli |
| 72 | Herohalli | Herohalli | 7,943 | exact (normalized) | Herohalli |
| 73 | Kottegepalya | Kottigepalya | 8,445 | spelling/transliteration variant | Kottegepalya |
| 74 | Shakthi Ganapathi Nagar | Shakthiganapathi Nagar | 1,710 | spelling/transliteration variant | Shakthi Ganapathi Nagar |
| 75 | Shankar Matt | Shankaramata | 2,016 | spelling/transliteration variant | Shankar Matt |
| 76 | Gayithri Nagar | Gayathri Nagar | 1,543 | spelling/transliteration variant | Gayithri Nagar |
| 77 | Dattatreya Temple | Dattathreya Temple | 1,924 | spelling/transliteration variant | Dattatreya Temple |
| 78 | Pulikeshinagar | Pulikeshi Nagar | 2,641 | spelling/transliteration variant | Pulikeshinagar |
| 79 | Sarvagna Nagar | Sarvagna Nagar | 1,842 | exact (normalized) | Sarvagna Nagar |
| 80 | Hoysala Nagar | Hoysala Nagar | 5,184 | exact (normalized) | Hoysala Nagar |
| 81 | Vijnana Nagar | Vignana Nagar | 5,699 | spelling/transliteration variant | Vijnana Nagar |
| 82 | Garudachar Playa | Garudacharpalya | 2,793 | spelling/transliteration variant | Garudachar Playa |
| 83 | Kadugodi | Kadugodi | 4,484 | exact (normalized) | Kadugodi |
| 84 | Hagadur | Hagadooru | 6,083 | spelling/transliteration variant | Hagadur |
| 85 | Dodda Nekkundi | Doddanekkundi | 8,967 | spelling/transliteration variant | Dodda Nekkundi |
| 86 | Marathahalli | Marathalli | 2,392 | spelling/transliteration variant | Marathahalli |
| 87 | HAL Airport | HAL Airport | 1,512 | exact (normalized) | HAL Airport |
| 88 | Jeevanbhima Nagar | Jeevanbhima Nagar | 4,061 | exact (normalized) | Jeevanbhima Nagar |
| 89 | Jogupalya | Jogupalya | 2,363 | exact (normalized) | Jogupalya |
| 90 | Halsoor | Ulsoor | 1,944 | spelling/transliteration variant | Halsoor |
| 91 | Bharathi Nagar | Bharathi Nagar | 1,610 | exact (normalized) | Bharathi Nagar |
| 92 | Shivaji Nagar | Shivaji Nagar | 1,209 | exact (normalized) | Shivaji Nagar |
| 93 | Vasanth Nagar | Vasanth Nagar | 2,120 | exact (normalized) | Vasanth Nagar |
| 94 | Gandhinagar | Gandhi Nagar | 3,182 | spelling/transliteration variant | Gandhinagar |
| 95 | Subhash Nagar | Subhash Nagar | 464 | exact (normalized) | Subhash Nagar |
| 96 | Okalipuram | Okalipuram | 722 | exact (normalized) | Okalipuram |
| 97 | Dayananda Nagar | Dayananda Nagar | 749 | exact (normalized) | Dayananda Nagar |
| 98 | Prakash Nagar | Prakash Nagar | 817 | exact (normalized) | Prakash Nagar |
| 99 | Rajaji Nagar | Rajaji Nagar | 1,910 | exact (normalized) | Rajaji Nagar |
| 100 | Basaveshwara Nagar | Basaveshwara Nagar | 1,688 | exact (normalized) | Basaveshwara Nagar |
| 101 | Kamakshipalya | Kamakshipalya | 1,413 | exact (normalized) | Kamakshipalya |
| 102 | Vrisabhavathi Nagar | Vrushabhavati Nagar | 831 | spelling/transliteration variant | Vrisabhavathi Nagar |
| 103 | Kaveripura | Kaveripura | 1,365 | exact (normalized) | Kaveripura |
| 104 | Govindaraja Nagar | Govindraja Nagara | 1,652 | spelling/transliteration variant | Govindaraja Nagar |
| 105 | Agrahara Dasarahalli | Agrahara Dasarahalli | 1,278 | exact (normalized) | Agrahara Dasarahalli |
| 106 | Dr. Raj Kumar Ward | Dr.Rajkumar Ward | 1,534 | spelling/transliteration variant | Dr. Raj Kumar Ward |
| 107 | Shivanagara | Shiva Nagar | 1,609 | spelling/transliteration variant | Shivanagara |
| 108 | Sriramamandir | Sri Rammandira | 2,547 | spelling/transliteration variant | Sriramamandir |
| 109 | Chickpete | Chikpete | 5,309 | spelling/transliteration variant | Chickpete |
| 110 | Sampangiram Nagar | Sampangiram Nagar | 3,683 | exact (normalized) | Sampangiram Nagar |
| 111 | Shantala Nagar | Shanthala Nagar | 5,379 | spelling/transliteration variant | Shantala Nagar |
| 112 | Domlur | Domlur | 2,317 | exact (normalized) | Domlur |
| 113 | Konena Agrahara | Konena Agrahara | 2,855 | exact (normalized) | Konena Agrahara |
| 114 | Agaram | Agaram | 1,239 | exact (normalized) | Agaram |
| 115 | Vannarpet | Vannarpet | 2,344 | exact (normalized) | Vannarpet |
| 116 | Nilasandra | Neelasandra | 903 | spelling/transliteration variant | Nilasandra |
| 117 | Shanthi Nagar | Shanthi Nagar | 2,660 | exact (normalized) | Shanthi Nagar |
| 118 | Sudham Nagara | Sudam Nagar | 1,836 | spelling/transliteration variant | Sudham Nagara |
| 119 | Dharmaraya Swamy Temple | Dharmarayaswamy Temple Ward | 3,080 | spelling/transliteration variant | Dharmaraya Swamy Temple wa |
| 120 | Cottonpete | Cottonpet | 1,202 | spelling/transliteration variant | Cottonpete |
| 121 | Binnipete | Binnipet | 872 | spelling/transliteration variant | Binnipete |
| 122 | Kempapura Agrahara | Kempapura Agrahara | 903 | exact (normalized) | Kempapura Agrahara |
| 123 | Vijayanagar | Vijay Nagar | 2,429 | spelling/transliteration variant | Vijayanagar |
| 124 | Hosahalli | Hosahalli | 2,199 | exact (normalized) | Hosahalli |
| 125 | Marenahalli | Marenahalli | 1,484 | exact (normalized) | Marenahalli |
| 126 | Maruthi Mandir ward | Maruthi Mandira Ward | 1,520 | spelling/transliteration variant | Maruthi Mandir ward |
| 127 | Mudalapalya | Moodalapalya | 1,381 | spelling/transliteration variant | Mudalapalya |
| 128 | Nagarabhavi | Nagarabhavi | 2,030 | exact (normalized) | Nagarabhavi |
| 129 | Jnana Bharathi ward | Jnanabharathi Ward | 18,323 | spelling/transliteration variant | Jnana Bharathi ward |
| 130 | Ullalu | Ullalu | 10,821 | exact (normalized) | Ullalu |
| 131 | Nayandahalli | Nayandanahalli | 1,162 | spelling/transliteration variant | Nayandahalli |
| 132 | Attiguppe | Attiguppe | 4,239 | exact (normalized) | Attiguppe |
| 133 | Hampi Nagar | Hampi Nagar | 3,184 | exact (normalized) | Hampi Nagar |
| 134 | Bapuji Nagar | Bapuji Nagar | 1,600 | exact (normalized) | Bapuji Nagar |
| 135 | Padarayanapura | Padarayanapura | 465 | exact (normalized) | Padarayanapura |
| 136 | Jagajivanaramnagar | Jagajeevanram Nagar | 993 | spelling/transliteration variant | Jagajivanaramnagar |
| 137 | Rayapuram | Rayapuram | 663 | exact (normalized) | Rayapuram |
| 138 | Chalavadipalya | Chalavadipalya | 839 | exact (normalized) | Chalavadipalya |
| 139 | K R Market | K.R.Market | 1,282 | exact (normalized) | K R Market |
| 140 | Chamrajapet | Chamrajpet | 2,374 | spelling/transliteration variant | Chamrajapet |
| 141 | Azad Nagar | Azad Nagar | 1,153 | exact (normalized) | Azad Nagar |
| 142 | Sunkenahalli | Sunkenahalli | 3,854 | exact (normalized) | Sunkenahalli |
| 143 | Vishveshwara Puram | Visvesvarapuram | 3,800 | spelling/transliteration variant | Vishveshwara Puram |
| 144 | Siddapura | Siddapura | 1,212 | exact (normalized) | Siddapura |
| 145 | Hombegowda Nagara | Hombegowda Nagar | 3,168 | spelling/transliteration variant | Hombegowda Nagara |
| 146 | Lakkasandra | Lakkasandra | 1,150 | exact (normalized) | Lakkasandra |
| 147 | Adugodi | Adugodi | 1,290 | exact (normalized) | Adugodi |
| 148 | Ejipura | Ejipura | 2,853 | exact (normalized) | Ejipura |
| 149 | Varthuru | Varthur | 7,848 | spelling/transliteration variant | Varthuru |
| 150 | Bellanduru | Bellandur | 13,255 | spelling/transliteration variant | Bellanduru |
| 151 | Koramangala | Koramangala | 4,659 | exact (normalized) | Koramangala |
| 152 | Suddagunte Palya | Sudduguntepalya | 2,066 | spelling/transliteration variant | Suddagunte Palya |
| 153 | Jayanagar | Jayangar | 4,686 | spelling/transliteration variant | Jayanagar |
| 154 | Basavanagudi | Basavanagudi | 3,738 | exact (normalized) | Basavanagudi |
| 155 | Hanumanth Nagar | Hanumantha Nagar | 2,119 | spelling/transliteration variant | Hanumanth Nagar |
| 156 | Srinagar | Sri Nagar | 2,662 | spelling/transliteration variant | Srinagar |
| 157 | Gali Anjenaya Temple ward | Gali Anjaneya Swamy Temple Ward | 1,519 | spelling/transliteration variant | Gali Anjenaya Temple ward |
| 158 | Deepanjali Nagar | Deepanjali Nagar | 1,855 | exact (normalized) | Deepanjali Nagar |
| 159 | Kengeri | Kengeri | 5,453 | exact (normalized) | Kengeri |
| 160 | Rajarajeshwari Nagar | Rajarajeshwari Nagar | 17,047 | exact (normalized) | Rajarajeshwari Nagar |
| 161 | Hosakerehalli | Hosakerehalli | 2,766 | exact (normalized) | Hosakerehalli |
| 162 | Girinagar | Giri Nagar | 5,802 | spelling/transliteration variant | Girinagar |
| 163 | Katriguppe | Katriguppe | 3,203 | exact (normalized) | Katriguppe |
| 164 | Vidyapeeta ward | Vidyapeetha | 3,279 | spelling/transliteration variant | Vidyapeeta ward |
| 165 | Ganesh Mandir ward | Ganeshmandira Ward | 3,075 | spelling/transliteration variant | Ganesh Mandir ward |
| 166 | Karisandra | Karisandra | 1,322 | exact (normalized) | Karisandra |
| 167 | Yediyur | Yadiyuru | 1,646 | spelling/transliteration variant | Yediyur |
| 168 | Pattabhiram Nagar | Pattabhiram Nagar | 4,359 | exact (normalized) | Pattabhiram Nagar |
| 169 | Byrasandra | Byrasandra | 2,880 | exact (normalized) | Byrasandra |
| 170 | Jayanagar East | Jayanagar East | 2,517 | exact (normalized) | Jayanagar East |
| 171 | Gurappanapalya | Gurappanapalya | 1,642 | exact (normalized) | Gurappanapalya |
| 172 | Madivala | Madiwala | 2,815 | spelling/transliteration variant | Madivala |
| 173 | Jakkasandra | Jakkasandra | 1,544 | exact (normalized) | Jakkasandra |
| 174 | HSR Layout | HSR Layout | 10,050 | exact (normalized) | HSR Layout |
| 175 | Bommanahalli | Bommanahalli | 3,443 | exact (normalized) | Bommanahalli |
| 176 | BTM Layout | BTM Layout | 6,588 | exact (normalized) | BTM Layout |
| 177 | J P Nagar | J.P.Nagar | 5,626 | exact (normalized) | J P Nagar |
| 178 | Sarakki | Sarakki | 4,110 | exact (normalized) | Sarakki |
| 179 | Shakambari Nagar | Shakambari Nagar | 3,611 | exact (normalized) | Shakambari Nagar |
| 180 | Banashankari Temple ward | Banashankari Temple Ward | 1,656 | exact (normalized) | Banashankari Temple ward |
| 181 | Kumaraswamy Layout | Kumaraswamy Layout | 5,568 | exact (normalized) | Kumaraswamy Layout |
| 182 | Padmanabha Nagar | Padmanabha Nagar | 4,581 | exact (normalized) | Padmanabha Nagar |
| 183 | Chikkalsandra | Chikkalasandra | 2,656 | spelling/transliteration variant | Chikkalsandra |
| 184 | Uttarahalli | Uttarahalli | 12,114 | exact (normalized) | Uttarahalli |
| 185 | Yelchenahalli | Yelachenahalli | 4,837 | spelling/transliteration variant | Yelchenahalli |
| 186 | Jaraganahalli | Jaraganahalli | 1,545 | exact (normalized) | Jaraganahalli |
| 187 | Puttenahalli | Puttenahalli | 3,524 | exact (normalized) | Puttenahalli |
| 188 | Bilekhalli | Bilekahalli | 5,511 | spelling/transliteration variant | Bilekhalli |
| 189 | Hongasandra | Hongasandra | 2,941 | exact (normalized) | Hongasandra |
| 190 | Mangammanapalya | Mangammanapalya | 4,077 | exact (normalized) | Mangammanapalya |
| 191 | Singasandra | Singasandra | 9,194 | exact (normalized) | Singasandra |
| 192 | Begur | Begur | 16,353 | exact (normalized) | Begur |
| 193 | Arakere | Arakere | 7,139 | exact (normalized) | Arakere |
| 194 | Gottigere | Gottigere | 9,472 | exact (normalized) | Gottigere |
| 195 | Konankunte | Konanakunte | 6,409 | spelling/transliteration variant | Konankunte |
| 196 | Anjanapura | Anjanapur | 4,978 | spelling/transliteration variant | Anjanapura |
| 197 | Vasanthpura | Vasanthapura | 9,584 | spelling/transliteration variant | Vasanthpura |
| 198 | Hemmigepura | Hemmigepura | 14,396 | exact (normalized) | Hemmigepura |


## Appendix B — SHA-256 checksums of original raw files

Computed on 2026-12-31 before any processing. These checksums should be re-verified at the end of the project to confirm the original files were never modified.

| File | SHA-256 |
|---|---|
| `data/raw/bbmp/413fa9ec-8d06-4ecb-884e-1436c5a0f5dd.csv` | `ddb1cf8081dca5ed02ad0390e0cec4c86f96f73c3919c3d6cfed0e0eab49bcd2` |
| `data/raw/bbmp/82f88d50-71c5-4203-92ac-5ccb5cabc7a2.csv` | `a627f7d8fc806f3cb8e84723040ea7e3ac10f5c9836c8c9fa3db44001c5bde33` |
| `data/raw/bbmp/9e7e6892-06b6-4fdc-967a-e4787562f155.csv` | `35406ac3fe5d222565dbcb2cbd234db14a227f47e2904ac737bd0cdf60f3700b` |
| `data/raw/bbmp/b0d6e9ff-5eef-48bf-ba86-985dbe8112d1.csv` | `56793f672e0bef58bd0dd256245c6fae7047bb3bb1d59426ffed052385121db8` |
| `data/raw/bbmp/b4dd8dd1-1628-4f35-9247-ef5afaad214d.csv` | `cdba2ced038cebc3df2a65406f3c1b007d9be3ecbb95e07ba736a3c6a5d65448` |
| `data/raw/bbmp/d4419a76-e2af-44b3-aa25-369c85126f0f.csv` | `c942902b429cacc49371695c25c8ce89ca5092868243d0bbb3ef498e6c0120e2` |
| `data/raw/boundaries/1c5bbd4e-006c-4130-b278-fd6680fef91b.kml` | `83ef157474a60708df41a3b97e3a2b06d8356313485b90a8c7f6bf107833474f` |
| `data/raw/boundaries/806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml` | `44c721814b0bcf9faab48a09f621cb1a27cf5fc081c49d5dc1ecba0c85bee4cc` |
| `data/raw/boundaries/gba-369-wards-december-2025.kml` | `b61575248b0492a65d7fb06773c11a21b0e46539f4dff46f1b3021894c146c28` |
| `data/raw/population/3bfa8af5-49dc-479f-8ec2-c7dbde791eef.csv` | `92fd5bbc15de3c2ddc3861e19d0be59295fad2fcf111d5e35b29a84853ac2b1f` |
| `data/raw/population/83390055-d933-420f-82b7-608e139336c2.csv` | `06a1b1d6c4641c79373fa29c812f7e0746e626bd8b7c0249c97dc7ac7b1e0116` |
| `data/raw/population/92ec504c-877e-44bf-a580-5ef8111d799f.csv` | `742cb96cfb96c0f011775e2bacab0a730a6fb07a6e5c07b4cb64964a6a286c0d` |

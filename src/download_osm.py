"""Download OSM features once for the whole study area from Overpass API.

Design choices
--------------
* The study area is the union of the 198 selected ward polygons. We send one
  query *per feature group* for the overall bounding box (not one query per
  ward), then clip/join locally in ``process_osm.py``. This avoids duplicate
  downloads at shared ward boundaries and keeps attribution simple.
* Raw Overpass JSON is cached gzip-compressed under ``data/raw/osm/``. Existing
  valid cache files are reused unless ``--force`` is passed.
* Requests include a descriptive User-Agent, generous timeout, polite pauses
  between queries, and exponential-backoff retries.

Data (c) OpenStreetMap contributors, available under the Open Database License
(ODbL): https://www.openstreetmap.org/copyright

Run:
  .venv/bin/python src/download_osm.py
  .venv/bin/python src/download_osm.py --groups roads,landuse   # subset
  .venv/bin/python src/download_osm.py --force                  # re-download
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from common import OSM_RAW_DIR, PROCESSED_DIR, ensure_directories, write_json

OVERPASS_ENDPOINT = "https://overpass-api.de/api/interpreter"
USER_AGENT = "CivicIntelligenceCapstone/1.0 (academic project; OSM data extraction)"
QUERY_TIMEOUT_SECONDS = 600       # Overpass server-side query timeout
HTTP_TIMEOUT_SECONDS = 700        # client-side wait for the response
MAX_RETRIES = 3
PAUSE_BETWEEN_GROUPS_SECONDS = 5
HTTP_HEADERS = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}

# Each entry is (group name, Overpass QL body selecting elements in the bbox).
# Only the selected feature families are downloaded; building footprints are
# intentionally excluded because the bbox contains >811,000 building ways,
# which is too large for a single Overpass geometry response.
GROUP_DEFINITIONS: dict[str, str] = {
    "roads": 'way["highway"]({bbox});',
    "landuse": '(way["landuse"]({bbox});relation["landuse"]({bbox}););',
    "amenity": '(node["amenity"]({bbox});way["amenity"]({bbox});relation["amenity"]({bbox}););',
    "shop": '(node["shop"]({bbox});way["shop"]({bbox});relation["shop"]({bbox}););',
    "leisure": '(node["leisure"]({bbox});way["leisure"]({bbox});relation["leisure"]({bbox}););',
    "natural_water": (
        '(node["natural"]({bbox});way["natural"]({bbox});relation["natural"]({bbox});'
        'way["waterway"]({bbox});relation["waterway"]({bbox});'
        'way["water"]({bbox});relation["water"]({bbox}););'
    ),
    "transport": (
        '(node["public_transport"]({bbox});way["public_transport"]({bbox});'
        'relation["public_transport"]({bbox});node["railway"]({bbox});'
        'way["railway"]({bbox});relation["railway"]({bbox});'
        'node["highway"="bus_stop"]({bbox}););'
    ),
}


def build_query(group: str, bbox: tuple[float, float, float, float]) -> str:
    """Build the Overpass QL query for one group.

    ``bbox`` is (south, west, north, east) in WGS84 degrees.
    """
    south, west, north, east = bbox
    bbox_text = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
    body = GROUP_DEFINITIONS[group].format(bbox=bbox_text)
    return f"[out:json][timeout:{QUERY_TIMEOUT_SECONDS}];{body}out geom;"


def request_overpass(query: str) -> bytes:
    """POST one query with retries, timeouts, and a descriptive User-Agent."""
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"    HTTP attempt {attempt}/{MAX_RETRIES} ...", flush=True)
            response = requests.post(
                OVERPASS_ENDPOINT,
                data={"data": query},
                headers=HTTP_HEADERS,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            if response.status_code == 200:
                # Validate that the response is JSON and has an elements list.
                payload = response.json()
                if "elements" not in payload:
                    raise ValueError("Overpass response JSON has no 'elements' key.")
                return response.content
            detail = response.text[:300].replace("\n", " ")
            raise RuntimeError(f"HTTP {response.status_code}: {detail}")
        except Exception as exc:  # noqa: BLE001 - retried below
            last_error = exc
            wait = min(60, 5 * (2 ** (attempt - 1)))
            print(f"    FAILED: {type(exc).__name__}: {str(exc)[:250]}", flush=True)
            if attempt < MAX_RETRIES:
                print(f"    waiting {wait}s before retry ...", flush=True)
                time.sleep(wait)
    raise RuntimeError(f"Overpass request failed after {MAX_RETRIES} attempts: {last_error}")


def load_metadata(path: Path) -> dict:
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    return {"groups": {}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", default=",".join(GROUP_DEFINITIONS),
                        help="Comma-separated subset of groups to download.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cache exists.")
    args = parser.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = [g for g in groups if g not in GROUP_DEFINITIONS]
    if unknown:
        raise SystemExit(f"Unknown group(s): {unknown}. Valid: {list(GROUP_DEFINITIONS)}")

    ensure_directories()
    summary_path = PROCESSED_DIR / "boundary_preparation_summary.json"
    if not summary_path.exists():
        raise SystemExit("Run src/prepare_boundaries.py first (need study-area bbox).")
    with summary_path.open(encoding="utf-8") as handle:
        boundary_summary = json.load(handle)
    minx, miny, maxx, maxy = boundary_summary["bbox_lonlat_minx_miny_maxx_maxy"]
    bbox = (miny, minx, maxy, maxx)  # Overpass order: south, west, north, east

    metadata_path = OSM_RAW_DIR / "retrieval_metadata.json"
    metadata = load_metadata(metadata_path)
    metadata.update(
        {
            "source": "OpenStreetMap via Overpass API",
            "endpoint": OVERPASS_ENDPOINT,
            "attribution": "© OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright)",
            "license": "Open Database License (ODbL) 1.0",
            "user_agent": USER_AGENT,
            "query_bbox_south_west_north_east": list(bbox),
            "query_timeout_seconds": QUERY_TIMEOUT_SECONDS,
            "note": "One extraction per feature family for the overall study-area bbox; local clipping and ward joins are performed by process_osm.py.",
            "building_footprints_excluded_reason": "Overpass count returned 811,072 building ways in the bbox; a full geometry download was judged infeasible for this capstone pipeline.",
            "groups": metadata.get("groups", {}),
        }
    )
    metadata["endpoint"] = OVERPASS_ENDPOINT
    metadata["attribution"] = "© OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright)"
    metadata["license"] = "Open Database License (ODbL) 1.0"

    for group_index, group in enumerate(groups):
        query = build_query(group, bbox)
        raw_path = OSM_RAW_DIR / f"osm_{group}.json.gz"
        raw_json_path = OSM_RAW_DIR / f"osm_{group}.json"
        # We cache the exact response bytes gzip-compressed. If an older
        # uncompressed test file exists, it is not used as a cache hit.
        if raw_path.exists() and not args.force and group in metadata.get("groups", {}):
            entry = metadata["groups"][group]
            if entry.get("sha256_raw_json") == hashlib.sha256(gzip.decompress(raw_path.read_bytes())).hexdigest():
                print(f"[{group}] cache hit: {raw_path.relative_to(OSM_RAW_DIR.parents[2])}", flush=True)
                continue

        if raw_json_path.exists():
            continue  # never consume un-logged temporary test files

        print(f"[{group}] querying Overpass for bbox {bbox} ...", flush=True)
        started = time.time()
        content = request_overpass(query)
        elapsed = time.time() - started
        retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        payload = json.loads(content)
        elements = payload.get("elements", [])
        # Save exact raw bytes, gzip-compressed with a deterministic header.
        raw_path.write_bytes(gzip.compress(content, compresslevel=6, mtime=0))
        raw_sha = hashlib.sha256(content).hexdigest()
        osm3s = payload.get("osm3s", {})
        entry = {
            "group": group,
            "raw_cache_file": str(raw_path.relative_to(OSM_RAW_DIR.parents[2])),
            "query": query,
            "retrieved_at_utc": retrieved_at,
            "elapsed_seconds": round(elapsed, 2),
            "http_status": 200,
            "raw_json_bytes": len(content),
            "raw_gzip_bytes": raw_path.stat().st_size,
            "sha256_raw_json": raw_sha,
            "overpass_timestamp_osm_base": osm3s.get("timestamp_osm_base"),
            "overpass_copyright": osm3s.get("copyright"),
            "element_count": len(elements),
        }
        metadata["groups"][group] = entry
        metadata["retrieved_at_utc_latest"] = retrieved_at
        write_json(metadata_path, metadata)
        print(f"[{group}] saved {raw_path.name}: {len(elements):,} elements, "
              f"{len(content)/1e6:.1f} MB JSON in {elapsed:.1f}s; "
              f"osm_base={entry['overpass_timestamp_osm_base']}", flush=True)
        if group_index < len(groups) - 1:
            time.sleep(PAUSE_BETWEEN_GROUPS_SECONDS)

    print("OSM download phase complete.", flush=True)


if __name__ == "__main__":
    main()

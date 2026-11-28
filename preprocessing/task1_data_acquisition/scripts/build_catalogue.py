"""Query the Copernicus Data Space catalogue and score every Sentinel-1 acquisition.

Reproduces, from scratch and without credentials, the acquisition calendar that the
Before/After selection in metadata/selection.json is based on.

Writes:
  data/catalogue/<District>_products.json    raw OData records (full provenance)
  metadata/acquisition_calendar.csv          one row per acquisition, with AOI coverage

Usage:  python scripts/build_catalogue.py [--start 2026-05-01] [--end 2026-09-15]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    AOI_DIR, CATALOGUE_DIR, DISTRICTS, METADATA, ODATA, POLARISATION,
    PRODUCT_TYPE, bbox_wkt, coverage_fraction, extract_aoi_zips, load_aoi,
)


def query_products(aoi_wkt: str, start: str, end: str) -> list[dict]:
    """All Sentinel-1 Level-1 GRD COG products intersecting the AOI bbox in the window."""
    flt = (
        "Collection/Name eq 'SENTINEL-1' and "
        "Attributes/OData.CSC.StringAttribute/any(a:a/Name eq 'productType' and "
        f"a/OData.CSC.StringAttribute/Value eq '{PRODUCT_TYPE}') and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;{aoi_wkt}') and "
        f"ContentDate/Start gt {start}T00:00:00.000Z and "
        f"ContentDate/Start lt {end}T00:00:00.000Z"
    )
    params = {
        "$filter": flt,
        "$top": "1000",
        "$expand": "Attributes",
        "$orderby": "ContentDate/Start asc",
    }
    url, out = ODATA, []
    while url:
        r = requests.get(url, params=params if out == [] else None, timeout=120)
        r.raise_for_status()
        js = r.json()
        out.extend(js.get("value", []))
        url = js.get("@odata.nextLink")
    return out


def flatten(p: dict) -> dict:
    attrs = {a["Name"]: a.get("Value") for a in p.get("Attributes", [])}
    checks = {c["Algorithm"]: c["Value"] for c in p.get("Checksum", [])}
    return {
        "name": p["Name"],
        "id": p["Id"],
        "bytes": p["ContentLength"],
        "start_utc": p["ContentDate"]["Start"],
        "date": p["ContentDate"]["Start"][:10],
        "online": p.get("Online"),
        "s3path": p.get("S3Path"),
        "md5": checks.get("MD5"),
        "product_type": attrs.get("productType"),
        "polarisation": attrs.get("polarisationChannels"),
        "orbit_direction": attrs.get("orbitDirection"),
        "relative_orbit": attrs.get("relativeOrbitNumber"),
        "absolute_orbit": attrs.get("orbitNumber"),
        "platform": attrs.get("platformSerialIdentifier"),
        "geofootprint": p.get("GeoFootprint"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-05-01")
    ap.add_argument("--end", default="2026-09-15")
    args = ap.parse_args()

    CATALOGUE_DIR.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    if not any(AOI_DIR.glob("*/*.shp")):
        extract_aoi_zips()

    rows = []
    for district in DISTRICTS:
        aoi = load_aoi(district)
        raw = query_products(bbox_wkt(aoi), args.start, args.end)
        recs = [flatten(p) for p in raw]
        # Keep only VV+VH, as the handout requires.
        recs = [r for r in recs if r["polarisation"] == POLARISATION]
        (CATALOGUE_DIR / f"{district}_products.json").write_text(
            json.dumps(recs, indent=1), encoding="utf-8"
        )

        # Group the slices belonging to one acquisition (same date + relative orbit).
        groups: dict[tuple, list[dict]] = {}
        for r in recs:
            groups.setdefault((r["date"], r["relative_orbit"], r["orbit_direction"]), []).append(r)

        for (date, relorb, orbdir), members in sorted(groups.items()):
            per_slice = [(m, coverage_fraction(aoi, [m["geofootprint"]])) for m in members]
            union_cov = coverage_fraction(aoi, [m["geofootprint"] for m in members])
            per_slice.sort(key=lambda t: -t[1])
            needed = [m for m, c in per_slice if c > 0.001]
            rows.append({
                "district": district,
                "date": date,
                "platform": members[0]["platform"],
                "orbit_direction": orbdir,
                "relative_orbit": relorb,
                "aoi_coverage_union": round(union_cov, 4),
                "best_single_product_coverage": round(per_slice[0][1], 4),
                "n_products_needed": len(needed),
                "total_bytes": sum(m["bytes"] for m in needed),
                "all_online": all(m["online"] for m in needed) if needed else False,
                "product_names": " | ".join(m["name"] for m in needed),
                "product_ids": " | ".join(m["id"] for m in needed),
            })
        print(f"{district}: {len(recs)} GRD-COG VV+VH products, "
              f"{len(groups)} acquisitions")

    out = METADATA / "acquisition_calendar.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out} ({len(rows)} acquisitions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

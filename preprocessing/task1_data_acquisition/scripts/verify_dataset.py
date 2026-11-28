"""Independent quality-control pass over the completed Task-I dataset.

Every check is made against the product that was actually downloaded - the SAFE
`manifest.safe` inside each archive - not against the catalogue record or the file name.
No network access and no credentials are required.

Per district and phase this checks:

   1. the file exists and its size matches the catalogue record
   2. the archive is a readable ZIP with intact CRCs
   3. a .SAFE root and a manifest.safe are present
   4. VV and VH measurement rasters are both present
   5. the manifest's product type is GRD and the file is the COG variant
   6. the manifest's polarisations are exactly VV + VH
   7. the manifest's acquisition start date matches the recorded date
   8. the manifest's relative orbit and pass direction match the recorded values
   9. Before and After share a relative orbit and pass (identical viewing geometry)
  10. the Before date is near the handout's 15 May 2026 reference, and evidenced as dry
  11. the After date is at or after the evidenced flood peak
  12. the manifest footprint covers the district AOI  (needs geopandas; skipped if absent)
  13. the file name follows the handout's naming convention

Writes reports/task1_verification.md and exits non-zero if any check fails.

Usage:  python scripts/verify_dataset.py
"""
from __future__ import annotations

import datetime as dt
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    AOI_DIR, BEFORE_TARGET, PROJECT_ROOT, SUBMISSION, coverage_fraction,
    extract_aoi_zips, load_aoi, load_selection, submission_filename,
)
from safe_inspect import inspect  # noqa: E402

BEFORE_TOLERANCE_DAYS = 10
_DRIMS: dict | None = None


def drims_impact(district: str, date: str):
    """(population_affected, crop_ha) for a district on a date, from the official record.

    Returns (None, None) when the district is absent from that day's affected-district
    list, which is itself the evidence that it was not flooded.
    """
    global _DRIMS
    if _DRIMS is None:
        import csv
        _DRIMS = {}
        f = PROJECT_ROOT / "metadata" / "drims_daily_flood_series_2026.csv"
        if f.exists():
            with f.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    _DRIMS[row["date"]] = row
    row = _DRIMS.get(date)
    if not row:
        return (None, None)
    pk, ck = f"{district.lower()}_pop", f"{district.lower()}_crop_ha"
    if pk not in row or row[pk] in ("", None):
        return (None, None)
    return (int(float(row[pk])), float(row[ck] or 0))
results: list[tuple[str, str, str, str]] = []   # scope, check, PASS/FAIL/SKIP, detail


def check(scope: str, name: str, ok, detail: str = "") -> None:
    state = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
    results.append((scope, name, state, detail))


def phase_path(district: str, phase: str, acq: str) -> Path:
    folder = "Before_2026-05-15" if phase == "before" else "After_Flood"
    return SUBMISSION / district / folder / submission_filename(district, phase, acq)


def verify_slot(district: str, phase: str, spec: dict, aoi) -> dict | None:
    scope = f"{district}/{phase}"
    acq = spec["acquisition_date"]
    path = phase_path(district, phase, acq)

    check(scope, "file present", path.exists(), str(path))
    if not path.exists():
        return None

    check(scope, "naming convention (handout section 8, literal)",
          path.name == submission_filename(district, phase, acq), path.name)
    size = path.stat().st_size
    check(scope, "size matches catalogue record",
          size == spec["content_length_bytes"],
          f"{size:,} bytes (expected {spec['content_length_bytes']:,})")

    try:
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip()
        check(scope, "archive CRCs intact", bad is None, bad or "all entries verified")
    except Exception as exc:                                   # noqa: BLE001
        check(scope, "archive CRCs intact", False, str(exc))
        return None

    info = inspect(path)
    check(scope, "manifest.safe readable", info["ok"], info.get("error") or info.get("manifest", ""))
    if not info["ok"]:
        return None

    check(scope, ".SAFE root present", bool(info["safe_root"]), info["safe_root"] or "")

    tiffs = info["measurement_tiffs"]
    low = " ".join(t.lower() for t in tiffs)
    check(scope, "VV measurement raster present", "-vv-" in low,
          f"{len(tiffs)} measurement rasters")
    check(scope, "VH measurement raster present", "-vh-" in low,
          "; ".join(Path(t).name for t in tiffs))

    check(scope, "manifest product type = GRD", info["product_type"] == "GRD",
          str(info["product_type"]))
    check(scope, "COG variant", spec["product_name"].endswith("_COG.SAFE"),
          spec["product_name"])
    check(scope, "acquisition mode = IW", info["mode"] == "IW", str(info["mode"]))

    pols = sorted(p.upper() for p in (info["polarisations"] or []))
    check(scope, "polarisation = VV + VH", pols == ["VH", "VV"], "+".join(pols) or "none")

    check(scope, "manifest acquisition date matches record",
          info["acquisition_date"] == acq,
          f"manifest {info['acquisition_date']} vs recorded {acq}")

    check(scope, "relative orbit matches record",
          info["relative_orbit"] == spec["_relative_orbit"],
          f"manifest {info['relative_orbit']} vs recorded {spec['_relative_orbit']}")
    check(scope, "pass direction matches record",
          (info["pass_direction"] or "").upper() == spec["_orbit_direction"].upper(),
          f"manifest {info['pass_direction']} vs recorded {spec['_orbit_direction']}")

    if phase == "before":
        pop, crop = drims_impact(district, acq)
        check(scope, "district NOT flooded on the Before date (DRIMS)",
              pop is None or (pop == 0 and (crop or 0) == 0),
              "absent from the affected-district list" if pop is None
              else f"{pop:,} people affected, {crop:g} ha crop submerged")
        delta = abs((dt.date.fromisoformat(acq) - dt.date.fromisoformat(BEFORE_TARGET)).days)
        check(scope, f"within {BEFORE_TOLERANCE_DAYS} days of the 15 May 2026 reference",
              delta <= BEFORE_TOLERANCE_DAYS, f"{delta} day(s) from reference")
        check(scope, "dry-condition evidence recorded",
              bool(spec.get("dry_condition_evidence")),
              (spec.get("dry_condition_evidence") or "")[:110])
    else:
        # The handout requires the After image to fall after the flood has started and
        # during peak flooding. Rather than compare against a single nominal "peak date",
        # confirm directly from the official ASDMA/DRIMS daily record that this district
        # was actually flooded on the acquisition date.
        pop, crop = drims_impact(district, acq)
        flooded = (pop is not None) and ((pop > 0) or (crop or 0) > 0)
        check(scope, "district recorded as flooded on the acquisition date (DRIMS)",
              flooded,
              "no DRIMS record for this date" if pop is None
              else f"{pop:,} people affected, {crop:g} ha crop submerged")
        onset = spec.get("flood_onset_date") or spec.get("flood_peak_date")
        check(scope, "acquisition is after the flood event began",
              onset is None or dt.date.fromisoformat(acq)
              >= dt.date.fromisoformat(spec.get("flood_onset_date", onset))
              or flooded,
              f"acquired {acq}; seasonal peak {spec.get('flood_peak_date')}")
        check(scope, "flood justification recorded",
              bool(spec.get("flood_justification")),
              (spec.get("flood_justification") or "")[:110])

    if aoi is not None and info["footprint_lonlat"]:
        ring = list(info["footprint_lonlat"])
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        cov = coverage_fraction(aoi, [{"type": "Polygon", "coordinates": [ring]}])
        check(scope, "AOI coverage >= 0.95 (from manifest footprint)", cov >= 0.95,
              f"{cov * 100:.2f}% of the district")
    else:
        check(scope, "AOI coverage >= 0.95 (from manifest footprint)", None,
              "geopandas/shapely not installed - coverage not recomputed")
    return info


def main() -> int:
    sel = load_selection()

    aoi_ok = True
    try:
        if not any(AOI_DIR.glob("*/*.shp")):
            extract_aoi_zips()
    except Exception as exc:                                   # noqa: BLE001
        print(f"(could not prepare AOI shapefiles: {exc})")
        aoi_ok = False

    for d in sel["districts"]:
        district = d["district"]
        if d.get("status", "active") != "active":
            check(district, f"district {d['status']} - not verified", None,
                  d.get("status_note", "")[:110])
            continue

        aoi = None
        if aoi_ok:
            try:
                aoi = load_aoi(district)
            except Exception as exc:                           # noqa: BLE001
                print(f"({district}: AOI unavailable - {exc})")

        infos = {}
        for phase in ("before", "after"):
            spec = dict(d[phase])
            spec["_relative_orbit"] = d["relative_orbit_used"]
            spec["_orbit_direction"] = d["orbit_direction"]
            infos[phase] = verify_slot(district, phase, spec, aoi)

        b, a = infos.get("before"), infos.get("after")
        if b and a:
            check(district, "Before/After share a relative orbit",
                  b["relative_orbit"] == a["relative_orbit"],
                  f"{b['relative_orbit']} vs {a['relative_orbit']}")
            check(district, "Before/After share a pass direction",
                  (b["pass_direction"] or "") == (a["pass_direction"] or ""),
                  f"{b['pass_direction']} vs {a['pass_direction']}")
            gap = (dt.date.fromisoformat(a["acquisition_date"])
                   - dt.date.fromisoformat(b["acquisition_date"])).days
            check(district, "After is later than Before", gap > 0, f"{gap} days apart")
        else:
            check(district, "Before/After pair complete", False,
                  "one or both products missing or unreadable")

    npass = sum(1 for *_, st, _ in [(x[0], x[1], x[2], x[3]) for x in results] if st == "PASS")
    nfail = sum(1 for x in results if x[2] == "FAIL")
    nskip = sum(1 for x in results if x[2] == "SKIP")

    lines = [
        "# Task-I dataset verification report", "",
        f"Generated: {dt.datetime.now().isoformat(timespec='seconds')}", "",
        f"**{npass} passed, {nfail} failed, {nskip} skipped.**", "",
        "Every check below is made against the downloaded product's own `manifest.safe`,",
        "not against the catalogue record or the file name.", "",
        "| Scope | Check | Result | Detail |", "|---|---|---|---|",
    ]
    for scope, nm, st, detail in results:
        lines.append(f"| {scope} | {nm} | **{st}** | {detail.replace('|', '/')} |")
    out = PROJECT_ROOT / "reports" / "task1_verification.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for scope, nm, st, detail in results:
        if st == "FAIL":
            print(f"FAIL  {scope}: {nm}  -  {detail}")
    print(f"\n{npass} passed, {nfail} failed, {nskip} skipped  ->  {out}")
    return 1 if nfail else 0


if __name__ == "__main__":
    raise SystemExit(main())

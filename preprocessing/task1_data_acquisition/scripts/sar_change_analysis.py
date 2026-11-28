"""District-suitability quality gate: is there a real, coherent flood signal in the pair?

Runs the Before/After Sentinel-1 pair for one district through minimal preprocessing
(scripts/sar_preprocess.py) and then asks, from the pixels rather than from news:

  * how much of the district changed, and by how much
  * is the change spatially coherent, or scattered speckle
  * how much of it is new open water as opposed to the dry-season river widening
  * do VV and VH agree

Water is detected with a threshold derived from the data (Otsu on the AOI sigma0-dB
histogram), not hardcoded, and then sanity-checked against the physically expected range
for open water. "New water" is water in the After image that was NOT water in the Before
image, which removes permanent water bodies automatically.

Outputs, per district, under data/analysis/<District>/ and reports/figures/:
  stats.json          every number quoted in the report
  *_db.npy            the geocoded dB rasters, for reuse in Task II
  <District>_sar_change.png

Usage:  python scripts/sar_change_analysis.py --district Darrang
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, METADATA, PROJECT_ROOT, load_aoi, product_path  # noqa: E402
from sar_preprocess import common_grid, sigma0_geocoded, to_db  # noqa: E402

PIXEL_DEG = 0.0003          # ~33 m at this latitude
LOOKS = 3                   # 3x3 intensity multilook before geocoding
MIN_PATCH_HA = 5.0          # a coherent inundation patch, for the coherence metric


def _polygon_km2(geom):
    """True geodesic area of the district polygon (WGS84 ellipsoid), km2.

    Distinct from aoi_area_km2, which counts valid 30 m analysis pixels and is
    therefore quantised by the pixel grid along a ragged boundary.
    """
    from pyproj import Geod
    a, _ = Geod(ellps="WGS84").geometry_area_perimeter(geom)
    return abs(a) / 1e6

def otsu(values: np.ndarray, lo: float = -30.0, hi: float = 5.0, bins: int = 300):
    v = values[np.isfinite(values)]
    v = v[(v > lo) & (v < hi)]
    if v.size < 1000:
        return None, None
    hist, edges = np.histogram(v, bins=bins, range=(lo, hi))
    hist = hist.astype(float)
    centres = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(hist)
    w1 = hist.sum() - w0
    m0 = np.cumsum(hist * centres) / np.maximum(w0, 1)
    m1 = (np.cumsum((hist * centres)[::-1])[::-1] - hist * centres + 1e-9) / np.maximum(w1, 1)
    var = w0 * w1 * (m0 - m1) ** 2
    k = int(np.nanargmax(var[:-1]))
    return float(centres[k]), (hist, centres)


def pixel_area_ha(lat: float) -> float:
    m_per_deg_lat = 111_132.0
    m_per_deg_lon = 111_320.0 * np.cos(np.deg2rad(lat))
    return (PIXEL_DEG * m_per_deg_lat) * (PIXEL_DEG * m_per_deg_lon) / 10_000.0


def patch_stats(mask: np.ndarray, px_ha: float) -> dict:
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return {"n_patches": 0, "largest_ha": 0.0, "coherent_fraction": 0.0,
                "n_patches_ge_min": 0, "area_ge_min_ha": 0.0}
    sizes = np.bincount(lab.ravel())[1:] * px_ha
    big = sizes >= MIN_PATCH_HA
    total = sizes.sum()
    return {
        "n_patches": int(n),
        "largest_ha": float(sizes.max()),
        "n_patches_ge_min": int(big.sum()),
        "area_ge_min_ha": float(sizes[big].sum()),
        "coherent_fraction": float(sizes[big].sum() / total) if total > 0 else 0.0,
    }


def analyse(district: str) -> dict:
    sel = json.loads((METADATA / "selection.json").read_text(encoding="utf-8"))
    d = next(x for x in sel["districts"] if x["district"] == district)

    aoi = load_aoi(district)
    bounds = aoi.bounds
    tf, shape = common_grid(bounds, PIXEL_DEG)
    px_ha = pixel_area_ha(0.5 * (bounds[1] + bounds[3]))

    status = d.get("status", "active")
    paths = {
        phase: product_path(district, phase, d[phase]["acquisition_date"], status)
        for phase in ("before", "after")
    }

    # AOI mask on the common grid
    from rasterio.features import geometry_mask
    inside = ~geometry_mask([aoi.__geo_interface__], out_shape=shape, transform=tf,
                            invert=False)

    db = {}
    for phase, p in paths.items():
        for pol in ("vv", "vh"):
            print(f"  {district} {phase} {pol} ...", flush=True)
            s0 = sigma0_geocoded(str(p), pol, bounds, tf, shape, looks=LOOKS)
            arr = to_db(s0)
            arr[~inside] = np.nan
            db[f"{phase}_{pol}"] = arr.astype(np.float32)

    out = DATA / "analysis" / district
    out.mkdir(parents=True, exist_ok=True)
    for k, v in db.items():
        np.save(out / f"{k}_db.npy", v)
    np.save(out / "aoi_mask.npy", inside)
    json.dump({"transform": list(tf.to_gdal()), "shape": list(shape),
               "pixel_deg": PIXEL_DEG, "pixel_ha": px_ha},
              open(out / "grid.json", "w"), indent=1)

    valid = inside & np.isfinite(db["before_vv"]) & np.isfinite(db["after_vv"]) \
            & np.isfinite(db["before_vh"]) & np.isfinite(db["after_vh"])
    n_valid = int(valid.sum())
    aoi_ha = n_valid * px_ha

    res: dict = {
        "district": district,
        "before_date": d["before"]["acquisition_date"],
        "after_date": d["after"]["acquisition_date"],
        "relative_orbit": d["relative_orbit_used"],
        "orbit_direction": d["orbit_direction"],
        "pixel_m": round(PIXEL_DEG * 111_320 * np.cos(np.deg2rad(bounds[1])), 1),
        "looks_multilook": LOOKS,
        "aoi_valid_pixels": n_valid,
        "aoi_area_ha": round(aoi_ha, 1),
        "aoi_area_km2": round(aoi_ha / 100.0, 1),
        "aoi_polygon_km2": round(_polygon_km2(aoi), 1),
    }

    for pol in ("vv", "vh"):
        b, a = db[f"before_{pol}"], db[f"after_{pol}"]
        diff = a - b
        dv = diff[valid]
        res[pol] = {
            "before_mean_db": round(float(np.nanmean(b[valid])), 2),
            "after_mean_db": round(float(np.nanmean(a[valid])), 2),
            "scene_mean_shift_db": round(float(np.nanmean(dv)), 2),
            "diff_median_db": round(float(np.nanmedian(dv)), 2),
            "diff_std_db": round(float(np.nanstd(dv)), 2),
            "frac_drop_gt_3db": round(float((dv < -3).mean()), 4),
            "frac_drop_gt_6db": round(float((dv < -6).mean()), 4),
        }

    # --- water detection on VV, threshold learned from the After histogram ---
    thr_after, hist_after = otsu(db["after_vv"][valid])
    thr_before, hist_before = otsu(db["before_vv"][valid])
    thr = thr_after if thr_after is not None else -16.0
    thr = float(np.clip(thr, -22.0, -12.0))     # physical guard rail for open water
    res["water_threshold_db_vv"] = round(thr, 2)
    res["otsu_raw_after_db"] = None if thr_after is None else round(thr_after, 2)
    res["otsu_raw_before_db"] = None if thr_before is None else round(thr_before, 2)

    w_before = valid & (db["before_vv"] < thr)
    w_after = valid & (db["after_vv"] < thr)
    new_water = w_after & ~w_before
    # require a real drop too, so a pixel already near the threshold does not flip on speckle
    new_water_strict = new_water & ((db["after_vv"] - db["before_vv"]) < -3.0)

    res["permanent_water_ha"] = round(float(w_before.sum() * px_ha), 1)
    res["permanent_water_pct_aoi"] = round(float(w_before.sum() / n_valid * 100), 2)
    res["after_water_ha"] = round(float(w_after.sum() * px_ha), 1)
    res["after_water_pct_aoi"] = round(float(w_after.sum() / n_valid * 100), 2)
    res["new_water_ha"] = round(float(new_water.sum() * px_ha), 1)
    res["new_water_pct_aoi"] = round(float(new_water.sum() / n_valid * 100), 2)
    res["new_water_strict_ha"] = round(float(new_water_strict.sum() * px_ha), 1)
    res["new_water_strict_pct_aoi"] = round(float(new_water_strict.sum() / n_valid * 100), 2)

    res["coherence_new_water"] = patch_stats(new_water_strict, px_ha)

    # --- confound: how much new water merely hugs the dry-season channel? ---
    from scipy import ndimage
    for buf_px in (3, 10, 30):      # ~100 m, ~330 m, ~1 km
        near = ndimage.binary_dilation(w_before, iterations=buf_px)
        away = new_water_strict & ~near
        res[f"new_water_strict_beyond_{buf_px}px_ha"] = round(float(away.sum() * px_ha), 1)
    res["new_water_away_from_channel_ha"] = res["new_water_strict_beyond_10px_ha"]

    # --- VH cross-check: flooded vegetation and open water both drop in VH ---
    thr_vh, _ = otsu(db["after_vv"][valid])     # placeholder to keep structure clear
    vh_drop = valid & ((db["after_vh"] - db["before_vh"]) < -3.0)
    res["vh_drop_gt_3db_ha"] = round(float(vh_drop.sum() * px_ha), 1)
    both = vh_drop & new_water_strict
    res["vv_vh_agreement_frac"] = round(
        float(both.sum() / max(new_water_strict.sum(), 1)), 3)

    # --- speckle floor: how much "new water" would pure noise produce? ---
    # Compare against the opposite-sign tail, which cannot be flooding.
    dvv = (db["after_vv"] - db["before_vv"])
    rise = valid & (dvv > 3.0) & (db["after_vv"] < thr)
    res["false_positive_proxy_ha"] = round(float(rise.sum() * px_ha), 1)

    res["_hist"] = {
        "after_vv": [hist_after[0].tolist(), hist_after[1].tolist()] if hist_after else None,
        "before_vv": [hist_before[0].tolist(), hist_before[1].tolist()] if hist_before else None,
    }

    np.save(out / "new_water_strict.npy", new_water_strict)
    np.save(out / "permanent_water.npy", w_before)
    json.dump({k: v for k, v in res.items() if k != "_hist"},
              open(out / "stats.json", "w"), indent=2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", action="append", required=True)
    args = ap.parse_args()
    allres = {}
    for dist in args.district:
        print(f"\n=== {dist} ===", flush=True)
        allres[dist] = analyse(dist)
        r = allres[dist]
        print(f"  AOI {r['aoi_area_km2']} km2 | water thr {r['water_threshold_db_vv']} dB")
        print(f"  VV mean shift {r['vv']['scene_mean_shift_db']} dB | "
              f"VH {r['vh']['scene_mean_shift_db']} dB")
        print(f"  permanent water {r['permanent_water_ha']} ha "
              f"({r['permanent_water_pct_aoi']}%)")
        print(f"  NEW water (strict) {r['new_water_strict_ha']} ha "
              f"({r['new_water_strict_pct_aoi']}% of AOI)")
        print(f"  away from channel  {r['new_water_away_from_channel_ha']} ha")
        c = r["coherence_new_water"]
        print(f"  coherence: {c['n_patches']} patches, largest {c['largest_ha']} ha, "
              f"{c['coherent_fraction']*100:.0f}% in patches >= {MIN_PATCH_HA} ha")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

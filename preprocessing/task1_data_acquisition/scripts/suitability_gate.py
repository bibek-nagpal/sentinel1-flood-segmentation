"""The district suitability gate - one implementation, applied identically to every district.

Consumes the geocoded dB rasters written by sar_change_analysis.py and computes the full
metric set used to judge whether a Before/After pair carries a usable flood signal:

  * Before/After VV and VH water response
  * persistence/detectability of known dry-season water
  * new-water extent in VV and VH, and where both agree
  * VV/VH agreement
  * spatial coherence and largest coherent patches
  * stable-land control change (the calibration sanity check)
  * noise-floor and physically contradictory-pixel diagnostics
  * class balance and usable labelled-pixel count

Method, fixed for all districts so the comparison is meaningful:
  - water thresholds come from Otsu on the **Before** (dry-season) image and are applied
    unchanged to both dates. Re-deriving a threshold per date hides the failure mode where
    the After image has no water mode at all.
  - "new water" = below the Before-derived threshold, not water in the Before image, and
    dropped by more than 3 dB.
  - CAVEAT on `bimodality_after`: it measures histogram trough depth, so it falls both when
    the water mode DISAPPEARS (signal destroyed - Biswanath) and when the water population
    becomes large and broad because inundation spans open water, flooded vegetation and wet
    soil (signal abundant - Golaghat). It must never be read on its own. The metrics that
    separate those two cases are `known_water_still_detected_pct`, the mean sigma0 inside
    the new-water mask, and the patch-size structure.
  - stable land = outside a 1 km buffer around Before-image water.

Writes data/analysis/<District>/gate.json and prints a comparison table.

Usage:  python scripts/suitability_gate.py --district Darrang --district Biswanath
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, PROJECT_ROOT  # noqa: E402

MIN_PATCH_HA = 5.0
DROP_DB = 3.0
NOISE_FLOOR_VH = -32.0
CHANNEL_BUFFER_PX = 10      # ~330 m
STABLE_BUFFER_PX = 33       # ~1 km


def otsu(v, lo, hi, bins=400):
    v = v[np.isfinite(v)]
    v = v[(v > lo) & (v < hi)]
    if v.size < 1000:
        return None, 0.0
    h, e = np.histogram(v, bins=bins, range=(lo, hi))
    h = h.astype(float)
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h)
    w1 = h.sum() - w0
    cs = np.cumsum(h * c)
    m0 = cs / np.maximum(w0, 1e-9)
    m1 = (cs[-1] - cs) / np.maximum(w1, 1e-9)
    k = int(np.argmax((w0 * w1 * (m0 - m1) ** 2)[:-1]))
    left, right = h[c < c[k]], h[c >= c[k]]
    bim = 0.0 if left.sum() == 0 or right.sum() == 0 else \
        1.0 - h[k] / max(min(left.max(), right.max()), 1e-9)
    return float(c[k]), float(bim)


def patches(mask, px_ha):
    """Patch-size structure of a change mask.

    The fraction of area in LARGE contiguous patches is the useful discriminator between
    genuine sheet inundation and field-scale look-alikes such as monsoon paddy, which in
    Assam sits in parcels well under 5 ha. A patch of 100 ha is roughly a hundred fields.
    """
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    if n == 0:
        return {"n_patches": 0, "largest_ha": 0.0, "n_patches_ge_5ha": 0,
                "coherent_fraction": 0.0, "frac_ge_100ha": 0.0, "frac_ge_250ha": 0.0}
    s = np.bincount(lab.ravel())[1:] * px_ha
    tot = s.sum()
    return {"n_patches": int(n), "largest_ha": round(float(s.max()), 1),
            "n_patches_ge_5ha": int((s >= MIN_PATCH_HA).sum()),
            "coherent_fraction": round(float(s[s >= MIN_PATCH_HA].sum() / tot), 3),
            "frac_ge_100ha": round(float(s[s >= 100].sum() / tot), 3),
            "frac_ge_250ha": round(float(s[s >= 250].sum() / tot), 3)}


def gate(district: str) -> dict:
    from scipy import ndimage
    p = DATA / "analysis" / district
    g = json.loads((p / "grid.json").read_text())
    px = g["pixel_ha"]
    st = json.loads((p / "stats.json").read_text())
    m = np.load(p / "aoi_mask.npy")
    A = {k: np.load(p / f"{k}_db.npy") for k in
         ("before_vv", "after_vv", "before_vh", "after_vh")}
    v = m.copy()
    for a in A.values():
        v &= np.isfinite(a)
    n = int(v.sum())

    r = {"district": district, "before_date": st["before_date"], "after_date": st["after_date"],
         "relative_orbit": st["relative_orbit"], "orbit_direction": st["orbit_direction"],
         "pixel_m": st["pixel_m"], "aoi_km2": round(n * px / 100, 1), "valid_px": n}

    dvv = A["after_vv"] - A["before_vv"]
    dvh = A["after_vh"] - A["before_vh"]
    thr = {}
    for pol, lo, hi in (("vv", -32, 0), ("vh", -38, -6)):
        tB, bB = otsu(A[f"before_{pol}"][v], lo, hi)
        tA, bA = otsu(A[f"after_{pol}"][v], lo, hi)
        thr[pol] = tB
        wB = v & (A[f"before_{pol}"] < tB)
        wA = v & (A[f"after_{pol}"] < tB)
        r[pol] = {
            "otsu_before_db": round(tB, 2), "bimodality_before": round(bB, 3),
            "otsu_after_db": round(tA, 2) if tA is not None else None,
            "bimodality_after": round(bA, 3),
            "mean_before_db": round(float(np.nanmean(A[f"before_{pol}"][v])), 2),
            "mean_after_db": round(float(np.nanmean(A[f"after_{pol}"][v])), 2),
            "water_before_ha": round(float(wB.sum() * px), 0),
            "water_after_ha": round(float(wA.sum() * px), 0),
            "water_change_ha": round(float((wA.sum() - wB.sum()) * px), 0),
            "water_after_pct_aoi": round(float(100 * wA.sum() / n), 2),
        }

    # persistence of KNOWN dry-season water (defined from VV, the cleaner Before channel)
    river = v & (A["before_vv"] < thr["vv"])
    r["known_dry_season_water_ha"] = round(float(river.sum() * px), 0)
    for pol in ("vv", "vh"):
        still = float(np.mean(A[f"after_{pol}"][river] < thr[pol])) if river.sum() else 0.0
        r[pol]["known_water_still_detected_pct"] = round(100 * still, 1)
        r[pol]["delta_over_known_water_db"] = round(
            float(np.nanmean((dvv if pol == "vv" else dvh)[river])), 2)

    # stable-land control
    stable = v & ~ndimage.binary_dilation(river, iterations=STABLE_BUFFER_PX)
    r["stable_land_ha"] = round(float(stable.sum() * px), 0)
    r["stable_land_dVV_db"] = round(float(np.nanmean(dvv[stable])), 2)
    r["stable_land_dVH_db"] = round(float(np.nanmean(dvh[stable])), 2)
    r["stable_land_dVV_sd"] = round(float(np.nanstd(dvv[stable])), 2)

    # new water
    newV = v & (A["after_vv"] < thr["vv"]) & ~(A["before_vv"] < thr["vv"]) & (dvv < -DROP_DB)
    newH = v & (A["after_vh"] < thr["vh"]) & ~(A["before_vh"] < thr["vh"]) & (dvh < -DROP_DB)
    both, either = newV & newH, newV | newH
    for nm, msk in (("new_VV", newV), ("new_VH", newH), ("new_BOTH", both),
                    ("new_EITHER", either)):
        r[nm + "_ha"] = round(float(msk.sum() * px), 0)
        r[nm + "_pct_aoi"] = round(float(100 * msk.sum() / n), 2)
    r["vv_vh_agreement"] = round(float(both.sum() / max(either.sum(), 1)), 3)

    perm = (v & (A["before_vv"] < thr["vv"])) | (v & (A["before_vh"] < thr["vh"]))
    near = ndimage.binary_dilation(perm, iterations=CHANNEL_BUFFER_PX)
    r["new_BOTH_away_from_channel_ha"] = round(float((both & ~near).sum() * px), 0)
    r["new_EITHER_away_from_channel_ha"] = round(float((either & ~near).sum() * px), 0)

    r["coherence_new_BOTH"] = patches(both, px)
    r["coherence_new_EITHER"] = patches(either, px)
    # Mean After-VV level inside the new-water mask. Open water sits near -18..-22 dB;
    # a value much above ~-16 dB means the "water" class is not convincingly water.
    r["new_EITHER_mean_after_vv_db"] = round(float(np.nanmean(A["after_vv"][either])), 2) \
        if either.any() else None

    # diagnostics
    r["contradictory_px_ha"] = round(float((v & (dvv < -DROP_DB) & (dvh > DROP_DB)).sum() * px), 0)
    for k in ("before_vh", "after_vh"):
        r[f"{k}_below_noise_floor_pct"] = round(float(100 * np.mean(A[k][v] < NOISE_FLOOR_VH)), 2)
    r["brightening_gt3dB_ha"] = round(float((v & (dvv > DROP_DB)).sum() * px), 0)

    # class balance / usable labels
    wA_vv = v & (A["after_vv"] < thr["vv"])
    wA_vh = v & (A["after_vh"] < thr["vh"])
    r["class_balance_after_water_pct_VV"] = round(float(100 * wA_vv.sum() / n), 2)
    r["class_balance_after_water_pct_VH"] = round(float(100 * wA_vh.sum() / n), 2)
    r["usable_labelled_px_water_after_VV"] = int(wA_vv.sum())
    r["usable_labelled_px_water_after_VH"] = int(wA_vh.sum())
    r["usable_labelled_px_new_water_EITHER"] = int(either.sum())

    (p / "gate.json").write_text(json.dumps(r, indent=2))
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", action="append", required=True)
    a = ap.parse_args()
    res = [gate(d) for d in a.district]
    rows = [
        ("Before -> After", lambda r: f"{r['before_date'][5:]} -> {r['after_date'][5:]}"),
        ("relative orbit", lambda r: f"{r['relative_orbit']} {r['orbit_direction'][:3]}"),
        ("AOI analysed (km2, valid-pixel count)", lambda r: f"{r['aoi_km2']:,.0f}"),
        ("stable-land dVV (control)", lambda r: f"{r['stable_land_dVV_db']:+.2f} dB"),
        ("dVV over known water", lambda r: f"{r['vv']['delta_over_known_water_db']:+.2f} dB"),
        ("dVH over known water", lambda r: f"{r['vh']['delta_over_known_water_db']:+.2f} dB"),
        ("known water still seen, VV", lambda r: f"{r['vv']['known_water_still_detected_pct']:.1f}%"),
        ("known water still seen, VH", lambda r: f"{r['vh']['known_water_still_detected_pct']:.1f}%"),
        ("After bimodality VV", lambda r: f"{r['vv']['bimodality_after']:.3f}"),
        ("After bimodality VH", lambda r: f"{r['vh']['bimodality_after']:.3f}"),
        ("water change VV (ha)", lambda r: f"{r['vv']['water_change_ha']:+,.0f}"),
        ("water change VH (ha)", lambda r: f"{r['vh']['water_change_ha']:+,.0f}"),
        ("new water VV (ha)", lambda r: f"{r['new_VV_ha']:,.0f}"),
        ("new water VH (ha)", lambda r: f"{r['new_VH_ha']:,.0f}"),
        ("new water both (ha)", lambda r: f"{r['new_BOTH_ha']:,.0f}"),
        ("VV/VH agreement", lambda r: f"{r['vv_vh_agreement']:.3f}"),
        ("coherent frac (>=5 ha)", lambda r: f"{r['coherence_new_EITHER']['coherent_fraction']:.3f}"),
        ("frac in >=100 ha patches", lambda r: f"{r['coherence_new_EITHER']['frac_ge_100ha']:.3f}"),
        ("frac in >=250 ha patches", lambda r: f"{r['coherence_new_EITHER']['frac_ge_250ha']:.3f}"),
        ("largest patch (ha)", lambda r: f"{r['coherence_new_EITHER']['largest_ha']:,.0f}"),
        ("new water mean VV", lambda r: f"{r['new_EITHER_mean_after_vv_db']:.1f} dB"),
        ("away from channel (ha)", lambda r: f"{r['new_EITHER_away_from_channel_ha']:,.0f}"),
        ("contradictory px (ha)", lambda r: f"{r['contradictory_px_ha']:,.0f}"),
        ("VH below noise floor", lambda r: f"{r['after_vh_below_noise_floor_pct']:.2f}%"),
        ("class balance water VV", lambda r: f"{r['class_balance_after_water_pct_VV']:.2f}%"),
        ("class balance water VH", lambda r: f"{r['class_balance_after_water_pct_VH']:.2f}%"),
        ("labelled px (new, either)", lambda r: f"{r['usable_labelled_px_new_water_EITHER']:,}"),
    ]
    w = max(len(k) for k, _ in rows) + 2
    cw = 20
    print("\n" + " " * w + "".join(f"{r['district']:>{cw}}" for r in res))
    print("-" * (w + cw * len(res)))
    for label, fn in rows:
        print(f"{label:<{w}}" + "".join(f"{fn(r):>{cw}}" for r in res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

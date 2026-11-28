"""Render the Before/After SAR diagnostic panel for one district.

Six panels: Before VV, After VV, the VV difference, the water masks, and the
sigma0 distributions for VV and VH. Everything is drawn from the .npy rasters written
by sar_change_analysis.py, on the district AOI only.

Usage:  python scripts/sar_change_figure.py --district Darrang
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, PROJECT_ROOT  # noqa: E402

# Validated reference palette (light mode)
BLUE, ORANGE, INK, INK2, MUTED, GRID, SURFACE = (
    "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", required=True)
    a = ap.parse_args()
    D = a.district
    p = DATA / "analysis" / D
    st = json.loads((p / "stats.json").read_text())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm

    m = np.load(p / "aoi_mask.npy")
    bv, av = np.load(p / "before_vv_db.npy"), np.load(p / "after_vv_db.npy")
    bh, ah = np.load(p / "before_vh_db.npy"), np.load(p / "after_vh_db.npy")
    perm = np.load(p / "permanent_water.npy")
    new = np.load(p / "new_water_strict.npy")
    v = m & np.isfinite(bv) & np.isfinite(av)

    g = json.loads((p / "grid.json").read_text())
    tf = g["transform"]
    x0, y0 = tf[0], tf[3]
    ext = [x0, x0 + tf[1] * g["shape"][1], y0 + tf[5] * g["shape"][0], y0]

    fig = plt.figure(figsize=(15.5, 8.6))
    fig.patch.set_facecolor(SURFACE)
    gs = fig.add_gridspec(2, 3, hspace=0.26, wspace=0.14,
                          left=0.035, right=0.985, top=0.855, bottom=0.075)

    def show(ax, arr, title, **kw):
        d = np.where(v, arr, np.nan)
        im = ax.imshow(d, extent=ext, origin="upper", **kw)
        ax.set_title(title, fontsize=10, color=INK2, loc="left", pad=6)
        ax.tick_params(colors=MUTED, labelsize=7)
        for s in ax.spines.values():
            s.set_color(GRID)
        return im

    ax = fig.add_subplot(gs[0, 0])
    show(ax, bv, f"Before VV  {st['before_date']}", cmap="gray", vmin=-22, vmax=-2)
    ax = fig.add_subplot(gs[0, 1])
    im = show(ax, av, f"After VV  {st['after_date']}", cmap="gray", vmin=-22, vmax=-2)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("$\\sigma^0$ VV (dB)", fontsize=8, color=INK2)
    cb.ax.tick_params(colors=MUTED, labelsize=7)

    ax = fig.add_subplot(gs[0, 2])
    im = show(ax, av - bv, "Difference  After - Before (VV)",
              cmap="RdBu_r", vmin=-8, vmax=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("$\\Delta\\sigma^0$ (dB)   blue = darker = wetter", fontsize=8, color=INK2)
    cb.ax.tick_params(colors=MUTED, labelsize=7)

    ax = fig.add_subplot(gs[1, 0])
    cls = np.zeros(m.shape, dtype=np.int8)
    cls[v] = 0
    cls[perm] = 1
    cls[new] = 2
    cmap = ListedColormap(["#e9e8e2", BLUE, ORANGE])
    ax.imshow(np.where(v, cls, np.nan), extent=ext, origin="upper",
              cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3))
    ax.set_title("Water masks", fontsize=10, color=INK2, loc="left", pad=6)
    ax.tick_params(colors=MUTED, labelsize=7)
    for s in ax.spines.values():
        s.set_color(GRID)
    import matplotlib.patches as mp
    ax.legend(handles=[mp.Patch(color=BLUE, label=f"water on {st['before_date']} "
                                                  f"({st['permanent_water_pct_aoi']}%)"),
                       mp.Patch(color=ORANGE, label=f"new water "
                                                    f"({st['new_water_strict_pct_aoi']}%)")],
              loc="lower left", fontsize=7.5, frameon=False, labelcolor=INK2)

    for col, (b, aa, lab) in enumerate(((bv, av, "VV"), (bh, ah, "VH")), start=1):
        ax = fig.add_subplot(gs[1, col])
        rng = (-32, 0) if lab == "VV" else (-38, -6)
        ax.hist(b[v], bins=140, range=rng, histtype="step", linewidth=1.6,
                color=MUTED, label=f"Before {st['before_date']}")
        ax.hist(aa[v], bins=140, range=rng, histtype="step", linewidth=1.6,
                color=BLUE, label=f"After {st['after_date']}")
        if lab == "VV":
            ax.axvline(st["water_threshold_db_vv"], color=ORANGE, lw=1.4, ls=(0, (4, 3)))
            ax.annotate(f"water threshold\n{st['water_threshold_db_vv']} dB",
                        xy=(st["water_threshold_db_vv"], 1), xycoords=("data", "axes fraction"),
                        xytext=(4, -4), textcoords="offset points", va="top",
                        fontsize=7, color=ORANGE)
        ax.set_title(f"$\\sigma^0$ {lab} distribution over the AOI",
                     fontsize=10, color=INK2, loc="left", pad=6)
        ax.set_xlabel("dB", fontsize=8, color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=7)
        ax.legend(fontsize=7.5, frameon=False, labelcolor=INK2)

    fig.suptitle(f"{D} - Sentinel-1 Before/After diagnostic "
                 f"(relative orbit {st['relative_orbit']} {st['orbit_direction'].lower()})",
                 x=0.035, y=0.965, ha="left", fontsize=14, color=INK, weight="medium")
    fig.text(0.035, 0.905,
             f"AOI {st.get('aoi_polygon_km2', st['aoi_area_km2']):,} km² "
             f"(district polygon, geodesic; {st['aoi_area_km2']:,} km² of valid pixels analysed). "
             f"{st['pixel_m']:.0f} m pixels, {st['looks_multilook']}x{st['looks_multilook']} "
             f"multilook, thermal-noise removed, calibrated to $\\sigma^0$, "
             f"GCP-geocoded. Mean AOI shift: VV {st['vv']['scene_mean_shift_db']:+.2f} dB, "
             f"VH {st['vh']['scene_mean_shift_db']:+.2f} dB.",
             ha="left", fontsize=8.6, color=MUTED)

    out = PROJECT_ROOT / "reports" / "figures" / f"{D}_sar_change.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=135, facecolor=SURFACE)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

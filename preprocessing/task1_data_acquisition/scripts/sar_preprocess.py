"""Minimal, defensible Sentinel-1 GRD preprocessing for Before/After change detection.

Chain, per product and polarisation, restricted to the district AOI:

  1. locate the AOI window in radar geometry using the product's 210 GCPs
  2. read the DN window straight out of the SAFE ZIP (the COG rasters are STORED, so
     /vsizip gives true random access - nothing is extracted)
  3. thermal-noise removal using the product's range noise LUT
  4. radiometric calibration to sigma0 using the product's calibration LUT
  5. multilooking (intensity averaging) to suppress speckle
  6. GCP-based geocoding to EPSG:4326 on a fixed common grid, with averaging
  7. clip to the district polygon

Notes and limitations, stated rather than hidden:

  * Geocoding is ellipsoidal (no DEM), so this is not full Range-Doppler terrain
    correction. The AOIs are Brahmaputra floodplain at roughly 40-80 m elevation and
    nearly flat, where the planimetric error from ignoring terrain is well under one
    analysis pixel. Both dates of a pair are on the SAME relative orbit and pass, so
    whatever residual geolocation error remains is almost identical in both and largely
    cancels in the difference.
  * Noise removal uses the range LUT. The azimuth noise vector is not applied; its
    contribution is second order for this purpose and, being date-invariant for a
    repeated orbit, largely cancels in the difference.
  * Averaging is done on intensity (sigma0), never on amplitude or dB, so the
    multilooked values stay unbiased estimates of mean backscatter.
"""
from __future__ import annotations

import os
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.transform import GCPTransformer, from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window

EPS = 1e-12


# --------------------------------------------------------------------------- LUTs
def _grid_from_xml(xml_bytes: bytes, vector_tag: str, value_tag: str):
    """Parse an S1 annotation LUT into (lines, pixel-vectors, value-vectors)."""
    root = ET.fromstring(xml_bytes)
    lines, pix, vals = [], [], []
    for v in root.iter(vector_tag):
        ln = v.find("line")
        px = v.find("pixel")
        vl = v.find(value_tag)
        if ln is None or px is None or vl is None:
            continue
        lines.append(int(ln.text))
        pix.append(np.fromstring(px.text, sep=" "))
        vals.append(np.fromstring(vl.text, sep=" "))
    if not lines:
        raise ValueError(f"no <{vector_tag}> with <{value_tag}> found")
    order = np.argsort(lines)
    return (np.array(lines)[order], [pix[i] for i in order], [vals[i] for i in order])


def _interp_lut(lines, pix_vecs, val_vecs, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of an S1 LUT onto a (rows x cols) window grid."""
    # interpolate each bracketing azimuth vector across range, then blend in azimuth
    per_line = np.empty((len(lines), cols.size), dtype=np.float32)
    for i, (p, v) in enumerate(zip(pix_vecs, val_vecs)):
        per_line[i] = np.interp(cols, p, v).astype(np.float32)
    idx = np.clip(np.searchsorted(lines, rows), 1, len(lines) - 1)
    l0, l1 = lines[idx - 1], lines[idx]
    w = np.where(l1 > l0, (rows - l0) / np.maximum(l1 - l0, 1), 0.0).astype(np.float32)
    return per_line[idx - 1] * (1.0 - w)[:, None] + per_line[idx] * w[:, None]


# ------------------------------------------------------------------------ product
@dataclass
class Product:
    zip_path: str
    safe_root: str

    @classmethod
    def open(cls, zip_path: str) -> "Product":
        with zipfile.ZipFile(zip_path) as z:
            root = next(n.split("/")[0] for n in z.namelist() if n.split("/")[0].endswith(".SAFE"))
        return cls(os.path.abspath(zip_path), root)

    def _member(self, predicate) -> str:
        with zipfile.ZipFile(self.zip_path) as z:
            return next(n for n in z.namelist() if predicate(n))

    def measurement(self, pol: str) -> str:
        return self._member(lambda n: "/measurement/" in n and f"-{pol}-" in n
                            and n.lower().endswith((".tiff", ".tif")))

    def _xml(self, kind: str, pol: str) -> bytes:
        name = self._member(lambda n: f"/calibration/{kind}-" in n and f"-{pol}-" in n
                            and n.endswith(".xml"))
        with zipfile.ZipFile(self.zip_path) as z:
            return z.read(name)

    def vsi(self, pol: str) -> str:
        return f"/vsizip/{self.zip_path}/{self.measurement(pol)}"


# ------------------------------------------------------------------------- window
def aoi_window(gcps, width: int, height: int, aoi_bounds, margin: int = 400) -> Window:
    """Pixel window in radar geometry covering the AOI bounding box."""
    x0, y0, x1, y1 = aoi_bounds
    gx = np.linspace(x0, x1, 40)
    gy = np.linspace(y0, y1, 40)
    xs, ys = np.meshgrid(gx, gy)
    with GCPTransformer(gcps) as tf:
        rows, cols = tf.rowcol(xs.ravel().tolist(), ys.ravel().tolist(), op=float)
    rows = np.asarray(rows, dtype=float)
    cols = np.asarray(cols, dtype=float)
    ok = np.isfinite(rows) & np.isfinite(cols)
    if not ok.any():
        raise RuntimeError("AOI does not project into this product")
    r0 = max(0, int(np.floor(rows[ok].min())) - margin)
    r1 = min(height, int(np.ceil(rows[ok].max())) + margin)
    c0 = max(0, int(np.floor(cols[ok].min())) - margin)
    c1 = min(width, int(np.ceil(cols[ok].max())) + margin)
    return Window(c0, r0, max(1, c1 - c0), max(1, r1 - r0))


def multilook(arr: np.ndarray, f: int) -> np.ndarray:
    """Average intensity over f x f blocks (never amplitude, never dB)."""
    if f <= 1:
        return arr
    h, w = arr.shape[0] // f * f, arr.shape[1] // f * f
    return arr[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


# ---------------------------------------------------------------------- main step
def sigma0_geocoded(zip_path: str, pol: str, aoi_bounds, dst_transform, dst_shape,
                    looks: int = 3, denoise: bool = True,
                    block_rows: int = 1536) -> np.ndarray:
    """Return AOI-clipped, geocoded sigma0 (linear power) on the given grid.

    The radar-geometry window is read and calibrated in row blocks so peak memory stays
    bounded regardless of district size; each block is multilooked before being kept, so
    only the reduced array is held. Arithmetic is identical to the whole-window version.
    """
    prod = Product.open(zip_path)
    nl = npx = nvals = None
    with rasterio.open(prod.vsi(pol)) as ds:
        gcps, _ = ds.gcps
        win = aoi_window(gcps, ds.width, ds.height, aoi_bounds)
        cols = np.arange(win.col_off, win.col_off + win.width, dtype=np.float32)

        if denoise:
            nl, npx, nvals = _grid_from_xml(prod._xml("noise", pol),
                                            "noiseRangeVector", "noiseRangeLut")
        cl, cpx, cvals = _grid_from_xml(prod._xml("calibration", pol),
                                        "calibrationVector", "sigmaNought")

        step = max(looks, (block_rows // looks) * looks)   # keep blocks multilook-aligned
        chunks = []
        for r in range(0, (win.height // looks) * looks, step):
            h = min(step, (win.height // looks) * looks - r)
            sub = Window(win.col_off, win.row_off + r, win.width, h)
            dn = ds.read(1, window=sub).astype(np.float32)
            rows = np.arange(sub.row_off, sub.row_off + h, dtype=np.float32)
            power = dn * dn
            del dn
            if denoise:
                power -= _interp_lut(nl, npx, nvals, rows, cols)
                np.maximum(power, 0.0, out=power)
            a = _interp_lut(cl, cpx, cvals, rows, cols)
            power /= np.maximum(a * a, EPS)
            del a
            chunks.append(multilook(power, looks).astype(np.float32))
            del power
        sigma0 = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), np.float32)
        del chunks

    # GCPs expressed in the multilooked window's own pixel coordinates
    shifted = [
        GroundControlPoint(row=(g.row - win.row_off) / looks,
                           col=(g.col - win.col_off) / looks,
                           x=g.x, y=g.y, z=g.z)
        for g in gcps
    ]
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(
        source=sigma0, destination=dst,
        gcps=shifted, src_crs="EPSG:4326", src_nodata=np.nan,
        dst_transform=dst_transform, dst_crs="EPSG:4326", dst_nodata=np.nan,
        resampling=Resampling.average, tps=True,
    )
    return dst


def common_grid(aoi_bounds, pixel_deg: float):
    """A fixed lon/lat grid covering the AOI, shared by both dates of a pair."""
    x0, y0, x1, y1 = aoi_bounds
    x0 = np.floor(x0 / pixel_deg) * pixel_deg
    y1 = np.ceil(y1 / pixel_deg) * pixel_deg
    w = int(np.ceil((x1 - x0) / pixel_deg))
    h = int(np.ceil((y1 - y0) / pixel_deg))
    return from_origin(x0, y1, pixel_deg, pixel_deg), (h, w)


def to_db(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(np.where(x > EPS, x, np.nan))


# Backwards-compatible alias: the main entry point is already block-wise.
sigma0_geocoded_blocks = sigma0_geocoded

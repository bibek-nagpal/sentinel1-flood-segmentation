"""Read the real metadata out of a Sentinel-1 SAFE product ZIP, without extracting it.

Everything here is parsed from `manifest.safe` inside the archive, so the checks in
verify_dataset.py test the product that was actually downloaded rather than trusting the
catalogue record or the file name.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

NS = {
    "safe": "http://www.esa.int/safe/sentinel-1.0",
    "s1": "http://www.esa.int/safe/sentinel-1.0/sentinel-1",
    "s1sarl1": "http://www.esa.int/safe/sentinel-1.0/sentinel-1/sar/level-1",
    "s1sar": "http://www.esa.int/safe/sentinel-1.0/sentinel-1/sar",
    "gml": "http://www.opengis.net/gml",
}


def _text(root, path):
    el = root.find(path, NS)
    return el.text.strip() if el is not None and el.text else None


def _all_text(root, path):
    return [e.text.strip() for e in root.findall(path, NS) if e.text]


def inspect(zip_path: Path) -> dict:
    """Return the product's own metadata, plus a structural inventory of the archive."""
    out: dict = {"ok": False, "error": None, "zip": str(zip_path)}
    try:
        zf = zipfile.ZipFile(zip_path)
    except Exception as exc:                                   # noqa: BLE001
        out["error"] = f"not a readable ZIP: {exc}"
        return out

    with zf:
        names = zf.namelist()
        out["safe_root"] = next(
            (n.split("/")[0] for n in names if n.split("/")[0].endswith(".SAFE")), None
        )
        man = next((n for n in names if n.endswith("manifest.safe")), None)
        out["manifest"] = man
        out["measurement_tiffs"] = sorted(
            n for n in names
            if "/measurement/" in n and n.lower().endswith((".tiff", ".tif"))
        )
        out["annotation_xml"] = sorted(
            n for n in names
            if "/annotation/" in n and n.lower().endswith(".xml") and "calibration" not in n
        )
        out["n_entries"] = len(names)
        out["uncompressed_bytes"] = sum(i.file_size for i in zf.infolist())
        if not man:
            out["error"] = "manifest.safe not found inside the archive"
            return out

        try:
            root = ET.fromstring(zf.read(man))
        except ET.ParseError as exc:
            out["error"] = f"manifest.safe is not parseable XML: {exc}"
            return out

    out["product_type"] = _text(root, ".//s1sarl1:productType")
    out["mode"] = _text(root, ".//s1sarl1:mode") or _text(root, ".//s1sar:mode")
    out["polarisations"] = _all_text(root, ".//s1sarl1:transmitterReceiverPolarisation")
    out["start_time"] = _text(root, ".//safe:startTime")
    out["stop_time"] = _text(root, ".//safe:stopTime")
    out["pass_direction"] = _text(root, ".//s1:pass")
    out["mission"] = _text(root, ".//safe:familyName")
    out["platform_number"] = _text(root, ".//safe:number")

    orbit = _text(root, ".//safe:orbitNumber")
    rel = _text(root, ".//safe:relativeOrbitNumber")
    out["absolute_orbit"] = int(orbit) if orbit and orbit.isdigit() else None
    out["relative_orbit"] = int(rel) if rel and rel.isdigit() else None

    coords = _text(root, ".//gml:coordinates")
    if coords:
        pts = []
        for tok in coords.split():
            parts = re.split(r"[,\s]+", tok)
            if len(parts) >= 2:
                lat, lon = float(parts[0]), float(parts[1])
                pts.append((lon, lat))          # GML gives lat,lon; store lon,lat
        out["footprint_lonlat"] = pts or None
    else:
        out["footprint_lonlat"] = None

    out["acquisition_date"] = out["start_time"][:10] if out["start_time"] else None
    out["ok"] = True
    return out

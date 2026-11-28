"""Shared configuration and geometry helpers for the Task-I pipeline.

CS F425 Deep Learning - Course Project: Flood Prediction using Satellite Imagery.
Task I: Sentinel-1 Before/After flood dataset for three Assam districts (2026).
"""
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _local_path(name: str, env_name: str, default: Path) -> Path:
    """Resolve a machine-local path without hard-coding it in tracked source."""
    if value := os.environ.get(env_name):
        return Path(value).expanduser()
    config_path = PROJECT_ROOT / ".local-paths.json"
    if config_path.exists():
        value = json.loads(config_path.read_text(encoding="utf-8")).get(name)
        if value:
            return Path(value).expanduser()
    return default


PROVIDED = PROJECT_ROOT / "provided_files"
DATA = _local_path("data_root", "DL_PROJECT_DATA_ROOT", PROJECT_ROOT / "data")
ARCHIVE = _local_path("archive_root", "DL_PROJECT_ARCHIVE_ROOT", PROJECT_ROOT / "archive")
AOI_DIR = DATA / "aoi"
RAW_DIR = DATA / "raw"
CATALOGUE_DIR = DATA / "catalogue"
METADATA = PROJECT_ROOT / "metadata"
EVIDENCE = PROJECT_ROOT / "evidence"
SUBMISSION_ROOT = PROJECT_ROOT / "2026_Flood_Project" / "Team_3"
SUBMISSION = SUBMISSION_ROOT / "Assam"

# Copernicus Data Space Ecosystem endpoints (free, public catalogue; auth only for download)
ODATA = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"

# OpenID Connect discovery document for the CDSE Keycloak realm. The token endpoint is
# read from here at runtime so the pipeline keeps working if Copernicus moves the path
# (an identity-service upgrade is scheduled for 22 September 2026). TOKEN_URL below is
# the documented value and is used as the fallback.
#   https://documentation.dataspace.copernicus.eu/APIs/Token.html
OIDC_DISCOVERY = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    ".well-known/openid-configuration"
)
TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)
OIDC_CLIENT_ID = "cdse-public"
DOWNLOAD_TMPL = "https://download.dataspace.copernicus.eu/odata/v1/Products({pid})/$value"

# A descriptive User-Agent; some endpoints behave better with one than with the default.
USER_AGENT = "CSF425-Task1-FloodDataset/1.0 (+course project; python-requests)"


def resolve_token_url(timeout: float = 30.0) -> str:
    """Return the realm's current token endpoint, falling back to the documented URL."""
    try:
        import requests
        r = requests.get(OIDC_DISCOVERY, timeout=timeout,
                         headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        url = r.json().get("token_endpoint")
        if isinstance(url, str) and url.startswith("https://"):
            return url
    except Exception:                                          # noqa: BLE001
        pass
    return TOKEN_URL

# Handout-mandated product specification (Task-I PDF, sections 2 and 5.2)
PRODUCT_TYPE = "IW_GRDH_1S-COG"   # "Sentinel-1 -> C-SAR -> Level-1 GRD COG"
POLARISATION = "VV&VH"            # "Polarisation VV + VH"; product token is 1SDV
BEFORE_TARGET = "2026-05-15"

# ---------------------------------------------------------------------------------
# FINAL SUBMISSION DISTRICTS - one per team member. These, and only these, appear in
# 2026_Flood_Project/.
# ---------------------------------------------------------------------------------
DISTRICTS = {
    "Golaghat": "GOLAGHAT_ASSAM.zip",   # Bibek Nagpal
    "Darrang": "DARRANG_ASSAM.zip",     # Amey Gupta
}

# Districts evaluated during selection and then set aside. Retained ONLY for provenance
# under archive/; never part of the submission. See DECISIONS.md D-006, D-009, D-011.
ARCHIVED_DISTRICTS = {
    "Biswanath": "BISWANATH_ASSAM.zip",
    # Instructor file uses the older spelling MARIGAON; LGD/official spelling is MORIGAON.
    "Morigaon": "MARIGAON_ASSAM.zip",
}

ALL_DISTRICT_ZIPS = {**DISTRICTS, **ARCHIVED_DISTRICTS}


def extract_aoi_zips(dest: Path = AOI_DIR, districts: dict | None = None) -> dict[str, Path]:
    """Extract the instructor ZIPs into data/aoi/ (originals are never modified)."""
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for district, zname in (districts or DISTRICTS).items():
        zpath = PROVIDED / zname
        if not zpath.exists():
            raise FileNotFoundError(f"Missing instructor boundary file: {zpath}")
        target = dest / district
        target.mkdir(exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(target)
        shp = next(target.glob("*.shp"))
        out[district] = shp
    return out


CANDIDATE_GEOJSON = DATA / "candidates" / "assam_districts.geojson"


def load_aoi(district: str):
    """Return the district boundary as a single WGS84 (EPSG:4326) shapely geometry.

    Instructor-supplied shapefiles are authoritative and are used whenever present. For a
    district being *evaluated* as a candidate, where no instructor shapefile exists yet,
    the public Assam district boundary set in data/candidates/ is used instead. That set
    reproduces the instructor's Darrang polygon to within rounding (same bbox, same
    1,583 km2), so it is an adequate proxy for a suitability assessment - but the official
    shapefile must be obtained from the instructors before a district is submitted.
    """
    import geopandas as gpd

    d = AOI_DIR / district
    shps = sorted(d.glob("*.shp")) if d.exists() else []
    if not shps and district in ALL_DISTRICT_ZIPS:
        # extract the instructor ZIP on first use, including for archived districts
        extract_aoi_zips(districts={district: ALL_DISTRICT_ZIPS[district]})
        shps = sorted(d.glob("*.shp"))
    if shps:
        gdf = gpd.read_file(shps[0]).to_crs(4326)
    else:
        if not CANDIDATE_GEOJSON.exists():
            raise FileNotFoundError(
                f"No instructor shapefile for {district} and no candidate boundary set at "
                f"{CANDIDATE_GEOJSON}")
        g = gpd.read_file(CANDIDATE_GEOJSON)
        sel = g[g["district"].str.lower() == district.lower()]
        if sel.empty:
            raise ValueError(f"{district} not found in {CANDIDATE_GEOJSON.name}")
        gdf = sel.to_crs(4326)
    if not gdf.is_valid.all():
        gdf["geometry"] = gdf.geometry.buffer(0)
    return gdf.geometry.union_all()


def bbox_wkt(geom) -> str:
    """Axis-aligned bounding-box WKT, used to pre-filter the OData catalogue query."""
    x0, y0, x1, y1 = geom.bounds
    return (
        f"POLYGON(({x0:.4f} {y0:.4f},{x1:.4f} {y0:.4f},{x1:.4f} {y1:.4f},"
        f"{x0:.4f} {y1:.4f},{x0:.4f} {y0:.4f}))"
    )


def coverage_fraction(aoi, footprints) -> float:
    """Fraction of the district AOI covered by the union of the given footprints."""
    from shapely.geometry import shape
    from shapely.ops import unary_union

    if not footprints:
        return 0.0
    union = unary_union([shape(f) for f in footprints])
    if aoi.area == 0:
        return 0.0
    return float(aoi.intersection(union).area / aoi.area)


def load_selection() -> dict:
    return json.loads((METADATA / "selection.json").read_text(encoding="utf-8"))


def product_path(district: str, phase: str, acq_date: str, status: str = "active"):
    """Where a district's product lives.

    Active districts go in the instructor-mandated submission tree. A district still being
    evaluated is kept out of that tree entirely, under data/candidates/, so the submission
    structure stays pristine until the district is actually approved.
    """
    fn = submission_filename(district, phase, acq_date)
    if status == "candidate":
        return DATA / "candidates" / district / fn
    folder = "Before_2026-05-15" if phase == "before" else "After_Flood"
    return SUBMISSION / district / folder / fn


BEFORE_REFERENCE_DATE = "2026-05-15"


def submission_filename(district: str, phase: str, acq_date: str) -> str:
    """Handout section 8 naming convention, taken literally.

    Before image : DistrictName_Before_2026-05-15   (the reference date, as printed
                   in section 8; the true acquisition date is recorded in the report
                   and in metadata/selection.json, never altered)
    After  image : DistrictName_AfterFlood_YYYY-MM-DD   (the actual acquisition date)
    """
    if phase == "before":
        return f"{district}_Before_{BEFORE_REFERENCE_DATE}.zip"
    return f"{district}_AfterFlood_{acq_date}.zip"

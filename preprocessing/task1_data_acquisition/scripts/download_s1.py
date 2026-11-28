"""Download the six selected Sentinel-1 Level-1 GRD COG products from CDSE.

The Copernicus catalogue is public, but downloading requires a free Copernicus Data
Space Ecosystem account. Credentials are read from the environment (or a local .env
file that is never committed) - this script never prints or stores them.

  set CDSE_USERNAME=you@example.com
  set CDSE_PASSWORD=...

Behaviour:
  * downloads each distinct product ONCE into data/raw/<original_product_name>.zip
  * resumes interrupted transfers with HTTP Range requests
  * refreshes the OAuth token automatically (CDSE tokens expire after ~10 minutes)
  * verifies size and MD5 against the catalogue before accepting a file
  * then links/copies the verified file into the submission tree under the
    handout's naming convention

Usage:  python scripts/download_s1.py [--district Biswanath] [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DOWNLOAD_TMPL, ODATA, OIDC_CLIENT_ID, RAW_DIR, USER_AGENT,
    load_selection, product_path, resolve_token_url,
)

CHUNK = 1 << 20  # 1 MiB


def load_dotenv() -> None:
    env = Path(__file__).resolve().parents[1] / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class AuthError(RuntimeError):
    """Authentication failed; carries Keycloak's own error fields where available."""

    def __init__(self, status: int, error: str = "", description: str = "", raw: str = ""):
        self.status, self.error, self.description, self.raw = status, error, description, raw
        super().__init__(f"HTTP {status} {error} {description}".strip())


class CDSESession:
    """Password-grant OAuth session with automatic refresh.

    The grant and client id are the ones documented by Copernicus at
    https://documentation.dataspace.copernicus.eu/APIs/Token.html - `cdse-public`
    with `grant_type=password`, plus the optional `totp` parameter for accounts that
    have two-factor authentication enabled. The token endpoint is resolved from the
    realm's OpenID Connect discovery document at construction time, so a change to the
    URL layout does not break this script.
    """

    def __init__(self, username: str, password: str, totp: str | None = None):
        self._user, self._pass, self._totp = username, password, totp
        self._token = None
        self._refresh = None
        self._expires = 0.0
        self.http = requests.Session()
        self.http.headers["User-Agent"] = USER_AGENT
        self.token_url = resolve_token_url()

    def set_totp(self, totp: str) -> None:
        self._totp = totp
        self._token = self._refresh = None
        self._expires = 0.0

    def _post(self, data: dict) -> dict:
        try:
            r = self.http.post(self.token_url, data=data, timeout=60)
        except requests.RequestException as exc:
            raise AuthError(0, "unreachable", str(exc)) from exc
        if r.status_code == 200:
            return r.json()
        err = desc = ""
        try:
            js = r.json()
            err, desc = js.get("error", ""), js.get("error_description", "")
        except ValueError:
            pass
        raise AuthError(r.status_code, err, desc, r.text[:400])

    def _fetch(self) -> None:
        if self._refresh:
            try:
                js = self._post({"client_id": OIDC_CLIENT_ID,
                                 "grant_type": "refresh_token",
                                 "refresh_token": self._refresh})
                self._store(js)
                return
            except AuthError:
                self._refresh = None          # refresh expired; fall through to password
        data = {
            "client_id": OIDC_CLIENT_ID,
            "username": self._user,
            "password": self._pass,
            "grant_type": "password",
        }
        if self._totp:
            data["totp"] = self._totp
        self._store(self._post(data))

    def _store(self, js: dict) -> None:
        self._token = js["access_token"]
        self._refresh = js.get("refresh_token") or self._refresh
        self._expires = time.time() + float(js.get("expires_in", 600)) - 60

    @property
    def token(self) -> str:
        if self._token is None or time.time() >= self._expires:
            self._fetch()
        return self._token

    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"}


class Unreachable(RuntimeError):
    """The Copernicus endpoints cannot be reached from this machine or shell."""


def catalogue_record(pid: str) -> dict:
    try:
        r = requests.get(f"{ODATA}({pid})", timeout=60)
    except requests.RequestException as exc:
        raise Unreachable(str(exc)) from exc
    r.raise_for_status()
    return r.json()


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(CHUNK), b""):
            h.update(blk)
    return h.hexdigest()


def download(sess: CDSESession, pid: str, dest: Path, expect_bytes: int) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    url = DOWNLOAD_TMPL.format(pid=pid)
    for attempt in range(1, 9):
        have = part.stat().st_size if part.exists() else 0
        if have >= expect_bytes:
            break
        headers = sess.headers()
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with sess.http.get(url, headers=headers, stream=True, timeout=(30, 300),
                               allow_redirects=True) as r:
                if r.status_code in (401, 403):
                    sess._token = None       # force refresh, then retry
                    continue
                if have and r.status_code == 200:
                    have, mode = 0, "wb"     # server ignored Range: restart cleanly
                else:
                    r.raise_for_status()
                    mode = "ab" if have else "wb"
                done = have
                with part.open(mode) as fh:
                    for blk in r.iter_content(CHUNK):
                        if not blk:
                            continue
                        fh.write(blk)
                        done += len(blk)
                        pct = 100.0 * done / expect_bytes if expect_bytes else 0
                        print(f"\r    {dest.name}: {done/1e9:6.3f} / "
                              f"{expect_bytes/1e9:6.3f} GB ({pct:5.1f}%)",
                              end="", flush=True)
                print()
        except (requests.RequestException, OSError) as exc:
            wait = min(60, 2 ** attempt)
            print(f"\n    transfer interrupted ({exc}); retrying in {wait}s "
                  f"[attempt {attempt}/8]")
            time.sleep(wait)
    if not part.exists() or part.stat().st_size != expect_bytes:
        got = part.stat().st_size if part.exists() else 0
        raise RuntimeError(f"{dest.name}: incomplete download ({got} of {expect_bytes} bytes)")
    part.replace(dest)


def link_or_copy(src: Path, dst: Path) -> str:
    if dst.exists():
        return "already present"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return "hard-linked"
    except OSError:
        shutil.copy2(src, dst)
        return "copied"


def explain_auth_failure(sess: "CDSESession", exc: AuthError) -> int:
    """Turn a Keycloak error into something actionable. Returns 0 if recovered."""
    print(f"\n  Authentication failed: HTTP {exc.status} "
          f"{exc.error or '(no error code)'}")
    if exc.description:
        print(f"  Server said: {exc.description}")

    if exc.status == 0:
        print("\n  The identity server could not be reached at all. Run:")
        print("      python scripts/run_task1.py --diagnose")
        return 5

    if exc.error == "invalid_grant":
        print("\n  Keycloak returns this for BOTH a wrong password and a missing")
        print("  two-factor code, so it cannot tell you which on its own.")
        print("\n  If your Copernicus account has two-factor authentication enabled,")
        print("  the password grant needs the current 6-digit code as well.")
        if sys.stdin.isatty():
            try:
                code = input("\n  Enter your 6-digit 2FA code now, or press Enter to "
                             "skip: ").strip()
            except (EOFError, KeyboardInterrupt):
                code = ""
            if code:
                sess.set_totp(code)
                try:
                    sess.token
                    print("  authenticated with 2FA.")
                    print("\n  Tip: the code expires in ~30s, so for an unattended run")
                    print("  set CDSE_TOTP just before starting, or disable 2FA.")
                    return 0
                except AuthError as exc2:
                    print(f"\n  Still failing: {exc2.error} {exc2.description}")
        print("\n  Otherwise re-check the password in .env. Note that Copernicus has")
        print("  temporarily suspended self-service password reset (25 Aug 2026); if you")
        print("  need a reset, contact help-login@dataspace.copernicus.eu.")
        return 5

    if exc.error in ("invalid_client", "unauthorized_client"):
        print("\n  The client id was rejected. The documented public client is")
        print(f"  '{OIDC_CLIENT_ID}'. If Copernicus has changed it, re-check")
        print("  https://documentation.dataspace.copernicus.eu/APIs/Token.html")
        return 5

    if exc.status in (502, 503, 504):
        print("\n  The identity service is temporarily unavailable. Note that a planned")
        print("  upgrade runs on 22 September 2026, 19:40-21:40 CEST. Try again after it.")
        return 5

    if exc.raw:
        print(f"\n  Raw response: {exc.raw}")
    return 5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", action="append",
                    help="limit to one or more districts (default: all)")
    ap.add_argument("--dry-run", action="store_true",
                    help="show the plan and verify the catalogue without downloading")
    ap.add_argument("--include-deferred", action="store_true",
                    help="also process districts marked deferred in metadata/selection.json")
    args = ap.parse_args()

    sel = load_selection()
    wanted = set(args.district) if args.district else None
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    plan, skipped = [], []
    for d in sel["districts"]:
        if wanted and d["district"] not in wanted:
            continue
        if d.get("status", "active") != "active" and not (wanted or args.include_deferred):
            skipped.append(f"{d['district']} ({d['status']})")
            continue
        for phase in ("before", "after"):
            p = d[phase]
            plan.append((d["district"], phase, p["product_id"], p["product_name"],
                         p["content_length_bytes"], p["acquisition_date"],
                         d.get("status", "active")))

    distinct = {}
    for _, _, pid, name, nbytes, _, _ in plan:
        distinct[pid] = (name, nbytes)
    have, need = {}, {}
    for pid, (name, nbytes) in distinct.items():
        dest = RAW_DIR / f"{name.replace('.SAFE', '')}.zip"
        (have if dest.exists() and dest.stat().st_size == nbytes else need)[pid] = (name, nbytes)
    total_need = sum(b for _, b in need.values())
    print(f"Plan: {len(plan)} dataset slots, {len(distinct)} distinct products.")
    if have:
        print(f"  already on disk and reused : {len(have)} "
              f"({sum(b for _, b in have.values())/1e9:.2f} GB)")
        for name, _ in have.values():
            print(f"      {name}")
    print(f"  to download                : {len(need)} ({total_need/1e9:.2f} GB)")
    for name, _ in need.values():
        print(f"      {name}")
    if skipped:
        print(f"Skipping deferred district(s): {', '.join(skipped)} "
              f"(use --district <name> or --include-deferred to process them)")
    print()

    print("Verifying catalogue records ...")
    checks = {}
    try:
        records = {pid: catalogue_record(pid) for pid in distinct}
    except Unreachable as exc:
        print("\n  Cannot reach catalogue.dataspace.copernicus.eu.")
        print(f"  {exc}")
        print("\n  If you are running inside a sandbox with an egress allowlist, run this")
        print("  script from your own terminal instead. Nothing has been downloaded.")
        return 2
    for pid, (name, nbytes) in distinct.items():
        rec = records[pid]
        ok_name = rec["Name"] == name
        ok_size = rec["ContentLength"] == nbytes
        md5 = {c["Algorithm"]: c["Value"] for c in rec.get("Checksum", [])}.get("MD5")
        checks[pid] = md5
        flag = "OK " if (ok_name and ok_size) else "MISMATCH"
        print(f"  [{flag}] {name}  online={rec.get('Online')}  md5={md5}")
        if not (ok_name and ok_size):
            print("\n  Catalogue record does not match metadata/selection.json. Re-run")
            print("  scripts/build_catalogue.py and review before proceeding.")
            return 3
    if args.dry_run:
        print("\n--dry-run: nothing downloaded.")
        return 0

    load_dotenv()
    user, pw = os.environ.get("CDSE_USERNAME"), os.environ.get("CDSE_PASSWORD")
    if not user or not pw:
        print("\n  No credentials found. Copy .env.example to .env in the project root")
        print("  and fill in your free Copernicus Data Space account, or set the")
        print("  CDSE_USERNAME and CDSE_PASSWORD environment variables.")
        return 4
    sess = CDSESession(user, pw, os.environ.get("CDSE_TOTP") or None)
    print(f"  token endpoint: {sess.token_url}")
    try:
        sess.token
    except AuthError as exc:
        rc = explain_auth_failure(sess, exc)
        if rc:
            return rc
    print("  authenticated.")

    print("\nDownloading ...")
    for pid, (name, nbytes) in distinct.items():
        dest = RAW_DIR / f"{name.replace('.SAFE', '')}.zip"
        if dest.exists() and dest.stat().st_size == nbytes:
            print(f"  [skip] {dest.name} already complete")
        else:
            download(sess, pid, dest, nbytes)
        expect = checks.get(pid)
        if expect:
            print(f"    verifying MD5 ...", end="", flush=True)
            got = md5_of(dest)
            print(" OK" if got == expect else f" FAILED (got {got})")
            if got != expect:
                dest.rename(dest.with_suffix(".zip.corrupt"))
                print(f"\n  Checksum mismatch for {name}; the file has been quarantined")
                print("  as .zip.corrupt. Re-run this script to download it again.")
                return 6

    print("\nPlacing products ...")
    for district, phase, pid, name, nbytes, acq, status in plan:
        src = RAW_DIR / f"{name.replace('.SAFE', '')}.zip"
        dst = product_path(district, phase, acq, status)
        how = link_or_copy(src, dst)
        tag = "   [candidate - deliberately NOT in the submission tree]" if status == "candidate" else ""
        print(f"  {dst}  [{how}]{tag}")

    print("\nDone. Now run:  python scripts/verify_dataset.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

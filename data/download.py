#!/usr/bin/env python
"""Download the public inputs of the demos and verify every file against its SHA-256.

    python data/download.py --list
    python data/download.py pancreas_e15 kidney            # selected datasets
    python data/download.py all                            # everything with a download URL
    python data/download.py --verify-only all              # checksum files already in place
    python data/download.py --verify-only frozen           # the trained latents and cell sets shipped in data/frozen/

Files go to ``<data-dir>/raw/<dataset>/`` (default ``data/raw``). The registry with accessions, URLs,
sizes and checksums is ``data/sources.json``. A downloaded file whose checksum does not match is renamed
to ``<name>.bad`` and reported; nothing is overwritten silently.

Notes
* ``pancreas_e14``: the combined E14.5/E15.5 file is an asset of the GitHub Release ``v1.0.0`` of this
  repository. A URL that contains the ``{OWNER}``/``{REPO}`` placeholders is completed from the
  ``release`` field of ``sources.json``.
* ``frozen``: the trained BMI-scVI latents and the cell sets are part of the repository
  (``data/frozen/``); they are only checked, never downloaded or renamed.
* WOT: the tutorial bundle is a Google Drive archive; with ``gdown`` installed it is fetched,
  checksummed and extracted, otherwise download it manually into ``raw/wot/``. The extracted files are
  checksummed as well.
* Entries without a URL, and files that a host refuses to serve to a script (figshare, for the
  gastrulation file, at times), must be placed manually; the script prints the URL and verifies the file.
* After downloading, build the analysis inputs with ``data/prepare_<dataset>.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REGISTRY = HERE / "sources.json"
PLACEHOLDERS = ("{OWNER}", "{REPO}")
USER_AGENT = "gateway-analysis-download/1.0"


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    """SHA-256 hex digest of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def md5(path: Path, chunk: int = 1 << 24) -> str:
    """MD5 hex digest of a file (the checksum figshare publishes)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify(path: Path, entry: dict) -> bool:
    """True if ``path`` exists and matches the registry entry: size (``bytes``), then SHA-256; an entry
    with only an MD5 is checked against it and the SHA-256 is printed for the registry."""
    if not path.exists():
        return False
    if entry.get("bytes") and path.stat().st_size != entry["bytes"]:
        print(f"  size mismatch: {path.name} ({path.stat().st_size} bytes, expected {entry['bytes']})")
        return False
    if entry.get("sha256"):
        ok = sha256(path) == entry["sha256"]
        if not ok:
            print(f"  SHA-256 mismatch: {path.name}")
        return ok
    if entry.get("md5"):  # registry entry without a SHA-256 yet: check the host's MD5 and report the SHA-256
        ok = md5(path) == entry["md5"]
        print(f"  {'MD5 ok' if ok else 'MD5 mismatch'}: {path.name}; SHA-256 {sha256(path)} (not yet in the registry)")
        return ok
    print(f"  no checksum recorded for {path.name}")
    return False


def fetch(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` through a ``.part`` file, so an interrupted download leaves no ``dest``."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh, length=1 << 22)
    tmp.replace(dest)


def fetch_wot(info: dict, dest_dir: Path) -> None:
    """WOT tutorial bundle: download the Google Drive archive with gdown (if installed), verify it and
    extract the registered files that are not yet in ``dest_dir`` (archive paths are flattened)."""
    arch = info["archive"]
    zpath = dest_dir / arch["name"]
    if not zpath.exists():
        try:
            import gdown
        except ImportError:
            print("  gdown is not installed: download the WOT tutorial archive "
                  f"(Google Drive id {arch['google_drive_id']}) to {zpath} and rerun")
            return
        gdown.download(id=arch["google_drive_id"], output=str(zpath), quiet=False)
    if arch.get("sha256") and not verify(zpath, arch):
        print(f"  {zpath.name} failed verification; delete it and rerun")
        return
    with zipfile.ZipFile(zpath) as zf:
        wanted = {e["name"] for e in info["files"]}
        for m in zf.infolist():
            name = Path(m.filename).name
            if name in wanted and not (dest_dir / name).exists():
                with zf.open(m) as src, open(dest_dir / name, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 22)


def resolve_url(url: str | None, release: dict) -> str | None:
    """Fill the {OWNER}/{REPO} placeholders of a release-asset URL from the registry's ``release`` field.
    Returns None while the release location has not been filled in."""
    if not url:
        return None
    owner, repo = str(release.get("owner", "")), str(release.get("repo", ""))
    if any(t in url for t in PLACEHOLDERS):
        if not owner or not repo or any(t in owner + repo for t in PLACEHOLDERS):
            return None
        url = url.replace("{OWNER}", owner).replace("{REPO}", repo)
    return url


def process(name: str, info: dict, raw: Path, verify_only: bool, release: dict | None = None) -> bool:
    """Download (unless ``verify_only``) and verify the files of one dataset; True if all are present and
    verified. A downloaded file that fails verification is renamed to ``<name>.bad``; with
    ``verify_only`` it is left in place."""
    in_repo = "path" in info  # files shipped with the repository: check only
    dest = ROOT / info["path"] if in_repo else raw / name
    verify_only = verify_only or in_repo
    if not in_repo:
        dest.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] {info.get('accession', '')}")
    if name == "wot" and not verify_only and not all((dest / e["name"]).exists() for e in info["files"]):
        fetch_wot(info, dest)
    all_ok = True
    for e in info["files"]:
        p = dest / e["name"]
        url = resolve_url(e.get("url"), release or {})
        if not p.exists() and not verify_only and e.get("url") and url is None:
            print(f"  {e['name']}: the release location (owner/repo) is not yet filled in sources.json; place the file manually")
        if not p.exists() and not verify_only and url:
            print(f"  downloading {e['name']}")
            try:
                fetch(url, p)
            except Exception as exc:  # network errors, blocked hosts
                print(f"  download failed ({exc}); fetch {url} manually into {dest}")
        if not p.exists():
            print(f"  missing: {e['name']}" + (f"  ({e['note']})" if e.get("note") else ""))
            all_ok = False
            continue
        if verify(p, e):
            print(f"  ok  {e['name']}")
        elif verify_only:
            print(f"  CHECKSUM MISMATCH  {e['name']} (file left in place)")
            all_ok = False
        else:
            bad = p.with_suffix(p.suffix + ".bad")
            p.replace(bad)
            print(f"  checksum mismatch; renamed to {bad.name}")
            all_ok = False
    return all_ok


def main() -> int:
    """Command line: list the registry, or download and verify the named datasets (exit 1 if any file fails)."""
    registry = json.loads(REGISTRY.read_text())
    reg, release = registry["datasets"], registry.get("release", {})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help=f"'all' or any of: {', '.join(reg)}")
    ap.add_argument("--data-dir", default=str(HERE), help="root folder; files go to <data-dir>/raw/<dataset>/ "
                    "(the 'frozen' files are always checked in data/frozen/ of the repository)")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.datasets:
        for k, v in reg.items():
            print(f"{k:14s} {v.get('accession', '')}\n               {v['description']}")
        return 0
    names = list(reg) if a.datasets == ["all"] else a.datasets
    unknown = [n for n in names if n not in reg]
    if unknown:
        print(f"unknown dataset(s): {unknown}")
        return 2
    raw = Path(a.data_dir) / "raw"
    ok = all([process(n, reg[n], raw, a.verify_only, release) for n in names])
    print("all files verified" if ok else "some files are missing or failed verification")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

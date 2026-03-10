from __future__ import annotations

import zipfile
from pathlib import Path

import gdown

from .constants import RAW_BUNDLE_DRIVE_ID, REQUIRED_RAW_FILES


def find_required_raw_files(search_root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for name in REQUIRED_RAW_FILES:
        matches = sorted(search_root.rglob(name))
        if matches:
            found[name] = matches[0]
    return found


def assert_required_raw_files(search_root: Path) -> dict[str, Path]:
    found = find_required_raw_files(search_root)
    missing = [name for name in REQUIRED_RAW_FILES if name not in found]
    if missing:
        raise FileNotFoundError(
            f"Missing required WOT raw files under {search_root}: {missing}"
        )
    return found


def download_raw_bundle(raw_root: Path, force: bool = False) -> Path:
    raw_root.mkdir(parents=True, exist_ok=True)
    extract_root = raw_root / "wot_tutorial_input"
    archive_path = raw_root / "wot_tutorial_input.zip"

    if extract_root.exists() and not force:
        try:
            assert_required_raw_files(extract_root)
            print(f"[download] Reusing extracted raw bundle: {extract_root}")
            return extract_root
        except FileNotFoundError:
            pass

    if force and archive_path.exists():
        archive_path.unlink()

    if not archive_path.exists():
        print("[download] Downloading public WOT tutorial input bundle from Google Drive...")
        url = f"https://drive.google.com/uc?id={RAW_BUNDLE_DRIVE_ID}"
        gdown.download(url=url, output=str(archive_path), quiet=False, fuzzy=True)
    else:
        print(f"[download] Reusing archive: {archive_path}")

    if force and extract_root.exists():
        for path in sorted(extract_root.rglob("*"), reverse=True):
            if path.is_file() or path.is_symlink():
                path.unlink()
            elif path.is_dir():
                path.rmdir()

    extract_root.mkdir(parents=True, exist_ok=True)
    print(f"[download] Extracting {archive_path} -> {extract_root}")
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(extract_root)

    assert_required_raw_files(extract_root)
    return extract_root

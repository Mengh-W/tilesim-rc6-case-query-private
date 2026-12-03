#!/usr/bin/env python3
"""Sync TileSim runtime sources into an msopmodeling checkout.

Only files needed to run TileSim travel with the host application.  Tests,
documents, examples and TileSim's standalone build configuration remain owned
by this repository.

Usage:
    python scripts/maintenance/sync_to_msopmodeling.py \
        --destination /path/to/msopmodeling --dry-run
    python scripts/maintenance/sync_to_msopmodeling.py \
        --destination /path/to/msopmodeling
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_PATHS = ("api", "core", "ops", "tilesim", "third_party/wheels")
LEGACY_PATHS = (
    ".codeartsdoer",
    ".gitignore",
    "MANIFEST.in",
    "README.md",
    "docs",
    "examples",
    "pyproject.toml",
    "pytest.ini",
    "requirements.txt",
    "skills",
    "tests",
    "third_party",
    "UPSTREAM_REVISION",
    "version",
)


def _remove(path: Path, *, dry_run: bool) -> None:
    if not path.exists() and not path.is_symlink():
        return
    print(f"remove {path}")
    if dry_run:
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _copy(source: Path, destination: Path, *, dry_run: bool) -> None:
    print(f"copy   {source.relative_to(SOURCE_ROOT)} -> {destination}")
    if dry_run:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        shutil.copy2(source, destination)


def sync(destination_root: Path, *, dry_run: bool) -> None:
    if not (destination_root / "pyproject.toml").is_file() or not (destination_root / "src").is_dir():
        raise SystemExit(f"{destination_root} is not an msopmodeling checkout")

    destination = destination_root / "src" / "tilesim"
    print(f"TileSim source: {SOURCE_ROOT}")
    print(f"Destination:     {destination}")
    print("Mode:            dry run" if dry_run else "Mode:            apply")

    for relative_path in LEGACY_PATHS:
        _remove(destination / relative_path, dry_run=dry_run)
    for relative_path in RUNTIME_PATHS:
        source = SOURCE_ROOT / relative_path
        if not source.exists():
            raise SystemExit(f"runtime source is missing: {source}")
        _remove(destination / relative_path, dry_run=dry_run)
        _copy(source, destination / relative_path, dry_run=dry_run)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync TileSim runtime sources into msopmodeling.")
    parser.add_argument("--destination", required=True, type=Path, help="msopmodeling repository root")
    parser.add_argument("--dry-run", action="store_true", help="print changes without modifying the destination")
    args = parser.parse_args()
    sync(args.destination.resolve(), dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

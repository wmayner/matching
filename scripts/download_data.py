#!/usr/bin/env python3
"""Download the large data files for the figures.

Small inputs are committed under ``data/``. The large PyPhi structures and
perceptual analyses (tens of GB) are hosted in an external archive (Zenodo/OSF)
and fetched by this script.

Usage:
    python scripts/download_data.py

Set the archive location below (``ARCHIVE_URL`` / ``ARCHIVE_SHA256``); until then
the script exits with instructions.

The archive is a single ``.tar.zst`` (or ``.tar.gz``) that, when extracted at the
repository root, populates:

    data/B1/                              per-state structures & perceptual analyses
    data/B2/                              per-state structures & perceptual analyses
    data/environment__projections.pkl     full perceptual projections (~1.7 GB)

See DATA.md for the full layout and how to regenerate the data.
"""

from __future__ import annotations

import hashlib
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration — fill these in after depositing the archive.
# ---------------------------------------------------------------------------
ARCHIVE_URL = "https://zenodo.org/records/20972063/files/matching-data.tar.zst?download=1"
ARCHIVE_SHA256 = "fbe9d4c07d8a3ae8ba6a4f5b06bf52320c1b9b8ccbdafe917a5e3e549762cd1f"
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent


def _placeholder_unset() -> bool:
    return ARCHIVE_URL.startswith("PLACEHOLDER") or ARCHIVE_SHA256.startswith(
        "PLACEHOLDER"
    )


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _report(block_num: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        return
    done = min(block_num * block_size, total_size)
    pct = 100 * done / total_size
    sys.stdout.write(f"\r  downloading… {pct:5.1f}%  ({done >> 20} / {total_size >> 20} MiB)")
    sys.stdout.flush()


def _open_tar(path):
    """Open a tar archive for streaming extraction (.tar.zst, .tar.gz, …)."""
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == b"\x28\xb5\x2f\xfd":  # zstandard
        import zstandard

        reader = zstandard.ZstdDecompressor().stream_reader(open(path, "rb"))
        return tarfile.open(fileobj=reader, mode="r|")
    return tarfile.open(path, mode="r|*")  # gz / bz2 / xz / uncompressed


def main() -> int:
    if _placeholder_unset():
        print(
            "The data archive location is not configured yet.\n\n"
            "Edit scripts/download_data.py and set ARCHIVE_URL and ARCHIVE_SHA256\n"
            "to the deposited archive (Zenodo/OSF). See DATA.md for what the archive\n"
            "must contain and how to build it from the source analyses.",
            file=sys.stderr,
        )
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "matching-data.tar"
        print(f"Fetching archive from {ARCHIVE_URL}")
        urllib.request.urlretrieve(ARCHIVE_URL, archive, _report)
        print()

        print("Verifying checksum…")
        actual = _sha256(archive)
        if actual != ARCHIVE_SHA256:
            print(
                f"Checksum mismatch!\n  expected {ARCHIVE_SHA256}\n  got      {actual}",
                file=sys.stderr,
            )
            return 2

        print(f"Extracting into {REPO_ROOT}…")
        root = str(REPO_ROOT)
        with _open_tar(archive) as tar:
            for member in tar:
                # Guard against path traversal before extracting each member.
                target = (REPO_ROOT / member.name).resolve()
                if not str(target).startswith(root):
                    print(f"Refusing unsafe path in archive: {member.name}", file=sys.stderr)
                    return 3
                tar.extract(member, REPO_ROOT)

    print("Done. Run the figure notebooks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

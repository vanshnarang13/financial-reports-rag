"""Discover input files, fingerprint them and detect their real type.

The type is detected from the file's magic bytes, not only its extension, so a
mis-named file (e.g. a JPEG saved as .png) is still routed correctly.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Iterator

from ingest.models import SourceFile

log = logging.getLogger(__name__)

SUPPORTED_EXT = {".pdf", ".png", ".jpg", ".jpeg"}

_MAGIC = [
    (b"%PDF", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
]


def sniff_mime(path: Path) -> str | None:
    """Return the MIME type from magic bytes, or None if unsupported."""
    with path.open("rb") as fh:
        head = fh.read(1024)
    for magic, mime in _MAGIC:
        # PDFs may have a few junk bytes before the header
        if (magic == b"%PDF" and magic in head) or head.startswith(magic):
            return mime
    return None


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(*folders: Path) -> Iterator[SourceFile]:
    """Yield every supported file under the given folders (sorted, recursive)."""
    for folder in folders:
        if not folder.exists():
            log.warning("input folder not found: %s", folder)
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            if path.suffix.lower() not in SUPPORTED_EXT:
                log.info("skipping unsupported file: %s", path.name)
                continue
            mime = sniff_mime(path)
            if mime is None:
                log.warning("skipping %s: content does not look like PDF/PNG/JPEG", path.name)
                continue
            yield SourceFile(
                path=path,
                file_name=path.name,
                sha256=sha256_of(path),
                mime_type=mime,
                size_bytes=path.stat().st_size,
            )

"""Tesseract OCR fallback (offline, free).

Used when the vision API is unavailable (no key, quota, repeated errors) and
as an independent cross-check. It returns plain text in reading order plus a
mean word confidence; table structure is NOT preserved, which is why it is the
fallback rather than the primary engine.
"""
from __future__ import annotations

import io
import shutil

from PIL import Image, ImageOps


def available() -> bool:
    return shutil.which("tesseract") is not None


def ocr(image: bytes, lang: str = "eng") -> tuple[str, float]:
    """Return (text, mean_confidence 0..1)."""
    import pytesseract

    img = Image.open(io.BytesIO(image))
    img = ImageOps.grayscale(img)
    # psm 6 = assume a uniform block of text; keeps table rows on one line
    data = pytesseract.image_to_data(img, lang=lang, config="--psm 6", output_type=pytesseract.Output.DICT)
    lines: dict[tuple[int, int, int], list[str]] = {}
    confs = []
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        try:
            c = float(data["conf"][i])
            if c >= 0:
                confs.append(c)
        except (TypeError, ValueError):
            pass
    text = "\n".join(" ".join(ws) for _, ws in sorted(lines.items()))
    return text, (sum(confs) / len(confs) / 100.0) if confs else 0.0

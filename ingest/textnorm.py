"""Text clean-up helpers shared by extraction stages.

Real-world quirks found in the dataset (see README "Challenges"):
* The Rupee sign is mapped to odd glyphs by the reports' fonts: '`' (AGEL FY24/25,
  Waaree), 'C' / 'H' (AGEL FY19–FY23, Waaree FY23), '?' / 'f' (OCR'd deck).
* Units differ by company and year: AGEL FY18–FY20 report in LAKHS, FY21+ in
  CRORES; Waaree in MILLIONS; ReNew in INR/USD MILLIONS. Losing the unit
  would make every number wrong by 100× or more, so it is parsed explicitly.
"""
from __future__ import annotations

import re

_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_WS = re.compile(r"[ \t ]+")
_UNIT_WORD = r"(crores?|lakhs?|lacs?|millions?|billions?|thousands?)"

# Rupee glyph substitutes immediately before a unit phrase or an amount.
_RUPEE_BEFORE_UNIT = re.compile(r"(?<![A-Za-z])[`CHR?f]\s*(?=(?:in|In|IN)\s+" + _UNIT_WORD + r")", re.I)
_RUPEE_BEFORE_AMOUNT = re.compile(r"(?:(?<=\s)|(?<=\())[`CH?f]\s?(?=\d[\d,]*(?:\.\d+)?\s*(?:" + _UNIT_WORD + r"|cr\b|mn\b))", re.I)

_UNIT_PATTERNS = [  # most specific first
    # "(INR and USD amounts in millions"
    re.compile(r"(inr and usd)\s+amounts\s+in\s+" + _UNIT_WORD, re.I),
    # "(₹ in crore)" / "(USD in Million)" / "(Rs. in millions)"
    re.compile(r"\(\s*(₹|rs\.?|inr|usd|us\$)\s*in\s+" + _UNIT_WORD, re.I),
    # "All amounts are in ₹ crore", "Amounts in USD millions", "Amount in ₹ million unless…"
    re.compile(r"(?:amounts?|figures?)\s+(?:are\s+)?in\s+(₹|rs\.?|inr|rupees|usd|us\$)?\s*" + _UNIT_WORD, re.I),
    # "₹ in crore" without brackets / "in ₹ crore"
    re.compile(r"(?:(₹|rs\.?|inr|usd|us\$)\s*in|\bin\s+(?=₹|rs\.?\s|inr\s|usd\s))\s*(?:₹|rs\.?|inr|usd)?\s*" + _UNIT_WORD, re.I),
    # "(in Million)" — currency implicit
    re.compile(r"\(\s*(?:amounts?\s+)?in\s+()" + _UNIT_WORD + r"\s*\)", re.I),
]


def fix_rupee(text: str) -> str:
    """Restore the ₹ sign from the font-mapping artefacts listed above."""
    if not text:
        return text
    text = text.replace("`", "₹")  # backtick is never used as a real character in these reports
    text = _RUPEE_BEFORE_UNIT.sub("₹ ", text)
    text = _RUPEE_BEFORE_AMOUNT.sub("₹ ", text)
    return text


def clean_text(text: str) -> str:
    """Normalise whitespace, de-hyphenate line breaks, fix the Rupee glyph."""
    if not text:
        return ""
    text = text.replace("\r", "")
    text = _CTRL.sub("", text)                    # e.g. \x07 bullets from some fonts
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # hyphenation across lines
    text = _WS.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    return fix_rupee(text.strip())


def one_line(text: str) -> str:
    """Collapse all whitespace (incl. newlines) to single spaces."""
    return _WS.sub(" ", (text or "").replace("\n", " ")).strip()


def _norm_unit_word(word: str) -> str:
    w = word.lower().rstrip("s")
    return {"lac": "lakh"}.get(w, w)


def parse_unit(text: str) -> str | None:
    """Return a normalised unit such as '₹ crore', '₹ lakh', 'USD million',
    'INR/USD million' from a unit statement, or None."""
    if not text:
        return None
    text = fix_rupee(text)
    for pat in _UNIT_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        cur, word = (m.group(1) or ""), m.group(2)
        cur_l = cur.lower()
        if cur_l == "inr and usd":
            currency = "INR/USD"
        elif cur_l in ("usd", "us$"):
            currency = "USD"
        else:
            currency = "₹"  # ₹ / Rs / INR / Rupees / implicit (Indian reports)
        return f"{currency} {_norm_unit_word(word)}"
    return None


NUMBER_RE = re.compile(r"^[(\-–−]?\s*[₹$]?\s*\d[\d,]*(?:\.\d+)?\s*%?\)?$")
DASH_RE = re.compile(r"^[-–—−]$")


def is_number_cell(cell: str) -> bool:
    c = (cell or "").strip()
    return bool(c) and (bool(NUMBER_RE.match(c)) or bool(DASH_RE.match(c)))

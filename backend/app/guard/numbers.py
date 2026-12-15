"""
Answer verification logic (pure functions, used by the Guardrails AI output
validators in validators.py):
 (a) citations: every [S#] must exist in the context; unknown ids are reported;
 (b) numbers: every figure in the answer must appear in the text of a source
     given to the model, or be simple arithmetic on figures that do (a
     difference, sum or % change shown in a comparison), or a source figure
     restated in another scale (14,243 MW → "14.2 GW").
Years, dates, fiscal-year labels, page numbers and small counts are ignored.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

A = re.ASCII  # \w and \b as in JavaScript
NUM = re.compile(r"(?<![\w.])\(?-?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?\)?|(?<![\w.])\(?-?\d+(?:\.\d+)?\)?", A)
CITE = re.compile(r"\[S(\d+)\]")
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
_NON_FIGURES = [
    re.compile(r"\[S\d+\]"),  # citation ids
    re.compile(r"\bFY\s?\d{2,4}(?:-\d{2,4})?\b", re.I | A),  # FY24, FY2023-24
    re.compile(r"\bQ[1-4]\b", re.I | A),
    re.compile(r"\b(?:pp?\.|pages?)\s*\d+(?:\s*[–-]\s*\d+)?", re.I | A),  # p.417
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH},?\s+\d{{4}}\b", re.I | A),
    re.compile(rf"\b{MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b", re.I | A),
    re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", A),  # 31.03.2025
    re.compile(r"\b(19|20)\d{2}\s*[-–]\s*\d{2,4}\b", A),  # 2023-24
]
SCALES = (1e3, 1e2, 1e5, 1e6, 1e7)


def parse_number(raw: str) -> float | None:
    """ "1,13,976.09" → 113976.09; "(4,667.28)" → -4667.28 """
    neg = raw.startswith("(") and raw.endswith(")")
    try:
        n = float(re.sub(r"[(),]", "", raw))
    except ValueError:
        return None
    if not math.isfinite(n):
        return None
    return -n if neg else n


def _strip_non_figures(text: str) -> str:
    for p in _NON_FIGURES:
        text = p.sub(" ", text)
    return text


def numbers_in(text: str) -> list[tuple[str, float]]:
    out = []
    for m in NUM.finditer(_strip_non_figures(text)):
        value = parse_number(m.group(0))
        if value is None:
            continue
        a = abs(value)
        if a.is_integer() and a <= 31:  # counts, days, small ordinals
            continue
        if a.is_integer() and 1900 <= a <= 2100 and "," not in m.group(0):  # years
            continue
        out.append((m.group(0), value))
    return out


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.011, abs(b) * 0.0015)


def cited_ids(answer: str) -> list[str]:
    return list(dict.fromkeys(f"S{m}" for m in CITE.findall(answer)))


def unknown_citations(answer: str, sources: list[dict[str, str]]) -> list[str]:
    known = {s["sid"] for s in sources}
    return [s for s in cited_ids(answer) if s not in known]


@dataclass
class NumberCheck:
    unverified: list[str] = field(default_factory=list)
    checked: int = 0


def check_numbers(answer: str, sources: list[dict[str, str]]) -> NumberCheck:
    # Every figure present in any source (absolute values; signs vary with brackets).
    pool = {abs(v) for s in sources for _, v in numbers_in(s["text"])}
    pool_list = list(pool)

    def scaled(x: float) -> bool:
        return x >= 0.1 and any(p >= 100 and any(abs(x * f - p) / p < 0.006 for f in SCALES) for p in pool_list)

    def in_sources(v: float) -> bool:
        a = abs(v)
        return a in pool or any(_close(a, p) for p in pool_list) or scaled(a)

    nums = numbers_in(answer)
    grounded = [abs(v) for _, v in nums if in_sources(v)]

    def derived(v: float) -> bool:
        x = abs(v)
        for a in grounded:
            for b in grounded:
                if a == b:
                    continue
                if _close(x, abs(a - b)) or _close(x, a + b):
                    return True
                if b != 0:
                    pct = (a - b) / b * 100
                    if abs(x - abs(pct)) < 0.06 or abs(x - math.floor(abs(pct) + 0.5)) < 0.01:
                        return True
                    if abs(x - a / b * 100) < 0.06:
                        return True
                    if abs(x - a / b) < 0.006:  # "1.3x"
                        return True
        return False

    unverified = [raw for raw, v in nums if not in_sources(v) and not derived(v)]
    return NumberCheck(unverified=list(dict.fromkeys(unverified)), checked=len(nums))

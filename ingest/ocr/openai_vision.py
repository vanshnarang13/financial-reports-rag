"""Vision OCR + description with an OpenAI multimodal model.

One call per image returns BOTH:
  * `markdown`    – verbatim transcription; tables as GitHub-markdown tables
                    (structure preserved: rows, columns, headers, units)
  * `description` / `key_facts` – what the visual shows, with figures
                    (charts/infographics have no text layer, so this is what
                    gets embedded and searched)
  * `is_informative` – False for photos/logos/decoration → not indexed

Why a vision LLM rather than Tesseract as the primary OCR (see README):
financial statements are tables; Tesseract returns a flat word stream and
loses columns, whereas the model returns a faithful markdown table, reads
bracketed negatives and units, and can describe charts. Tesseract remains as
an offline fallback (ocr/tesseract.py).

Results are cached on disk by sha256(image bytes + prompt version + model),
so re-runs cost nothing.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

log = logging.getLogger(__name__)

PROMPT_VERSION = "v1"


class QuotaExhausted(RuntimeError):
    """OpenAI account has no credits / quota: stop the run instead of degrading
    every remaining item to the Tesseract fallback."""


def _is_quota_error(e: BaseException) -> bool:
    msg = str(e).lower()
    return "insufficient_quota" in msg or "no credits" in msg or "exceeded your current quota" in msg


def _retryable(e: BaseException) -> bool:
    return not _is_quota_error(e)

SYSTEM_PROMPT = """You are a meticulous OCR and document-analysis engine for financial reports.
You receive an image of a page (or a region of a page) from a company report.

Return ONLY a JSON object with these keys:
{
  "page_type": one of "financial_statement","table","chart","infographic","text","photo","cover","signature_block","blank",
  "title": short title of the content as printed (or "" if none),
  "is_informative": true if it contains business/financial information worth indexing (text, tables, charts, KPIs); false for pure photos, logos, decorative art,
  "unit": the stated unit of amounts if printed (e.g. "₹ crore", "₹ lakh", "₹ million", "USD million"), else null,
  "markdown": a faithful transcription of ALL readable text in natural reading order. Render every table as a GitHub-markdown table that preserves rows, columns and header rows exactly; keep numbers exactly as printed (commas, decimals, brackets for negatives, dashes for nil). Use "## " for headings. Do not summarise inside markdown,
  "description": 1-4 sentences describing what this content shows (for charts: metric, periods, trend and the plotted values),
  "key_facts": up to 12 short factual statements copied from the content, each with its figure, unit and period (e.g. "Revenue from operations FY25: ₹ 11,212 crore"),
  "periods": list of periods/dates mentioned (e.g. "FY25","Q4 FY25","March 31, 2025"),
  "entities": company / segment names mentioned
}

Rules:
- Transcribe; never invent, correct, or infer values that are not visible. If a value is unreadable write "[illegible]".
- The Rupee sign is "₹".
- key_facts must only contain figures that appear in the image.
- If the image has no meaningful content, set is_informative=false and keep markdown short."""


@dataclass
class VisionResult:
    page_type: str = "text"
    title: str = ""
    is_informative: bool = True
    unit: str | None = None
    markdown: str = ""
    description: str = ""
    key_facts: list[str] = field(default_factory=list)
    periods: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    model: str = ""
    cached: bool = False
    usage: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, data: dict, model: str, cached: bool, usage: dict | None = None) -> "VisionResult":
        def _list(v):
            return [str(x) for x in v] if isinstance(v, list) else []
        return cls(
            page_type=str(data.get("page_type") or "text"),
            title=str(data.get("title") or ""),
            is_informative=bool(data.get("is_informative", True)),
            unit=data.get("unit") or None,
            markdown=str(data.get("markdown") or ""),
            description=str(data.get("description") or ""),
            key_facts=_list(data.get("key_facts")),
            periods=_list(data.get("periods")),
            entities=_list(data.get("entities")),
            model=model, cached=cached, usage=usage or {},
        )


class OpenAIVisionOCR:
    """Strategy object: `ocr(png_bytes, context) -> VisionResult`."""

    def __init__(self, api_key: str, model: str, cache_dir: Path, detail: str = "high"):
        self.client = OpenAI(api_key=api_key, timeout=120)
        self.model = model
        self.detail = detail
        self.cache_dir = cache_dir / "vision"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, image: bytes, context: str) -> str:
        h = hashlib.sha256(image)
        h.update(f"{PROMPT_VERSION}|{self.model}|{self.detail}|{context}".encode())
        return h.hexdigest()

    @retry(
        reraise=True,
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        retry=retry_if_exception(_retryable),   # never retry an exhausted quota
    )
    def _call(self, image: bytes, context: str) -> tuple[dict, dict]:
        b64 = base64.b64encode(image).decode()
        kwargs: dict = {}
        if self.model.startswith(("gpt-5", "o")):
            kwargs["reasoning_effort"] = "low"     # reasoning models: no temperature
        else:
            kwargs["temperature"] = 0
        resp = self.client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": f"Context (for orientation only, do not copy): {context}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": self.detail}},
                ]},
            ],
            **kwargs,
        )
        content = resp.choices[0].message.content or "{}"
        usage = {"in": resp.usage.prompt_tokens, "out": resp.usage.completion_tokens} if resp.usage else {}
        return json.loads(content), usage

    def ocr(self, image: bytes, context: str = "", cache_key: str | None = None) -> VisionResult:
        """Full OCR + description. `cache_key` lets identical embedded images that
        appear on many pages share one result (dedupe, cost option A)."""
        key = cache_key or self._key(image, context)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return VisionResult.from_json(json.loads(path.read_text()), self.model, cached=True)
        data, usage = self._call(image, context)
        path.write_text(json.dumps(data, ensure_ascii=False))
        return VisionResult.from_json(data, self.model, cached=False, usage=usage)


TRIAGE_PROMPT = """Classify this image from a company report. Return ONLY JSON:
{"category": one of "photo","logo","decorative","chart","table","infographic","text","diagram","map","signature","blank",
 "informative": true if it carries business or financial information (numbers, KPIs, tables, charts, meaningful text), else false}"""

_TRIAGE_MAX_SIDE = 512


def _shrink(image: bytes) -> bytes:
    import io

    from PIL import Image
    img = Image.open(io.BytesIO(image)).convert("RGB")
    img.thumbnail((_TRIAGE_MAX_SIDE, _TRIAGE_MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def triage(self: OpenAIVisionOCR, image: bytes, cache_key: str | None = None) -> tuple[str, bool]:
    """Cheap pre-check (cost option B): a low-detail call (~85 image tokens)
    decides whether an image deserves full OCR. Cached like `ocr`."""
    small = _shrink(image)
    key = "triage-" + (cache_key or hashlib.sha256(small + PROMPT_VERSION.encode() + self.model.encode()).hexdigest())
    path = self.cache_dir / f"{key}.json"
    if path.exists():
        d = json.loads(path.read_text())
    else:
        kwargs = {"reasoning_effort": "low"} if self.model.startswith(("gpt-5", "o")) else {"temperature": 0}
        resp = self.client.chat.completions.create(
            model=self.model, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": TRIAGE_PROMPT},
                      {"role": "user", "content": [{"type": "image_url", "image_url": {
                          "url": "data:image/jpeg;base64," + base64.b64encode(small).decode(), "detail": "low"}}]}],
            **kwargs,
        )
        d = json.loads(resp.choices[0].message.content or "{}")
        path.write_text(json.dumps(d))
    return str(d.get("category") or "photo"), bool(d.get("informative", False))


OpenAIVisionOCR.triage = triage  # type: ignore[attr-defined]

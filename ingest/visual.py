"""Task 3 stage: OCR scanned pages / image files and describe embedded visuals.

Input : `.cache/extract/<file>.json`   (Task 2)
Output: `.cache/processed/<file>.json` (same schema, enriched)

Jobs per document
  * page job  – pages flagged `needs_ocr` (scanned PDF pages, PNG/JPEG files):
                full-page render → vision OCR → markdown → blocks (+ tables),
                replacing the scanner's low-quality provisional text layer.
  * image job – large embedded images on `mixed` pages (charts, infographics,
                pictures of tables): crop render → vision OCR + description →
                an `image` block placed in the page flow.
Informative renders are uploaded to Supabase Storage (thumbnails in the UI).

PDF rendering is single-threaded (PyMuPDF documents are not thread-safe);
the API calls then run in a thread pool. Vision results are cached by image
hash, so the stage is cheap to re-run. If the vision API fails for an item,
Tesseract is used for that item and the page is marked accordingly.
"""
from __future__ import annotations

import hashlib
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pymupdf
from PIL import Image

from ingest import layout, tables
from ingest.config import REPO_ROOT
from ingest.models import Block, DocExtraction, PageContent, VisualData
from ingest.ocr import tesseract
from ingest.ocr.mdparse import markdown_to_blocks
from ingest.ocr.openai_vision import OpenAIVisionOCR, QuotaExhausted, VisionResult, _is_quota_error
from ingest.textnorm import clean_text, parse_unit

log = logging.getLogger(__name__)
PROCESSED = REPO_ROOT / ".cache" / "processed"
MAX_SIDE = 2000          # px; larger images are downscaled before OCR
PAGE_DPI = 150


@dataclass
class Job:
    kind: str            # page | image
    page: PageContent
    png: bytes
    name: str            # storage object name
    bbox: list[float] | None = None
    dedupe_key: str | None = None   # hash of the embedded image (same picture on many pages)
    is_true_scan: bool = False      # scanner OCR layer present → skip triage, always full OCR
    result: VisualData | None = None
    error: str | None = None
    triaged_out: bool = False


def _to_png(data: bytes) -> bytes:
    img = Image.open(io.BytesIO(data))
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _render(page: pymupdf.Page, clip: pymupdf.Rect | None = None) -> bytes:
    dpi = PAGE_DPI
    if clip is not None and min(clip.width, clip.height) < 200:
        dpi = 220            # small crops need more pixels for legible digits
    pix = page.get_pixmap(dpi=dpi, clip=clip)
    return _to_png(pix.tobytes("png"))


def _build_jobs(ex: DocExtraction, skip_images: bool) -> list[Job]:
    jobs: list[Job] = []
    if ex.source.mime_type != "application/pdf":
        page = ex.pages[0]
        jobs.append(Job("page", page, _to_png(ex.source.path.read_bytes()), "image.png"))
        return jobs
    doc = pymupdf.open(ex.source.path)
    for pc in ex.pages:
        if pc.ocr_engine:                      # already processed
            continue
        page = doc[pc.page_number - 1]
        if pc.needs_ocr and pc.kind != "blank":
            true_scan = "provisional_ocr_layer_text" in pc.warnings and pc.char_count < 50
            true_scan = true_scan or (sum(len(b.text) for b in pc.blocks) > 300)
            jobs.append(Job("page", pc, _render(page), f"p{pc.page_number}.png", is_true_scan=true_scan))
        elif pc.kind == "mixed" and not skip_images:
            for k, img in enumerate(pc.images):
                if img.coverage >= 0.85:       # background behind real text
                    continue
                try:   # hash of the embedded image bytes → dedupe identical pictures (option A)
                    raw = doc.extract_image(img.xref)["image"]
                    key = "img-" + hashlib.sha256(raw).hexdigest()
                except Exception:  # noqa: BLE001
                    key = None
                clip = pymupdf.Rect(img.bbox)
                jobs.append(Job("image", pc, _render(page, clip), f"p{pc.page_number}_img{k}.png",
                                bbox=img.bbox, dedupe_key=key))
    return jobs


def _visual_from(r: VisionResult) -> VisualData:
    return VisualData(
        kind=r.page_type, title=clean_text(r.title), description=clean_text(r.description),
        key_facts=[clean_text(f) for f in r.key_facts], periods=r.periods, entities=r.entities,
        is_informative=r.is_informative, markdown=r.markdown,
        unit=parse_unit(f"(in {r.unit})" if r.unit and " in " not in r.unit.lower() else (r.unit or "")) or None,
        engine="openai-vision", model=r.model,
    )


def _run_job(job: Job, vision: OpenAIVisionOCR | None, context: str) -> Job:
    try:
        if vision is None:
            raise RuntimeError("vision disabled")
        if not job.is_true_scan:
            # option B: cheap low-detail triage; photos/logos/decoration skip full OCR
            category, informative = vision.triage(job.png, cache_key=job.dedupe_key)
            if not informative:
                job.result = VisualData(kind=category, is_informative=False, engine="openai-vision-triage",
                                        model=vision.model)
                job.triaged_out = True
                return job
        # dedupe key ignores page context so a repeated picture is described once
        ctx = context.rsplit(", page", 1)[0] if job.dedupe_key else context
        job.result = _visual_from(vision.ocr(job.png, ctx, cache_key=job.dedupe_key))
    except Exception as e:  # noqa: BLE001 — fall back to Tesseract for this item
        if _is_quota_error(e):
            raise QuotaExhausted(str(e)[:200]) from e   # abort: fix billing, then re-run (cache keeps progress)
        job.error = f"{type(e).__name__}: {e}"[:300]
        if tesseract.available():
            text, conf = tesseract.ocr(job.png)
            job.result = VisualData(kind="text", markdown=text, engine="tesseract",
                                    confidence=round(conf, 3), is_informative=len(text.strip()) > 40)
    return job


def _apply_page(job: Job, ex: DocExtraction) -> None:
    pc, vd = job.page, job.result
    if vd is None:
        pc.warnings.append(f"ocr_failed: {job.error}")
        return
    pc.page_visual = vd
    pc.ocr_engine = vd.engine
    if job.triaged_out:          # photo/cover page: nothing to OCR, keep any native text
        return
    pc.ocr_confidence = vd.confidence
    pc.unit = vd.unit or pc.unit
    title = vd.title or None
    pc.blocks = markdown_to_blocks(vd.markdown, pc.page_number, pc.unit, title)
    if vd.kind in ("chart", "infographic") and vd.description:
        pc.blocks.append(Block(type="image", text=vd.title or vd.description[:80], image=vd))
    consolidated = tables.detect_consolidated(f"{title or ''} {vd.markdown[:600]}")
    page_statement = tables.detect_statement(title or "")
    for b in pc.blocks:
        if b.table:
            t = b.table
            t.statement_type = t.statement_type or tables.detect_statement(t.caption or "", strict=True) or page_statement
            t.is_consolidated = tables.detect_consolidated(t.caption or "")
            if t.is_consolidated is None:
                t.is_consolidated = consolidated if consolidated is not None else (False if t.statement_type else None)
            t.unit = t.unit or pc.unit
            t.markdown = tables.to_markdown(t.headers, t.rows, t.caption, t.unit)
    pc.warnings = [w for w in pc.warnings if w != "provisional_ocr_layer_text"]
    if job.error:
        pc.warnings.append(f"vision_failed_used_tesseract: {job.error}")


def _apply_image(job: Job) -> None:
    pc, vd = job.page, job.result
    if vd is None:
        pc.warnings.append(f"image_ocr_failed: {job.error}")
        return
    vd.bbox = job.bbox
    vd.unit = vd.unit or pc.unit
    blk = Block(type="image", text=vd.title or vd.description[:80], bbox=job.bbox, image=vd)
    pc.blocks = layout.insert_tables(pc.blocks, [blk])   # positions any block by its bbox


def process(ex: DocExtraction, vision: OpenAIVisionOCR | None, storage=None,
            workers: int = 8, skip_images: bool = False) -> tuple[DocExtraction, dict]:
    """Run OCR/description jobs for one document; returns (document, stats)."""
    jobs = _build_jobs(ex, skip_images)
    ctx = f"{ex.meta.company or ''} {ex.meta.fiscal_year or ''} report, file {ex.source.file_name}"
    # leaders first (one per distinct image), then duplicates → they hit the cache
    seen: set[str] = set()
    leaders, followers = [], []
    for j in jobs:
        if j.dedupe_key and j.dedupe_key in seen:
            followers.append(j)
        else:
            leaders.append(j)
            if j.dedupe_key:
                seen.add(j.dedupe_key)
    done: list[Job] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in (leaders, followers):
            done += list(pool.map(lambda j: _run_job(j, vision, f"{ctx}, page {j.page.page_number}"), batch))

    for job in done:
        if job.kind == "page":
            _apply_page(job, ex)
        else:
            _apply_image(job)

    # uploads (informative renders only)
    uploads = [j for j in done if j.result and j.result.is_informative]
    if storage is not None and uploads:
        def _up(j: Job):
            try:
                url = storage.upload(storage.object_path(ex.meta.company_slug, ex.source.file_name, j.name),
                                     j.png, "image/png")
                j.result.storage_url = url
                if j.kind == "page":
                    j.page.storage_url = url
            except Exception as e:  # noqa: BLE001 — a missing thumbnail must not fail ingestion
                j.page.warnings.append(f"upload_failed: {e}"[:200])
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_up, uploads))

    # documents with no text layer (images, image-only PDFs) only get metadata now
    if ex.meta.company is None or ex.meta.fiscal_year is None:
        from ingest.enrich import enrich
        ocr_text = "\n".join(b.text if b.type != "table" else (b.table.markdown if b.table else "")
                              for pc in ex.pages[:5] for b in pc.blocks)
        new = enrich(ex.source.file_name, ocr_text, ex.meta.page_count)
        keep_kind = ex.meta.doc_kind if ex.source.mime_type == "application/pdf" else None
        ex.meta = new.model_copy(update={"doc_kind": keep_kind or new.doc_kind, "page_count": ex.meta.page_count})

    for pc in ex.pages:   # mark everything as processed
        if pc.needs_ocr and not pc.ocr_engine and pc.kind != "blank":
            pc.warnings.append("ocr_not_run")
    stats = {
        "page_jobs": sum(j.kind == "page" for j in done),
        "image_jobs": sum(j.kind == "image" for j in done),
        "informative_images": sum(1 for j in done if j.kind == "image" and j.result and j.result.is_informative),
        "triaged_out": sum(1 for j in done if j.triaged_out),
        "tesseract_fallbacks": sum(1 for j in done if j.result and j.result.engine == "tesseract"),
        "failed": sum(1 for j in done if j.result is None),
        "uploaded": sum(1 for j in uploads if j.result.storage_url),
        "ocr_tables": sum(1 for j in done if j.kind == "page" for b in j.page.blocks if b.type == "table"),
    }
    return ex, stats

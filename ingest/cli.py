"""Ingestion command line.

    python -m ingest.cli extract                 # all files in Assessment_Data
    python -m ingest.cli extract --only agel_FY24.pdf --force
    python -m ingest.cli extract --workers 4

Stages (later tasks add: ocr, describe, chunk, embed, store).
Extraction results are cached per file in `.cache/extract/<file>.json`,
keyed by the file's sha256, so re-runs only process new/changed files.
A summary is written to `extraction_report.json`.
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from ingest.config import REPO_ROOT
from ingest.loader import load
from ingest.models import DocExtraction, SourceFile

console = Console()
CACHE = REPO_ROOT / ".cache" / "extract"


def _cache_path(src: SourceFile) -> Path:
    return CACHE / f"{src.file_name}.json"


def load_cached(src: SourceFile) -> DocExtraction | None:
    p = _cache_path(src)
    if p.exists():
        ex = DocExtraction.model_validate_json(p.read_text())
        if ex.source.sha256 == src.sha256:
            return ex
    return None


def _run_one(src: SourceFile) -> tuple[str, str | None]:
    """Worker: extract one file and write its cache JSON. Returns (file, error)."""
    from ingest.extract import extract  # imported in the worker process
    try:
        ex = extract(src)
        CACHE.mkdir(parents=True, exist_ok=True)
        _cache_path(src).write_text(ex.model_dump_json())
        return src.file_name, None
    except Exception as e:  # noqa: BLE001 — record and continue with other files
        return src.file_name, f"{type(e).__name__}: {e}"


def summarize(ex: DocExtraction) -> dict:
    kinds = collections.Counter(p.kind for p in ex.pages)
    tbls = [b.table for p in ex.pages for b in p.blocks if b.type == "table" and b.table]
    heads = sum(1 for p in ex.pages for b in p.blocks if b.type == "heading")
    stmts = collections.Counter(
        f"{'cons' if t.is_consolidated else 'stand' if t.is_consolidated is False else '?'}:{t.statement_type}"
        for t in tbls if t.statement_type)
    units = collections.Counter(p.unit for p in ex.pages if p.unit)
    parts = collections.Counter(p.part for p in ex.pages if p.part)
    return {
        "file": ex.source.file_name, "company": ex.meta.company, "fiscal_year": ex.meta.fiscal_year,
        "period": ex.meta.period, "doc_kind": ex.meta.doc_kind, "pages": len(ex.pages),
        "page_kinds": dict(kinds), "needs_ocr_pages": [p.page_number for p in ex.pages if p.needs_ocr],
        "mixed_image_pages": sum(1 for p in ex.pages if p.kind == "mixed"),
        "headings": heads, "tables": len(tbls),
        "multi_page_tables": sum(1 for t in tbls if t.page_end > t.page_start),
        "statement_tables": dict(stmts), "units": dict(units.most_common(3)),
        "parts": dict(parts.most_common()), "chars": sum(p.char_count for p in ex.pages),
        "seconds": ex.seconds, "errors": [e[:200] for e in ex.errors],
    }


def cmd_extract(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.WARNING, handlers=[RichHandler(console=console, show_path=False)])
    folders = [REPO_ROOT / f for f in args.input]
    sources = [s for s in load(*folders) if not args.only or s.file_name in args.only]
    todo = [s for s in sources if args.force or load_cached(s) is None]
    console.print(f"{len(sources)} files found, {len(sources) - len(todo)} cached, {len(todo)} to extract")

    failures: dict[str, str] = {}
    # largest first → better load balancing across workers
    todo.sort(key=lambda s: s.size_bytes, reverse=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_one, s): s for s in todo}
        for fut in as_completed(futures):
            name, err = fut.result()
            if err:
                failures[name] = err
                console.print(f"[red]✘ {name}: {err}[/red]")
            else:
                console.print(f"[green]✔[/green] {name}")

    report = []
    for s in sources:
        ex = load_cached(s)
        report.append(summarize(ex) if ex else {"file": s.file_name, "error": failures.get(s.file_name, "missing")})
    (REPO_ROOT / "extraction_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    t = Table(title="Extraction summary")
    for col in ["file", "company", "FY", "kind", "pages", "text/mixed/scan/blank", "tables (multi-pg)", "statements", "unit", "s"]:
        t.add_column(col)
    for r in report:
        if "error" in r:
            t.add_row(r["file"], f"[red]{r['error']}[/red]", *[""] * 8)
            continue
        k = r["page_kinds"]
        t.add_row(r["file"], (r["company"] or "?")[:26], r["fiscal_year"] or "?", r["doc_kind"] or "?",
                  str(r["pages"]),
                  f"{k.get('text', 0)}/{k.get('mixed', 0)}/{k.get('scanned', 0) + k.get('image', 0)}/{k.get('blank', 0)}",
                  f"{r['tables']} ({r['multi_page_tables']})", str(sum(r["statement_tables"].values())),
                  next(iter(r["units"]), "-"), str(r["seconds"]))
    console.print(t)
    return 1 if failures else 0


def cmd_ocr(args: argparse.Namespace) -> int:
    """Task 3: vision OCR for scanned pages / images + descriptions of embedded visuals."""
    import time

    from ingest.config import load_settings
    from ingest.ocr.openai_vision import OpenAIVisionOCR, QuotaExhausted
    from ingest.storage import Storage
    from ingest.visual import PROCESSED, process

    logging.basicConfig(level=logging.WARNING, handlers=[RichHandler(console=console, show_path=False)])
    s = load_settings()
    vision = None if args.tesseract_only else OpenAIVisionOCR(s.openai_api_key, s.ocr_model, s.cache_dir)
    storage = None if args.no_upload else Storage(s)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    folders = [REPO_ROOT / f for f in args.input]
    sources = [x for x in load(*folders) if not args.only or x.file_name in args.only]
    rows, failures = [], 0
    for src in sources:
        out = PROCESSED / f"{src.file_name}.json"
        if out.exists() and not args.force:
            prev = DocExtraction.model_validate_json(out.read_text())
            if prev.source.sha256 == src.sha256:
                console.print(f"[dim]cached {src.file_name}[/dim]")
                continue
        ex = load_cached(src)
        if ex is None:
            console.print(f"[red]✘ {src.file_name}: run `extract` first[/red]")
            failures += 1
            continue
        t0 = time.time()
        try:
            ex, st = process(ex, vision, storage, workers=args.workers, skip_images=args.skip_images)
        except QuotaExhausted as e:
            console.print(f"[bold red]✘ OpenAI quota exhausted while processing {src.file_name}: {e}[/bold red]\n"
                          "  Add credits, then re-run the same command — finished items are cached.")
            failures += 1
            break
        out.write_text(ex.model_dump_json())
        st["file"], st["seconds"] = src.file_name, round(time.time() - t0, 1)
        rows.append(st)
        console.print(f"[green]✔[/green] {src.file_name}: {st}")
    report_path = REPO_ROOT / "ocr_report.json"
    old = json.loads(report_path.read_text()) if report_path.exists() else []
    merged = {r["file"]: r for r in old} | {r["file"]: r for r in rows}
    report_path.write_text(json.dumps(list(merged.values()), indent=2))
    return 1 if failures else 0


def cmd_index(args: argparse.Namespace) -> int:
    """Task 4: parent-child chunking → descriptions → embeddings → Supabase."""
    import time

    import psycopg

    from ingest.chunk import build_children, build_parents
    from ingest.config import load_settings
    from ingest.describe import Describer
    from ingest.embed import Embedder
    from ingest.ocr.openai_vision import QuotaExhausted
    from ingest.storage import Storage
    from ingest.store import store_document
    from ingest.visual import PROCESSED

    logging.basicConfig(level=logging.WARNING, handlers=[RichHandler(console=console, show_path=False)])
    s = load_settings()
    describer = Describer(s.openai_api_key, s.describe_model, s.cache_dir)
    embedder = Embedder(s.openai_api_key, s.embed_model, s.embed_dim, s.cache_dir)
    storage = None if args.no_upload else Storage(s)
    folders = [REPO_ROOT / f for f in args.input]
    sources = [x for x in load(*folders) if not args.only or x.file_name in args.only]

    indexed = {}
    if not args.dry_run:
        with psycopg.connect(s.db_url) as conn:
            indexed = dict(conn.execute("select file_name, file_hash from documents where status='done'").fetchall())

    rows, failures = [], 0
    for src in sources:
        if not args.force and indexed.get(src.file_name) == src.sha256:
            console.print(f"[dim]already indexed {src.file_name}[/dim]")
            continue
        path = PROCESSED / f"{src.file_name}.json"
        if not path.exists():
            console.print(f"[red]✘ {src.file_name}: run `extract` and `ocr` first[/red]")
            failures += 1
            continue
        t0 = time.time()
        try:
            ex = DocExtraction.model_validate_json(path.read_text())
            parents = build_parents(ex)
            build_children(ex, parents)
            parents, summary = describer.run(ex, parents)
            children = [c for p in parents for c in p.children]
            embedder.embed_children(children)
            url = None
            if storage is not None:
                url = storage.upload(storage.object_path(ex.meta.company_slug, src.file_name, src.file_name),
                                     src.path.read_bytes(), src.mime_type)
            res = {"parents": len(parents), "chunks": len(children)}
            if not args.dry_run:
                res = store_document(s.db_url, ex, parents, summary, url)
            kinds = collections.Counter(c.content_type for c in children)
            gpt = sum(1 for p in parents if p.kind == "table" and (p.description or {}).get("source") == "gpt")
            row = {"file": src.file_name, **res, "child_types": dict(kinds), "gpt_table_descriptions": gpt,
                   "facts_dropped": sum((p.description or {}).get("facts_dropped", 0) or 0 for p in parents),
                   "seconds": round(time.time() - t0, 1)}
            rows.append(row)
            console.print(f"[green]✔[/green] {src.file_name}: parents={res['parents']} chunks={res['chunks']} "
                          f"gpt_desc={gpt} ({row['seconds']}s)")
        except QuotaExhausted as e:
            console.print(f"[bold red]✘ OpenAI quota exhausted at {src.file_name}: {e}[/bold red]\n"
                          "  Add credits and re-run; finished documents and cached calls are kept.")
            failures += 1
            break
        except Exception as e:  # noqa: BLE001 — record and continue with the next document
            console.print(f"[red]✘ {src.file_name}: {type(e).__name__}: {e}[/red]")
            failures += 1
    console.print(f"GPT description calls: {describer.calls} · embedding tokens: {embedder.tokens:,}")
    rp = REPO_ROOT / "index_report.json"
    old = json.loads(rp.read_text()) if rp.exists() else []
    merged = {r["file"]: r for r in old} | {r["file"]: r for r in rows}
    rp.write_text(json.dumps(list(merged.values()), indent=2))
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="ingest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="classify pages, extract text/sections/tables")
    e.add_argument("--input", nargs="+", default=["Assessment_Data"])
    e.add_argument("--only", nargs="*", help="file names to process")
    e.add_argument("--force", action="store_true", help="ignore cache")
    e.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    e.set_defaults(func=cmd_extract)
    o = sub.add_parser("ocr", help="vision OCR scanned pages/images + describe embedded visuals")
    o.add_argument("--input", nargs="+", default=["Assessment_Data"])
    o.add_argument("--only", nargs="*", help="file names to process")
    o.add_argument("--force", action="store_true", help="re-process even if output exists")
    o.add_argument("--workers", type=int, default=8, help="parallel API calls")
    o.add_argument("--skip-images", action="store_true", help="only OCR scanned pages / image files")
    o.add_argument("--no-upload", action="store_true", help="do not upload renders to Supabase Storage")
    o.add_argument("--tesseract-only", action="store_true", help="offline mode: Tesseract instead of vision")
    o.set_defaults(func=cmd_ocr)
    i = sub.add_parser("index", help="chunk (parent-child) → describe → embed → store in Supabase")
    i.add_argument("--input", nargs="+", default=["Assessment_Data"])
    i.add_argument("--only", nargs="*", help="file names to process")
    i.add_argument("--force", action="store_true", help="re-index even if the same file hash is stored")
    i.add_argument("--dry-run", action="store_true", help="no database writes")
    i.add_argument("--no-upload", action="store_true", help="do not upload source files to Storage")
    i.set_defaults(func=cmd_index)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

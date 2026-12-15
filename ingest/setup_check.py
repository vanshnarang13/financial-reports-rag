"""Verify external services and (optionally) apply DB migrations.

    python -m ingest.setup_check            # check keys + connectivity
    python -m ingest.setup_check --migrate  # also run db/migrations/*.sql in order

Checks: OpenAI embeddings (dimension), Postgres connection + pgvector,
Supabase Storage bucket, Tesseract binary.
"""
from __future__ import annotations

import argparse
import shutil
import sys

from rich.console import Console

from ingest.config import REPO_ROOT, load_settings

console = Console()


def ok(msg: str) -> None:
    console.print(f"[green]✔[/green] {msg}")


def fail(msg: str) -> None:
    console.print(f"[red]✘[/red] {msg}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--migrate", action="store_true", help="apply db/migrations/*.sql")
    args = parser.parse_args()

    try:
        s = load_settings()
    except RuntimeError as e:
        fail(str(e))
        return 1
    errors = 0

    # --- OpenAI -------------------------------------------------------------
    try:
        from openai import OpenAI

        emb = OpenAI(api_key=s.openai_api_key).embeddings.create(model=s.embed_model, input="ping")
        dim = len(emb.data[0].embedding)
        if dim != s.embed_dim:
            raise RuntimeError(f"embedding dim {dim} != {s.embed_dim}")
        ok(f"OpenAI embeddings ({s.embed_model}, dim={dim})")
    except Exception as e:  # noqa: BLE001 — report any failure clearly
        fail(f"OpenAI: {e}")
        errors += 1

    # --- Postgres / pgvector (+ migrations) ----------------------------------
    try:
        import psycopg

        with psycopg.connect(s.db_url, autocommit=True, connect_timeout=10) as conn:
            if args.migrate:
                for sql_file in sorted((REPO_ROOT / "db" / "migrations").glob("*.sql")):
                    conn.execute(sql_file.read_text())
                    ok(f"applied {sql_file.name}")
            ver = conn.execute("select extversion from pg_extension where extname='vector'").fetchone()
            ok(f"Postgres connected, pgvector={ver[0] if ver else 'NOT INSTALLED'}")
            tables = [r[0] for r in conn.execute(
                "select table_name from information_schema.tables where table_schema='public'"
            ).fetchall()]
            missing = {"documents", "pages", "parents", "chunks"} - set(tables)
            (fail if missing else ok)(f"tables missing: {sorted(missing)}" if missing else "schema present")
            errors += bool(missing)
    except Exception as e:  # noqa: BLE001
        fail(f"Postgres: {e}")
        errors += 1

    # --- Supabase Storage ---------------------------------------------------
    try:
        from supabase import create_client

        buckets = [b.name for b in create_client(s.supabase_url, s.supabase_service_key).storage.list_buckets()]
        if s.storage_bucket in buckets:
            ok(f"Storage bucket '{s.storage_bucket}'")
        else:
            fail(f"Storage bucket '{s.storage_bucket}' not found (run with --migrate)")
            errors += 1
    except Exception as e:  # noqa: BLE001
        fail(f"Supabase Storage: {e}")
        errors += 1

    # --- Tesseract (fallback OCR) -------------------------------------------
    if shutil.which("tesseract"):
        ok("Tesseract binary found")
    else:
        fail("Tesseract not found (brew install tesseract) — fallback OCR disabled")

    console.print("[bold green]All good.[/bold green]" if not errors else f"[bold red]{errors} problem(s).[/bold red]")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

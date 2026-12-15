"""Write one document (document → pages → parents → chunks) to Supabase Postgres.

* One transaction per document: delete the previous version (ON DELETE
  CASCADE removes its pages/parents/chunks), then insert the new one, so a
  re-run is idempotent and a failure leaves the old version intact.
* Parents are inserted with RETURNING id (needed to link children);
  chunks are bulk-loaded with COPY (Supabase best practice for bulk data).
* Uses the direct Postgres connection (service credentials, local only).
"""
from __future__ import annotations

import json

import psycopg
from pgvector.psycopg import register_vector

from ingest.chunk import Parent, ntok
from ingest.models import DocExtraction


def _vec_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def store_document(db_url: str, ex: DocExtraction, parents: list[Parent], summary: str,
                   storage_url: str | None = None) -> dict:
    m, src = ex.meta, ex.source
    n_chunks = 0
    with psycopg.connect(db_url, connect_timeout=20) as conn:
        register_vector(conn)
        with conn.transaction():
            conn.execute("delete from documents where file_name = %s", (src.file_name,))
            doc_id = conn.execute(
                """insert into documents (file_name, file_hash, mime_type, company, company_slug, fiscal_year,
                                          period, doc_kind, page_count, summary, storage_url, status)
                   values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'done') returning id""",
                (src.file_name, src.sha256, src.mime_type, m.company, m.company_slug, m.fiscal_year,
                 m.period, m.doc_kind, m.page_count, summary or None, storage_url),
            ).fetchone()[0]

            with conn.cursor() as cur:
                cur.executemany(
                    """insert into pages (document_id, page_number, extraction, ocr_engine, ocr_confidence,
                                          char_count, has_tables) values (%s,%s,%s,%s,%s,%s,%s)""",
                    [(doc_id, pc.page_number,
                      "ocr" if pc.ocr_engine else ("blank" if pc.kind == "blank" else
                                                   "mixed" if pc.kind == "mixed" else "text"),
                      pc.ocr_engine, pc.ocr_confidence, pc.char_count,
                      any(b.type == "table" for b in pc.blocks)) for pc in ex.pages],
                )

            parent_ids: list[int] = []
            with conn.cursor() as cur:
                for p in parents:
                    t = p.table
                    d = p.description or {}
                    cur.execute(
                        """insert into parents (document_id, kind, heading_path, title, page_start, page_end, content,
                                                token_count, caption, unit, statement_type, is_consolidated, data,
                                                description, desc_model, facts_verified, facts_dropped,
                                                is_informative, storage_url, bbox)
                           values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) returning id""",
                        (doc_id, p.kind, p.heading_path or None, p.title, p.page_start, p.page_end, p.content,
                         ntok(p.content), t.caption if t else None, p.unit, p.statement_type, p.is_consolidated,
                         json.dumps({"headers": t.headers, "rows": t.rows}) if t else
                         (json.dumps(p.image) if p.image else None),
                         json.dumps(d) if d else None, d.get("model"), d.get("facts_verified"),
                         d.get("facts_dropped"), True, p.storage_url,
                         t.bbox if t else None),
                    )
                    parent_ids.append(cur.fetchone()[0])

            with conn.cursor() as cur:
                with cur.copy(
                    """copy chunks (document_id, parent_id, file_name, company_slug, fiscal_year, page_start,
                                    page_end, chunk_index, content, content_type, document_type, section,
                                    statement_type, is_consolidated, unit, token_count, embedding)
                       from stdin"""
                ) as copy:
                    idx = 0
                    for p, pid in zip(parents, parent_ids):
                        section = " > ".join(p.heading_path[-3:]) if p.heading_path else (p.title or None)
                        for c in p.children:
                            if c.embedding is None:
                                continue
                            copy.write_row((doc_id, pid, src.file_name, m.company_slug, m.fiscal_year,
                                            c.page_start, c.page_end, idx, c.content, c.content_type,
                                            c.document_type, section, p.statement_type, p.is_consolidated,
                                            p.unit, c.token_count, _vec_literal(c.embedding)))
                            idx += 1
                    n_chunks = idx
    return {"document_id": str(doc_id), "parents": len(parents), "chunks": n_chunks}

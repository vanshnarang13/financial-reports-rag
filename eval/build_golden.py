"""
Build the golden retrieval dataset (eval/golden.jsonl).

Two parts:
1. RAGAS-generated questions. A stratified, seeded sample of *parents* (the
   units the chatbot reads: statement tables, other numeric tables, narrative
   sections, OCR'd scanned pages, chart/image descriptions) is given to RAGAS'
   TestsetGenerator as pre-chunked documents. RAGAS builds its knowledge graph
   and writes single-hop questions + reference answers. Each sample's
   reference_contexts are mapped back to the parent id they came from, which is
   what the ID-based RAGAS retrieval metrics compare against.
2. Curated questions (eval/curated.yaml): the assignment's sample-question
   analogues and failure cases found in Tasks 5–6, hand-verified against the PDFs.
   Their reference ids = parents in the named files whose text contains the
   answer value (a fact often appears in several places, e.g. statement + notes).

Usage:  python eval/build_golden.py --size 40 [--sample 48] [--seed 7]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import warnings
from pathlib import Path

import psycopg
import yaml

from ingest.config import load_settings

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
MAX_CHARS = 5000  # per passage given to RAGAS (keeps generation cost bounded)

STRATA = [
    # (name, how many, SQL where-clause on parents p / documents d)
    ("statement_table", 12, "p.kind = 'table' and p.statement_type is not null"),
    ("numeric_table", 8, "p.kind = 'table' and p.statement_type is null and p.description->>'source' = 'gpt'"),
    ("section", 18, "p.kind = 'section' and p.token_count between 200 and 1600"),
    ("ocr_page", 5, "d.file_name = 'agel_Q4-FY25.pdf' and exists (select 1 from pages g where g.document_id = d.id and g.page_number = p.page_start and g.extraction <> 'text')"),
    ("image", 5, "p.kind = 'image' and coalesce(p.is_informative, true) and length(p.content) > 300"),
]


def sample_parents(db_url: str, per_stratum_scale: float, seed: int) -> list[dict]:
    """Seeded sample per stratum, spread across documents (one company/year can't dominate)."""
    rows: list[dict] = []
    with psycopg.connect(db_url) as c:
        c.execute("select setseed(%s)", (seed / 1000,))
        for name, n, where in STRATA:
            k = max(1, round(n * per_stratum_scale))
            q = f"""
              select * from (
                select distinct on (d.file_name) p.id, d.file_name, d.company, d.fiscal_year, d.period,
                       p.page_start, p.page_end, p.kind, coalesce(p.title, p.caption) as title, p.unit, p.content
                from parents p join documents d on d.id = p.document_id
                where {where} and length(p.content) > 400
                order by d.file_name, random()
              ) per_doc order by random() limit %s"""
            got = c.execute(q, (k,)).fetchall()
            # top up from the same stratum if there are fewer documents than k
            if len(got) < k:
                extra = c.execute(
                    f"""select p.id, d.file_name, d.company, d.fiscal_year, d.period, p.page_start, p.page_end, p.kind,
                               coalesce(p.title, p.caption), p.unit, p.content
                        from parents p join documents d on d.id = p.document_id
                        where {where} and length(p.content) > 400 and p.id <> all(%s)
                        order by random() limit %s""",
                    ([g[0] for g in got], k - len(got)),
                ).fetchall()
                got += extra
            cols = ["id", "file_name", "company", "fiscal_year", "period", "page_start", "page_end", "kind", "title", "unit", "content"]
            rows += [dict(zip(cols, g), stratum=name) for g in got]
    return rows


def as_passage(r: dict) -> str:
    period = r["fiscal_year"] if r["period"] in (None, "FY") else f"{r['period']} {r['fiscal_year']}"
    head = f"{r['company']} · {period} · {r['file_name']} p.{r['page_start']}"
    if r["title"]:
        head += f" · {r['title'][:120]}"
    if r["unit"]:
        head += f" · amounts in {r['unit']}"
    return f"{head}\n{r['content'][:MAX_CHARS]}"


def ragas_questions(parents: list[dict], size: int) -> list[dict]:
    from langchain_core.documents import Document
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.run_config import RunConfig
    from ragas.testset import TestsetGenerator
    from ragas.testset.synthesizers.single_hop.specific import SingleHopSpecificQuerySynthesizer
    from ragas.llms import LangchainLLMWrapper

    s = load_settings()
    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0, api_key=s.openai_api_key)
    emb = OpenAIEmbeddings(model=s.embed_model, api_key=s.openai_api_key)
    gen = TestsetGenerator.from_langchain(
        llm,
        emb,
        llm_context=(
            "Questions are asked by an equity analyst to a chatbot over many annual reports of several Indian renewable-energy "
            "companies (Adani Green Energy, ReNew Energy Global, Waaree Energies) across many fiscal years. Every question MUST "
            "name the company and the fiscal year or period, and ask for one specific fact, figure or explanation that the "
            "passage states. Do not ask about page numbers, file names or the passage itself."
        ),
    )
    docs = [Document(page_content=as_passage(p), metadata={"parent_id": p["id"]}) for p in parents]
    synth = SingleHopSpecificQuerySynthesizer(llm=LangchainLLMWrapper(llm))
    ts = gen.generate_with_chunks(
        docs,
        testset_size=size,
        query_distribution=[(synth, 1.0)],
        run_config=RunConfig(max_workers=8, timeout=180),
        raise_exceptions=False,
    )
    by_text = {as_passage(p): p for p in parents}
    out = []
    for i, smp in enumerate(ts.samples):
        e = smp.eval_sample
        ids = []
        for ctx in e.reference_contexts or []:
            p = by_text.get(ctx) or next((q for t, q in by_text.items() if ctx.strip() and (ctx.strip()[:300] in t or t[:300] in ctx)), None)
            if p:
                ids.append(p["id"])
        if not ids:
            continue
        src = next(p for p in parents if p["id"] == ids[0])
        out.append(
            {
                "id": f"ragas-{i + 1:03d}",
                "source": "ragas",
                "stratum": src["stratum"],
                "question": e.user_input,
                "reference": e.reference,
                "reference_context_ids": sorted(set(ids)),
                "file_name": src["file_name"],
                "page": src["page_start"],
                "synthesizer": smp.synthesizer_name,
            }
        )
    return out


def curated(db_url: str) -> list[dict]:
    items = yaml.safe_load((ROOT / "curated.yaml").read_text())
    out = []
    with psycopg.connect(db_url) as c:
        for it in items:
            ids: set[int] = set()
            for needle in it["answer_contains"]:
                ids |= {
                    r[0]
                    for r in c.execute(
                        """select p.id from parents p join documents d on d.id = p.document_id
                           where d.file_name = any(%s) and p.kind <> 'document' and p.content like %s""",
                        (it["files"], f"%{needle}%"),
                    )
                }
            if it.get("doc_summary"):
                ids |= {r[0] for r in c.execute(
                    "select p.id from parents p join documents d on d.id = p.document_id where d.file_name = any(%s) and p.kind = 'document'",
                    (it["files"],))}
            out.append(
                {
                    "id": it["id"],
                    "source": "curated",
                    "stratum": it.get("stratum", "curated"),
                    "question": it["question"],
                    "reference": it["reference"],
                    "reference_context_ids": sorted(ids),
                    "file_name": it["files"][0] if it["files"] else None,
                    "page": None,
                    "answerable": it.get("answerable", True),
                }
            )
    return out


COMPANY = re.compile(r"adani|agel|renew|waa?ree|mundra", re.I)
PERIOD = re.compile(r"\bFY\s?\d{2,4}|\b(19|20)\d{2}\b|\bQ[1-4]\b", re.I)


def specificity(question: str) -> str:
    """'specific' = names a company AND a period. Synthetic questions without
    both ("what happened to the 300 MW project?") have many valid answers in a
    14-report corpus, so a single reference id under-scores retrieval; they are
    reported separately instead of being dropped."""
    return "specific" if COMPANY.search(question) and PERIOD.search(question) else "underspecified"


FIGURE = re.compile(r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+\.\d+")


def expand_references(db_url: str, rows: list[dict]) -> None:
    """A figure is often printed in several places (the year's statement, the next
    year's comparative column, a note). RAGAS cites only the passage it generated
    from, so retrieving another valid page would count as a miss. Add every parent
    of the same company that contains ALL figures of the reference answer (at least
    one figure needed; narrative answers keep their single source)."""
    with psycopg.connect(db_url) as c:
        for r in rows:
            if r["source"] != "ragas":
                continue
            figs = list(dict.fromkeys(FIGURE.findall(r.get("reference") or "")))[:4]
            figs = [f for f in figs if len(f.replace(",", "").replace(".", "")) >= 4]  # short values (EPS 0.46) match too many pages
            if not figs:
                continue
            slug = c.execute("select company_slug from documents where file_name = %s", (r["file_name"],)).fetchone()[0]
            where = " and ".join(["p.content like %s"] * len(figs))
            ids = {x[0] for x in c.execute(
                f"select p.id from parents p join documents d on d.id = p.document_id where d.company_slug = %s and p.kind <> 'document' and {where}",
                (slug, *[f"%{f}%" for f in figs]))}
            r["reference_context_ids"] = sorted(set(r["reference_context_ids"]) | ids)
            r["expanded_by"] = figs


def run_in_one_loop(fn, *args):
    """RAGAS starts a new asyncio loop per transform stage, but LangChain's async
    OpenAI client stays bound to the first loop ("Event loop is closed"). Running
    everything inside one outer loop (RAGAS then reuses it via nest_asyncio) fixes it."""
    import asyncio

    async def _runner():
        return fn(*args)

    return asyncio.run(_runner())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=40, help="RAGAS questions to generate")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplier on the per-stratum sample sizes")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "golden.jsonl"))
    ap.add_argument("--reuse", action="store_true", help="reuse eval/.ragas_questions.jsonl, only rebuild the curated part")
    a = ap.parse_args()
    s = load_settings()
    parents = sample_parents(s.db_url, a.scale, a.seed)
    print(f"sampled {len(parents)} parents:", {k: sum(p['stratum'] == k for p in parents) for k, *_ in STRATA})
    cache = ROOT / ".ragas_questions.jsonl"  # paid generation is saved before anything else can fail
    if a.size > 0 and not a.reuse:
        rows = run_in_one_loop(ragas_questions, parents, a.size)
        cache.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    else:
        rows = [json.loads(l) for l in cache.read_text().splitlines()] if cache.exists() else []
    print(f"RAGAS questions with mapped reference ids: {len(rows)}")
    expand_references(s.db_url, rows)
    for r in rows:
        r["specificity"] = specificity(r["question"])
    rows += curated(s.db_url)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows → {a.out}")


if __name__ == "__main__":
    main()

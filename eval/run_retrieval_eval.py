"""
Retrieval evaluation on the golden set (eval/golden.jsonl).

For each answerable question the real pipeline is called through the local,
eval-only endpoint POST /api/eval/retrieve (router + hybrid search + parent
grouping + optional Cohere rerank). The question is routed once and the plan is
cached (eval/.plans.json), so every configuration is compared on identical
sub-queries and router randomness does not leak into the comparison.

Metrics
  RAGAS  IDBasedContextPrecision  share of retrieved parents that are reference parents
  RAGAS  IDBasedContextRecall     share of reference parents that were retrieved
  hit@k                           at least one reference parent in the context (k = maxParents)
  MRR                             1 / rank of the first reference parent
  latency                         retrieval time (route time excluded; plans are cached)
Guardrail rows (answerable: false) are scored on routing: out_of_scope or no sub-queries = pass.

Usage:
  python eval/run_retrieval_eval.py --configs baseline cohere [--limit 10] [--endpoint http://localhost:3000]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import httpx

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
PLANS = ROOT / ".plans.json"

CONFIGS: dict[str, dict] = {
    "baseline": {"rerank": False},  # hybrid search order, 8 parents
    "cohere": {"rerank": True, "poolSize": 20},  # Cohere rerank of 20 candidates → 8
    "cohere_pool30": {"rerank": True, "poolSize": 30, "matchCount": 32},
    "cohere_k6": {"rerank": True, "poolSize": 20, "maxParents": 6},
    "cohere_min01": {"rerank": True, "poolSize": 20, "minRerankScore": 0.1},
    # v2 (after the fallback fix): which text to embed
    "v2_query": {"rerank": False, "embedWith": "query"},
    "v2_question": {"rerank": False, "embedWith": "question"},
    "v2_both": {"rerank": False, "embedWith": "both"},
    "v2_question_cohere": {"rerank": True, "embedWith": "question", "poolSize": 20},
    "v2_both_cohere": {"rerank": True, "embedWith": "both", "poolSize": 20},
    # Query-rewriting ablations (no rerank): which part of the router matters?
    "raw_query": {"rerank": False, "_plan": "raw_query"},  # filters + decomposition kept, search text = user's question
    "no_filters": {"rerank": False, "_plan": "no_filters"},  # rewritten search text kept, metadata filters removed
    "no_rewrite": {"rerank": False, "_plan": "no_rewrite"},  # plain RAG: user's question, no filters, no decomposition
}


def transform_plan(plan: dict, question: str, how: str | None) -> dict:
    """Ablations of the router's output, applied to the cached plan."""
    if not how:
        return plan
    sqs = [dict(s) for s in plan["subQueries"]]
    if how == "raw_query":
        for s in sqs:
            # keep comparisons' per-side split, but use the user's own words for the search text
            s["query"] = question if len(sqs) == 1 else f"{question} ({', '.join(s['fiscalYears'] or s['companies'] or [])})"
    elif how == "no_filters":
        for s in sqs:
            s.update(companies=None, fiscalYears=None, fileName=None, statementTypes=None, consolidated=None)
    elif how == "no_rewrite":
        sqs = [{"query": question, "companies": None, "fiscalYears": None, "fileName": None, "statementTypes": None, "consolidated": None}]
    return {**plan, "standaloneQuestion": question, "subQueries": sqs}


def call(client: httpx.Client, endpoint: str, body: dict, need_rerank: bool) -> dict:
    """POST with retries; when a rerank was requested but did not happen (e.g. the
    free Cohere key's per-minute limit), wait and retry so results aren't silently mixed."""
    for attempt in range(6):
        r = client.post(f"{endpoint}/api/eval/retrieve", json=body, timeout=90)
        if r.status_code == 404:
            sys.exit("Eval API disabled: set ENABLE_EVAL_API=1 in web/.env.local and restart the dev server.")
        r.raise_for_status()
        d = r.json()
        if not need_rerank or d["reranked"] or len(d["evidence"]) <= 1 or d["candidates"] <= 1:
            return d
        time.sleep(8 * (attempt + 1))
    raise RuntimeError(f"rerank did not run after retries for: {body['question'][:60]}")


def score_ragas(samples: list[dict]) -> list[dict]:
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    ds = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=s["question"],
                retrieved_context_ids=[str(i) for i in s["retrieved"]] or ["none"],
                reference_context_ids=[str(i) for i in s["reference"]],
            )
            for s in samples
        ]
    )
    res = evaluate(ds, metrics=[IDBasedContextPrecision(), IDBasedContextRecall()], show_progress=False)
    return res.to_pandas().to_dict("records")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["baseline", "cohere"], choices=list(CONFIGS))
    ap.add_argument("--golden", default=str(ROOT / "golden.jsonl"))
    ap.add_argument("--endpoint", default="http://localhost:3000")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0.0, help="seconds between calls (free-tier rate limits)")
    a = ap.parse_args()

    rows = [json.loads(l) for l in Path(a.golden).read_text().splitlines() if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    answerable = [r for r in rows if r.get("answerable", True) and r["reference_context_ids"]]
    guards = [r for r in rows if not r.get("answerable", True)]
    plans: dict = json.loads(PLANS.read_text()) if PLANS.exists() else {}

    client = httpx.Client()
    # 1) Route each question once (cached across runs).
    for r in answerable + guards:
        if r["question"] not in plans:
            d = call(client, a.endpoint, {"question": r["question"], "options": {"rerank": False}}, False)
            plans[r["question"]] = d["plan"]
            PLANS.write_text(json.dumps(plans, indent=1, ensure_ascii=False))

    guard_pass = [
        r["id"] for r in guards
        if plans[r["question"]]["intent"] in ("out_of_scope", "chitchat") or not plans[r["question"]]["subQueries"]
    ]

    report = {"run_at": datetime.now().isoformat(timespec="seconds"), "golden": a.golden, "n_answerable": len(answerable),
              "guardrails": {"passed": len(guard_pass), "total": len(guards)}, "configs": {}}
    for name in a.configs:
        opts = CONFIGS[name]
        per = []
        for r in answerable:
            plan = plans[r["question"]]
            if not plan["subQueries"]:  # router refused an answerable question
                per.append({**r, "retrieved": [], "ms": 0})
                continue
            body_opts = {k: v for k, v in opts.items() if not k.startswith("_")}
            plan = transform_plan(plan, r["question"], opts.get("_plan"))
            d = call(client, a.endpoint, {"question": r["question"], "plan": plan, "options": body_opts}, opts.get("rerank", False))
            per.append({**r, "retrieved": [e["parentId"] for e in d["evidence"]], "ms": d["retrieve_ms"]})
            if a.pause:
                time.sleep(a.pause)
        samples = [{"question": p["question"], "retrieved": p["retrieved"], "reference": p["reference_context_ids"]} for p in per]
        rag = score_ragas(samples)
        for p, m in zip(per, rag):
            ref = set(p["reference_context_ids"])
            p["precision"] = m["id_based_context_precision"]
            p["recall"] = m["id_based_context_recall"]
            p["hit"] = int(any(i in ref for i in p["retrieved"]))
            p["rr"] = next((1 / (k + 1) for k, i in enumerate(p["retrieved"]) if i in ref), 0.0)

        def agg(ps: list[dict]) -> dict:
            prec = [p["precision"] for p in ps if p["precision"] == p["precision"]]  # drop NaN (nothing retrieved)
            return {
                "n": len(ps),
                "context_precision": round(statistics.mean(prec), 3) if prec else 0.0,
                "context_recall": round(statistics.mean(p["recall"] for p in ps), 3),
                "hit_rate": round(statistics.mean(p["hit"] for p in ps), 3),
                "mrr": round(statistics.mean(p["rr"] for p in ps), 3),
                "avg_parents": round(statistics.mean(len(p["retrieved"]) for p in ps), 1),
            }

        by_stratum = defaultdict(list)
        for p in per:
            by_stratum[f"{p['source']}:{p['stratum']}"].append(p)
            by_stratum[f"group:{p['source']}-{p.get('specificity', 'specific')}"].append(p)
        ms = sorted(p["ms"] for p in per if p["ms"])
        report["configs"][name] = {
            "options": opts,
            "overall": agg(per),
            "latency_ms": {"mean": round(statistics.mean(ms)), "p95": ms[int(0.95 * (len(ms) - 1))]} if ms else {},
            "by_stratum": {k: agg(v) for k, v in sorted(by_stratum.items())},
            "misses": [{"id": p["id"], "question": p["question"], "retrieved": p["retrieved"], "reference": p["reference_context_ids"]} for p in per if not p["hit"]],
        }
        o = report["configs"][name]["overall"]
        spec = [p for p in per if p.get("specificity", "specific") == "specific"]
        report["configs"][name]["specific_only"] = agg(spec)
        so = report["configs"][name]["specific_only"]
        print(f"{name:14} [specific n={so['n']}] P={so['context_precision']:.3f} R={so['context_recall']:.3f} hit={so['hit_rate']:.3f} MRR={so['mrr']:.3f}")
        print(f"{name:14} [all n={o['n']}]      P={o['context_precision']:.3f} R={o['context_recall']:.3f} hit={o['hit_rate']:.3f} "
              f"MRR={o['mrr']:.3f} parents={o['avg_parents']} latency={report['configs'][name]['latency_ms']}")

    out = ROOT / "results" / f"retrieval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"guardrails: {len(guard_pass)}/{len(guards)} refused · report → {out}")


if __name__ == "__main__":
    main()

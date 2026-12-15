"""
Why are ID-based precision/recall low? Decomposes each question's retrieval:

Precision side — for each retrieved parent that is NOT a reference id:
  answer-bearing : contains a figure of the reference answer (a valid source the
                   reference list missed → metric artifact)
  same-doc       : from the same report as a reference parent (on-topic neighbour:
                   other notes/sections of the right report)
  same-company   : right company, other year's report
  off-target     : another company's report
Plus the precision CEILING = min(|refs|, |retrieved|) / |retrieved|: with 1 reference
and 6 parents sent, even perfect retrieval scores 0.17.

Recall side:
  full    : all references retrieved
  partial : ≥1 reference retrieved but not all (often several equivalent copies of a
            figure; one is enough to answer)
  miss    : no reference retrieved (a real retrieval failure)

Usage: python eval/analyze_retrieval.py [--config baseline] [--endpoint http://localhost:3000]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import httpx
import psycopg

from eval.run_retrieval_eval import CONFIGS, PLANS, ROOT, call
from ingest.config import load_settings

FIG = re.compile(r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+\.\d+")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline", choices=list(CONFIGS))
    ap.add_argument("--endpoint", default="http://localhost:3000")
    ap.add_argument("--pause", type=float, default=0.0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in (ROOT / "golden.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("answerable", True) and r["reference_context_ids"]]
    plans = json.loads(PLANS.read_text())
    client = httpx.Client()
    s = load_settings()
    opts = CONFIGS[a.config]

    per = []
    with psycopg.connect(s.db_url) as db:
        meta = {}  # parent id -> (file, company, content)

        def load(ids):
            need = [i for i in ids if i not in meta]
            if need:
                for pid, f, co, content in db.execute(
                    "select p.id, d.file_name, d.company_slug, p.content from parents p join documents d on d.id = p.document_id where p.id = any(%s)",
                    (need,),
                ):
                    meta[pid] = (f, co, content or "")

        for r in rows:
            plan = plans.get(r["question"])
            if not plan or not plan["subQueries"]:
                per.append({"r": r, "ret": [], "kinds": Counter()})
                continue
            d = call(client, a.endpoint, {"question": r["question"], "plan": plan, "options": opts}, opts.get("rerank", False))
            ret = [e["parentId"] for e in d["evidence"]]
            refs = set(r["reference_context_ids"])
            load(ret + list(refs))
            ref_files = {meta[i][0] for i in refs if i in meta}
            ref_cos = {meta[i][1] for i in refs if i in meta}
            figs = [f for f in FIG.findall(r.get("reference") or "") if len(re.sub(r"\D", "", f)) >= 4]
            kinds = Counter()
            for pid in ret:
                if pid in refs:
                    kinds["reference"] += 1
                    continue
                f, co, content = meta.get(pid, ("?", "?", ""))
                if figs and any(x in content for x in figs):
                    kinds["answer-bearing"] += 1
                elif f in ref_files:
                    kinds["same-doc"] += 1
                elif co in ref_cos:
                    kinds["same-company"] += 1
                else:
                    kinds["off-target"] += 1
            per.append({"r": r, "ret": ret, "kinds": kinds})
            if a.pause:
                import time

                time.sleep(a.pause)

    def report(name, ps):
        n = len(ps)
        prec = [p["kinds"]["reference"] / len(p["ret"]) for p in ps if p["ret"]]
        ceil = [min(len(p["r"]["reference_context_ids"]), len(p["ret"])) / len(p["ret"]) for p in ps if p["ret"]]
        rec_state = Counter(
            "miss" if not p["kinds"]["reference"]
            else "full" if p["kinds"]["reference"] >= len(p["r"]["reference_context_ids"])
            else "partial"
            for p in ps
        )
        tot = Counter()
        for p in ps:
            tot.update(p["kinds"])
        slots = sum(tot.values())
        print(f"\n== {name} (n={n}) ==")
        print(f"precision: measured {statistics.mean(prec):.3f} | ceiling {statistics.mean(ceil):.3f} "
              f"(avg refs {statistics.mean(len(p['r']['reference_context_ids']) for p in ps):.1f}, avg retrieved {statistics.mean(len(p['ret']) for p in ps):.1f})")
        print("retrieved slots: " + ", ".join(f"{k} {v} ({v / slots:.0%})" for k, v in tot.most_common()))
        print("recall: " + ", ".join(f"{k} {v} ({v / n:.0%})" for k, v in rec_state.most_common()))
        partial = [p for p in ps if 0 < p["kinds"]["reference"] < len(p["r"]["reference_context_ids"])]
        if partial:
            print(f"  partial-recall questions have {statistics.mean(len(p['r']['reference_context_ids']) for p in partial):.1f} refs on average "
                  f"and retrieved {statistics.mean(p['kinds']['reference'] for p in partial):.1f} of them")
        return {"n": n, "precision": statistics.mean(prec), "ceiling": statistics.mean(ceil), "slots": dict(tot), "recall_states": dict(rec_state)}

    spec = [p for p in per if p["r"].get("specificity", "specific") == "specific"]
    out = {"config": a.config, "specific": report("specific questions", spec), "all": report("all answerable", per)}
    out["misses"] = [
        {"id": p["r"]["id"], "q": p["r"]["question"], "slots": dict(p["kinds"])}
        for p in spec if not p["kinds"]["reference"]
    ]
    print("\nreal misses (specific):")
    for m in out["misses"]:
        print(f"  {m['id']}: {m['q'][:100]}  → {m['slots']}")
    (ROOT / "results" / f"analysis_{a.config}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

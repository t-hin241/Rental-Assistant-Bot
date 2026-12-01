"""Retrieval evaluation (Stage 6, step 6): Recall@3/5, MRR, RAM, latency.

    python -m eval.retrieval_eval --fixtures data/fixtures/recorded \
        --models e5-small-int8 e5-small e5-base-int8 e5-base bge-m3

Chunks are rendered from the policy templates with the policy values of the
fixture set (or the website with CATALOG_PROVIDER=go_api). Questions:
eval/retrieval/questions.jsonl, each with one or more acceptable sections.
Each model runs in its own process so RAM numbers do not mix.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from services.retrieval.chunks import Bm25Index, render_chunks
from services.retrieval.documents import collect_facts, load_templates
from shared.config import REPO_ROOT
from shared.webee.provider import FixtureCatalogProvider

QUESTIONS = REPO_ROOT / "eval" / "retrieval" / "questions.jsonl"
REPORTS = REPO_ROOT / "eval" / "reports"


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def metrics(ranked_keys: list[list[str]], questions: list[dict]) -> dict:
    r3 = r5 = mrr = 0.0
    for keys, q in zip(ranked_keys, questions, strict=True):
        relevant = set(q["relevant"])
        hit = next((i for i, k in enumerate(keys, 1) if k in relevant), None)
        r3 += hit is not None and hit <= 3
        r5 += hit is not None and hit <= 5
        mrr += 1 / hit if hit else 0
    n = len(questions)
    return {"recall@3": round(r3 / n, 3), "recall@5": round(r5 / n, 3), "mrr": round(mrr / n, 3)}


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run_one(model: str, fixtures: Path) -> list[dict]:
    from services.retrieval.embedding import CANDIDATES, OnnxEmbedder
    from services.retrieval.hybrid import HybridPolicySearch, VectorPolicySearch

    chunks = render_chunks(load_templates(), collect_facts(FixtureCatalogProvider(fixtures)))
    keys = [f"{c.doc}#{c.section}" for c in chunks]
    questions = load_questions()
    rows = []
    before = rss_mb()
    if model == "bm25":
        engines = {"bm25": Bm25Index(chunks)}
        load_s = 0.0
    else:
        t0 = time.perf_counter()
        emb = OnnxEmbedder(CANDIDATES[model])
        vector = VectorPolicySearch(chunks, emb)
        load_s = time.perf_counter() - t0
        engines = {f"{model}": vector, f"{model}+bm25": HybridPolicySearch(chunks, emb)}
        engines[f"{model}+bm25"].vector = vector  # reuse the embedded corpus
    ram = rss_mb() - before
    for name, engine in engines.items():
        lat, ranked = [], []
        for q in questions:
            t0 = time.perf_counter()
            order = engine.ranked(q["q"])
            lat.append((time.perf_counter() - t0) * 1000)
            ranked.append([keys[i] for i, _ in order[:10]])
        lat.sort()
        rows.append(
            {
                "config": name,
                **metrics(ranked, questions),
                "query_ms_p50": round(statistics.median(lat), 1),
                "query_ms_p95": round(lat[int(len(lat) * 0.95)], 1),
                "model_ram_mb": round(ram),
                "load_s": round(load_s, 1),
                "questions": len(questions),
                "chunks": len(chunks),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fixtures", type=Path, default=REPO_ROOT / "data" / "fixtures" / "recorded")
    p.add_argument("--models", nargs="+", default=["e5-small-int8", "e5-small", "e5-base-int8"])
    p.add_argument("--one", default=None, help=argparse.SUPPRESS)  # child process mode
    args = p.parse_args(argv)
    if args.one:
        print(json.dumps(run_one(args.one, args.fixtures)))
        return 0
    rows: list[dict] = []
    for model in ["bm25", *args.models]:
        out = subprocess.run(  # noqa: S603 - fixed interpreter and module
            [
                sys.executable,
                "-m",
                "eval.retrieval_eval",
                "--one",
                model,
                "--fixtures",
                str(args.fixtures),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode != 0:
            rows.append({"config": model, "error": out.stderr.strip().splitlines()[-1][:200]})
            continue
        rows += json.loads(out.stdout.strip().splitlines()[-1])
        print(rows[-1], flush=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"retrieval_{stamp}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    cols = [
        "config",
        "recall@3",
        "recall@5",
        "mrr",
        "query_ms_p50",
        "query_ms_p95",
        "model_ram_mb",
        "load_s",
    ]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, r.get("error", ""))) for c in cols) + " |")
    (REPORTS / f"retrieval_{stamp}.md").write_text(
        f"# Retrieval eval {stamp}\n\nCPU, {rows[0].get('questions')} questions, "
        f"{rows[0].get('chunks')} chunks, fixtures `{args.fixtures}`.\n\n"
        + "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

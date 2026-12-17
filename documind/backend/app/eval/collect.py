"""
Phase 1 of generation evaluation. Runs in the MAIN app venv (has langgraph and the real
graph). Runs every golden question through the REAL compiled agent graph against the eval
index and writes plain JSON (no LangChain objects). Phase 2 (score.py) adds the LLM-judged
RAGAS metrics in a separate venv.

Per question it records, with no LLM judge involved:
  correct_refusal / false_refusal   did the system decline exactly when it should?
  key_fact_coverage                 are the facts the reference requires in the answer?
  citation_valid                    do the [n] markers point at chunks that exist?
  ctx_recall@3 (answerable only)    did the gold evidence reach the model at all?
The last one separates "retrieval failed" from "the model failed with the right context".

Why two phases / two venvs: RAGAS pulls an old langchain-community that needs
langchain-core <1, while langgraph needs >=1.4. See docs/EVAL.md.

Usage:
    python -m app.eval.collect --split dev --out eval_runs/gen_dev.json
"""
import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from app.eval import golden, harness, metrics, stats

logger = logging.getLogger("documind.eval")

# The production graph always reranks and rewrites queries; only hybrid and the chunk prefix are switchable.
PRODUCTION = harness.Config("production", hybrid=True, rerank=True, prefix="full", interpret=True)


def run_question(graph, item: dict, all_chunks: list[dict]) -> dict:
    started = time.perf_counter()
    result = graph.invoke(
        {
            "question": item["question"],
            "user_id": harness.EVAL_USER,
            "history": item.get("history", []),
            "trace": [],
            "date_from": None,
            "date_to": None,
        }
    )
    chunks = result.get("reranked_chunks") or []
    answer = result["answer"]

    row_metrics = metrics.generation_metrics(item, answer, len(chunks))
    if item["answerable"]:
        n_rel = sum(1 for c in all_chunks if any(metrics.chunk_matches(c, e) for e in item["evidence"]))
        for key, value in metrics.retrieval_metrics(chunks, item["evidence"], (3,), n_rel).items():
            row_metrics[f"ctx_{key}"] = value
    row_metrics = {k: v for k, v in row_metrics.items() if v == v}  # drop NaN (not applicable)

    return {
        "id": item["id"],
        "category": item["category"],
        "split": golden.split_of(item["id"]),
        "answerable": item["answerable"],
        "question": item["question"],
        "reference": item.get("reference"),
        "answer": answer,
        "contexts": [c["content"] for c in chunks],
        "citations": result.get("citations", []),
        "retrieval_attempts": result.get("retrieval_attempts"),
        "metrics": row_metrics,
        "ms": round((time.perf_counter() - started) * 1000),
    }


def aggregate(rows: list[dict]) -> dict:
    keys = sorted({k for r in rows for k in r["metrics"]})
    overall = {k: stats.summarize(metrics.collect(rows, k)) for k in keys}
    # Refusal rates are proportions: report a Wilson interval, which is honest at small n.
    for key, flag in (("correct_refusal", False), ("false_refusal", True)):
        vals = metrics.collect(rows, key)
        if vals:
            lo, hi = stats.wilson(int(sum(vals)), len(vals))
            overall[key].update({"wilson_low": lo, "wilson_high": hi})
    return {"overall": overall}


def collect(items: list[dict], rt: harness.Runtime, cfg: harness.Config = PRODUCTION) -> dict:
    from app.agents.graph import build_graph
    from app.core.config import get_settings
    from app.vectorstore import chroma_store

    harness.configure(cfg, rt)
    index = harness.build_index(cfg, rt)
    all_chunks = chroma_store.list_chunks(harness.EVAL_USER)
    graph = build_graph()

    rows = []
    for n, item in enumerate(items, start=1):
        rows.append(run_question(graph, item, all_chunks))
        if n % 10 == 0 or n == len(items):
            logger.info("generation eval | %d/%d questions", n, len(items))

    s = get_settings()
    return {
        "kind": "generation",
        "meta": {
            "config": cfg.as_dict(),
            "run_at": datetime.now(timezone.utc).isoformat(),
            "git_sha": harness.git_sha(),
            "golden_fingerprint": golden.golden_fingerprint(items),
            "corpus_fingerprint": golden.corpus_fingerprint(golden.corpus_docs()),
            "n_questions": len(rows),
            "embedding": harness.embedding_identity(s),
            "generator": f"{s.llm_provider}:{getattr(s, f'{s.llm_provider}_model')}",
            "index": index,
            "cache": rt.kv.stats() if rt.kv else "disabled",
        },
        "rows": rows,
        "aggregate": aggregate(rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the golden set through the real agent graph.")
    ap.add_argument("--golden", default=str(golden.DEFAULT_GOLDEN))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parents[2] / "eval_cache"))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--rerank-interval", type=float, default=0.0)
    ap.add_argument("--out", default="eval_runs/generation.json")
    args = ap.parse_args()

    from app.core.logging_config import setup_logging

    setup_logging("INFO")
    items = golden.select(golden.load(Path(args.golden)), args.split)
    errs, _ = golden.validate(items, golden.corpus_docs())
    if errs:
        raise SystemExit("golden set is invalid:\n  " + "\n  ".join(errs))

    rt = harness.Runtime(Path(args.workdir), not args.no_cache, args.rerank_interval)
    result = collect(items, rt)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    agg = result["aggregate"]["overall"]
    print(f"\n{result['meta']['n_questions']} questions -> {out}")
    for key in sorted(agg):
        print(f"  {key:20s} {stats.fmt_ci(agg[key])}")


if __name__ == "__main__":
    main()

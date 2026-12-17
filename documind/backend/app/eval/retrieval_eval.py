"""
Retrieval evaluation. No answer generation, no LLM judge: it asks whether the gold
evidence reached the model.

For every answerable golden question it runs the REAL pipeline nodes
(interpret_query -> retrieve -> rerank, with the same retry loop as the graph) and scores:

  cand_*   the retriever's first-pass candidate list (top 8): hit@k, recall@k, mrr, ndcg@k
  ctx_*    the final context the LLM would see (top 3 after rerank/retries)

ctx_recall@3 is the number that matters most: an answer cannot use evidence the model never
received. cand_* tells you whether a miss was a retrieval problem (evidence not in the
top 8) or a reranking problem (it was there, then dropped).

Usage (needs VOYAGEAI_API_KEY; COHERE_API_KEY if --rerank; the LLM key if --interpret):
    python -m app.eval.retrieval_eval --split dev --name baseline --out eval_runs/baseline.json
    python -m app.eval.retrieval_eval --no-hybrid --no-rerank --prefix none --name naive
"""
import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from app.eval import golden, harness, metrics, stats

logger = logging.getLogger("documind.eval")

CAND_KS = (3, 5, 8)
CTX_K = 3
MAX_ATTEMPTS = 2  # mirrors agents/graph.py MAX_RETRIEVAL_ATTEMPTS


def _brief(chunks: list[dict]) -> list[dict]:
    return [
        {"doc": c["doc"], "section": c.get("section"), "score": c.get("relevance_score"), "via": c.get("retrieved_via")}
        for c in chunks
    ]


def run_question(item: dict, cfg: harness.Config, all_chunks: list[dict]) -> dict:
    """Run one question through the real nodes. Returns the per-question row."""
    from app.agents.graph import route_after_rerank
    from app.agents.query_interpreter import interpret_query_node
    from app.agents.reranker import RERANK_KEEP, rerank_node
    from app.agents.retriever import retrieve_node

    started = time.perf_counter()
    state = {
        "question": item["question"],
        "user_id": harness.EVAL_USER,
        "history": item.get("history", []),
        "trace": [],
        "retrieval_attempts": 0,
        "date_from": None,
        "date_to": None,
    }
    if cfg.interpret:
        state.update(interpret_query_node(state))
    else:
        state["interpreted_query"] = item["question"]
        state["standalone_question"] = item["question"]

    first_candidates = None
    while True:
        state.update(retrieve_node(state))
        if first_candidates is None:
            first_candidates = list(state["retrieved_chunks"])
        if cfg.rerank:
            state.update(rerank_node(state))
        else:
            state["reranked_chunks"] = state["retrieved_chunks"][:RERANK_KEEP]
        # The graph retries only when a rerank score exists to judge confidence.
        if not cfg.rerank or route_after_rerank(state) != "retry" or state["retrieval_attempts"] >= MAX_ATTEMPTS:
            break

    evidence = item["evidence"]
    n_rel_total = sum(1 for c in all_chunks if any(metrics.chunk_matches(c, e) for e in evidence))
    row_metrics: dict = {}
    for key, value in metrics.retrieval_metrics(first_candidates, evidence, CAND_KS, n_rel_total).items():
        row_metrics[f"cand_{key}"] = value
    for key, value in metrics.retrieval_metrics(state["reranked_chunks"], evidence, (CTX_K,), n_rel_total).items():
        row_metrics[f"ctx_{key}"] = value
    top_score = max((c.get("relevance_score", 0.0) for c in state["reranked_chunks"]), default=None)
    row_metrics["attempts"] = float(state["retrieval_attempts"])
    row_metrics["gold_in_index"] = 1.0 if n_rel_total > 0 else 0.0

    return {
        "id": item["id"],
        "category": item["category"],
        "split": golden.split_of(item["id"]),
        "metrics": row_metrics,
        "top_rerank_score": top_score,
        "n_gold_chunks_in_index": n_rel_total,
        "candidates": _brief(first_candidates),
        "context": _brief(state["reranked_chunks"]),
        "ms": round((time.perf_counter() - started) * 1000),
    }


def aggregate(rows: list[dict]) -> dict:
    """Mean and 95% bootstrap CI per metric overall, and per category (descriptive when small)."""
    keys = sorted({k for r in rows for k in r["metrics"]})
    overall = {k: stats.summarize(metrics.collect(rows, k)) for k in keys}
    by_category: dict = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        by_category[cat] = {
            "n": len(sub),
            "note": "n < 10: descriptive only" if len(sub) < 10 else "",
            **{k: stats.summarize(metrics.collect(sub, k))["mean"] for k in ("ctx_recall@3", "ctx_mrr", "cand_recall@8")},
        }
    return {"overall": overall, "by_category": by_category}


def run(cfg: harness.Config, items: list[dict], rt: harness.Runtime) -> dict:
    """Index the corpus for `cfg`, run every answerable question, return the full result document."""
    from app.vectorstore import chroma_store

    harness.configure(cfg, rt)
    index = harness.build_index(cfg, rt)
    all_chunks = chroma_store.list_chunks(harness.EVAL_USER)

    answerable = [i for i in items if i["answerable"]]
    rows = []
    for n, item in enumerate(answerable, start=1):
        row = run_question(item, cfg, all_chunks)
        rows.append(row)
        if n % 10 == 0 or n == len(answerable):
            logger.info("retrieval eval %s | %d/%d questions", cfg.name, n, len(answerable))

    unlocatable = [r["id"] for r in rows if r["metrics"]["gold_in_index"] == 0.0]
    if unlocatable:
        logger.warning(
            "%d question(s) have gold evidence that matches NO chunk in this index (%s). "
            "With prefix=none/filename this can mean the chunker or prefix changed the text.",
            len(unlocatable), unlocatable,
        )

    from app.core.config import get_settings

    s = get_settings()
    return {
        "kind": "retrieval",
        "meta": {
            "config": cfg.as_dict(),
            "run_at": datetime.now(timezone.utc).isoformat(),
            "git_sha": harness.git_sha(),
            "golden_fingerprint": golden.golden_fingerprint(items),
            "corpus_fingerprint": golden.corpus_fingerprint(golden.corpus_docs()),
            "n_questions": len(rows),
            "n_unanswerable_skipped": len(items) - len(answerable),
            "embedding": harness.embedding_identity(s),
            "vector_store": "chroma (eval)",
            "index": index,
            "cache": rt.kv.stats() if rt.kv else "disabled",
            "unlocatable_gold": unlocatable,
        },
        "rows": rows,
        "aggregate": aggregate(rows),
    }


def print_summary(result: dict) -> None:
    meta, agg = result["meta"], result["aggregate"]
    print(f"\n{meta['config']['name']}: {meta['n_questions']} answerable questions | git {meta['git_sha']} | "
          f"golden {meta['golden_fingerprint']} | embeddings {meta['embedding']}")
    for key in ("cand_hit@8", "cand_recall@8", "cand_mrr", "ctx_hit@3", "ctx_recall@3", "ctx_ndcg@3", "ctx_mrr"):
        print(f"  {key:15s} {stats.fmt_ci(agg['overall'][key])}")
    print("  by category (ctx_recall@3):")
    for cat, v in agg["by_category"].items():
        print(f"    {cat:15s} n={v['n']:<3d} {v['ctx_recall@3']:.2f}  {v['note']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrieval evaluation (recall@k, MRR, nDCG).")
    ap.add_argument("--golden", default=str(golden.DEFAULT_GOLDEN))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev",
                    help="tune on dev; use test only for the final reported number")
    ap.add_argument("--name", default="custom")
    ap.add_argument("--hybrid", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--interpret", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--prefix", choices=harness.PREFIX_MODES, default="full")
    ap.add_argument("--workdir", default=str(cache_dir()))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--rerank-interval", type=float, default=0.0, help="min seconds between uncached Cohere calls (trial keys: 6.5)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from app.core.logging_config import setup_logging

    setup_logging("INFO")
    items = golden.select(golden.load(Path(args.golden)), args.split)
    errs, _ = golden.validate(items, golden.corpus_docs())
    if errs:
        raise SystemExit("golden set is invalid:\n  " + "\n  ".join(errs))

    cfg = harness.Config(args.name, args.hybrid, args.rerank, args.prefix, args.interpret)
    rt = harness.Runtime(Path(args.workdir), not args.no_cache, args.rerank_interval)
    result = run(cfg, items, rt)
    print_summary(result)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        print(f"\nwritten: {out}")


def cache_dir() -> Path:
    from app.eval.cache import DEFAULT_DIR

    return DEFAULT_DIR


if __name__ == "__main__":
    main()

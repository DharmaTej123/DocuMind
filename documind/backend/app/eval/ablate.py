"""
Ablation ladder: measure what each retrieval improvement is actually worth.

Each step adds ONE thing to the previous one and is compared to it with a paired bootstrap on
the same questions:

  1 naive            vector search only, no rerank, bare chunks
  2 + hybrid         add BM25 keyword search (RRF fusion)
  3 + rerank         add the Cohere cross-encoder
  4 + filename       prefix every chunk with its filename
  5 + doc metadata   add the LLM-extracted subject / kind / topics to that prefix
  6 + query rewrite  LLM rewrite of the question and follow-up resolution

A step that shows "no detectable change" is reported as exactly that. With a small question
set that does NOT mean the step is useless, only that this set cannot see its effect.

Usage:
    python -m app.eval.ablate --split dev --out-dir eval_runs/ablation
"""
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from app.eval import compare, golden, harness, retrieval_eval, stats

LADDER = [
    harness.Config("1_naive", hybrid=False, rerank=False, prefix="none", interpret=False),
    harness.Config("2_+hybrid", hybrid=True, rerank=False, prefix="none", interpret=False),
    harness.Config("3_+rerank", hybrid=True, rerank=True, prefix="none", interpret=False),
    harness.Config("4_+filename_prefix", hybrid=True, rerank=True, prefix="filename", interpret=False),
    harness.Config("5_+doc_metadata", hybrid=True, rerank=True, prefix="full", interpret=False),
    harness.Config("6_+query_rewrite", hybrid=True, rerank=True, prefix="full", interpret=True),
]

HEADLINE = ("ctx_recall@3", "ctx_mrr", "cand_recall@8")


def _cell(summary: dict) -> str:
    return f"{summary['mean']:.3f} [{summary['ci_low']:.2f}, {summary['ci_high']:.2f}]"


def markdown_report(results: list[dict]) -> str:
    n = results[0]["meta"]["n_questions"]
    lines = [
        f"# Retrieval ablation ({n} answerable questions, 95% bootstrap CIs)\n",
        f"golden `{results[0]['meta']['golden_fingerprint']}`, embeddings `{results[0]['meta']['embedding']}`, "
        f"git `{results[0]['meta']['git_sha']}`\n",
        "| step | " + " | ".join(HEADLINE) + " |",
        "|---|" + "---|" * len(HEADLINE),
    ]
    for r in results:
        lines.append(f"| {r['meta']['config']['name']} | " + " | ".join(_cell(r["aggregate"]["overall"][m]) for m in HEADLINE) + " |")

    lines += ["\n## What each step changed (paired, vs the previous step)\n",
              "| step | metric | change | 95% CI of change | verdict |", "|---|---|---|---|---|"]
    for prev, cur in zip(results, results[1:]):
        for m in HEADLINE:
            p = compare.paired(prev, cur, m)
            lines.append(
                f"| {cur['meta']['config']['name']} | {m} | {p['diff']:+.3f} | [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}] | {compare.verdict(p)} |"
            )

    total = {m: compare.paired(results[0], results[-1], m) for m in HEADLINE}
    lines += ["\n## Whole ladder (naive -> full)\n", "| metric | change | 95% CI | verdict |", "|---|---|---|---|"]
    for m, p in total.items():
        lines.append(f"| {m} | {p['diff']:+.3f} | [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}] | {compare.verdict(p)} |")

    last = compare.paired(results[0], results[-1], "ctx_recall@3")
    mdd = stats.min_detectable_diff(last["n"], last["sd"]) if last["n"] and not math.isnan(last["sd"]) else float("nan")
    lines += [
        "\n## How much to trust this\n",
        f"- n = {n}. The smallest single-step difference this set can reliably detect (80% power) is about "
        f"**{mdd:.2f}** on ctx_recall@3. Steps that changed less than that will usually read as 'no detectable change'.",
        "- Questions from the same document are correlated, so the intervals are somewhat optimistic.",
        "- Measured on Chroma over the FastAPI corpus. Re-run on your own documents (PDFs, tables, scans) before generalising.",
        "- Tune on `--split dev`; report the final number once on `--split test`.",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the retrieval ablation ladder.")
    ap.add_argument("--golden", default=str(golden.DEFAULT_GOLDEN))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--workdir", default=str(retrieval_eval.cache_dir()))
    ap.add_argument("--out-dir", default="eval_runs/ablation")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--rerank-interval", type=float, default=0.0)
    ap.add_argument("--steps", type=int, nargs="*", help="run only these step numbers (1-6)")
    args = ap.parse_args()

    from app.core.logging_config import setup_logging

    setup_logging("INFO")
    items = golden.select(golden.load(Path(args.golden)), args.split)
    errs, _ = golden.validate(items, golden.corpus_docs())
    if errs:
        raise SystemExit("golden set is invalid:\n  " + "\n  ".join(errs))

    rt = harness.Runtime(Path(args.workdir), not args.no_cache, args.rerank_interval)
    out_dir = Path(args.out_dir) / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    steps = [c for i, c in enumerate(LADDER, start=1) if not args.steps or i in args.steps]
    results = []
    for cfg in steps:
        result = retrieval_eval.run(cfg, items, rt)
        retrieval_eval.print_summary(result)
        (out_dir / f"{cfg.name}.json").write_text(json.dumps(result, indent=2))
        results.append(result)

    report = markdown_report(results) if len(results) > 1 else "(need 2+ steps for a comparison)"
    (out_dir / "ablation.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\nwritten: {out_dir}")


if __name__ == "__main__":
    main()

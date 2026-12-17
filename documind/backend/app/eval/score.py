"""
Phase 2 of generation evaluation: LLM-judged RAGAS metrics. Runs in the SEPARATE
RAGAS-only venv (see docs/EVAL.md). Reads the JSON that collect.py wrote and adds
faithfulness, answer_relevancy, context_precision and context_recall to each answerable
question, with 95% bootstrap confidence intervals.

READ THIS BEFORE TRUSTING THE NUMBERS. These four metrics are produced by an LLM judge
(Groq llama-3.3-70b-versatile here), not measured. Known weaknesses:
  - verbosity bias: longer, more fluent answers tend to score higher
  - leniency: judges often accept plausible-sounding claims the context does not support
  - claim-splitting errors: faithfulness depends on the judge breaking the answer into
    claims correctly
  - non-determinism: the same input can score differently on a rerun (use --repeats)
  - sensitivity to the reference answer: context_recall is only as good as the reference
  - different model families judging each other is better than self-judging, but is not a
    guarantee of fairness
Before using a score to make a decision, run judge_check.py: it samples answers for human
labelling and reports judge-vs-human agreement (Cohen's kappa) and the length-bias check.
Until that has been done on this set, treat RAGAS scores as unvalidated.

Judge model: Groq (llama-3.3-70b-versatile) passed explicitly, so RAGAS cannot silently fall
back to its OpenAI default. answer_relevancy also needs an embeddings model: VoyageAI, wrapped
in a proper LangChain Embeddings adapter below.

Deliberately has ZERO imports from the `app` package, so it runs in an environment without
langgraph. (stats.py is standard library only and is imported from this folder.)

Usage:
    python score.py --in eval_runs/generation.json --out eval_runs/generation_scored.json [--repeats 3]
"""
import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import summarize  # noqa: E402  (standard-library module in this folder)

GROQ_MODEL = "llama-3.3-70b-versatile"
VOYAGE_MODEL = os.environ.get("VOYAGEAI_EMBEDDING_MODEL", "voyage-4-lite")
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def load(in_path: str) -> dict:
    with open(in_path, encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("kind") != "generation":
        raise SystemExit(f"{in_path} is not a generation result (kind={payload.get('kind')!r}); run collect.py first")
    return payload


def build_ragas_dataset(rows: list[dict]):
    from ragas import EvaluationDataset

    samples = [
        {
            "user_input": row["question"],
            "response": row["answer"],
            "retrieved_contexts": row["contexts"] or [""],  # RAGAS requires non-empty
            "reference": row["reference"],
        }
        for row in rows
    ]
    return EvaluationDataset.from_list(samples)


def build_judge():
    """Groq LLM wrapped for RAGAS, used by all four metrics."""
    from langchain_groq import ChatGroq
    from ragas.llms import LangchainLLMWrapper

    groq_key = os.environ.get("GROQ_API_KEY")
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY not set in this venv's environment")
    return LangchainLLMWrapper(ChatGroq(model=GROQ_MODEL, api_key=groq_key, temperature=0))


def build_judge_embeddings():
    """
    VoyageAI embeddings for answer_relevancy. RAGAS' wrapper needs a LangChain `Embeddings`
    object; passing the raw voyageai.Client (as an earlier version did) fails.
    """
    import voyageai
    from langchain_core.embeddings import Embeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    key = os.environ.get("VOYAGEAI_API_KEY")
    if not key:
        raise RuntimeError("VOYAGEAI_API_KEY not set in this venv's environment")

    class VoyageEmbeddings(Embeddings):
        def __init__(self):
            self.client = voyageai.Client(api_key=key)

        def embed_documents(self, texts):
            out = []
            for i in range(0, len(texts), 64):
                out += self.client.embed(texts[i : i + 64], model=VOYAGE_MODEL).embeddings
            return out

        def embed_query(self, text):
            return self.embed_documents([text])[0]

    return LangchainEmbeddingsWrapper(VoyageEmbeddings())


def score_once(rows: list[dict], judge_llm, judge_embeddings) -> list[dict]:
    """One full RAGAS pass. Returns per-row {metric: float or None}. NaN (judge failure) becomes None."""
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    result = evaluate(
        build_ragas_dataset(rows),
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )
    df = result.to_pandas()
    out = []
    for i in range(len(rows)):
        entry = {}
        for m in METRICS:
            value = float(df.iloc[i][m]) if m in df.columns else float("nan")
            entry[m] = None if math.isnan(value) else value
        out.append(entry)
    return out


def score(in_path: str, out_path: str, repeats: int = 1) -> dict:
    payload = load(in_path)
    answerable = [r for r in payload["rows"] if r.get("answerable")]
    refused = [r for r in answerable if r["metrics"].get("false_refusal") == 1.0]
    # A refusal has no claims to check, so scoring it would only add noise: score real answers.
    to_score = [r for r in answerable if r not in refused]
    if not to_score:
        raise SystemExit("no answerable, non-refused rows to score")

    judge_llm, judge_embeddings = build_judge(), build_judge_embeddings()
    passes = [score_once(to_score, judge_llm, judge_embeddings) for _ in range(repeats)]

    n_failed = 0
    for idx, row in enumerate(to_score):
        for m in METRICS:
            values = [p[idx][m] for p in passes if p[idx][m] is not None]
            if values:
                row["metrics"][f"ragas_{m}"] = sum(values) / len(values)
                if len(values) > 1:
                    mu = sum(values) / len(values)
                    row["metrics"][f"ragas_{m}_sd"] = math.sqrt(sum((v - mu) ** 2 for v in values) / (len(values) - 1))
            else:
                n_failed += 1

    aggregate = {}
    for m in METRICS:
        aggregate[f"ragas_{m}"] = summarize([r["metrics"].get(f"ragas_{m}") for r in to_score])
    if repeats > 1:
        aggregate["judge_repeat_sd"] = {
            m: summarize([r["metrics"].get(f"ragas_{m}_sd") for r in to_score])["mean"] for m in METRICS
        }

    payload["aggregate"]["ragas"] = aggregate
    payload["meta"]["ragas"] = {
        "judge_llm": GROQ_MODEL,
        "judge_embeddings": f"voyageai:{VOYAGE_MODEL}",
        "repeats": repeats,
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "n_scored": len(to_score),
        "n_skipped_refusals": len(refused),
        "n_metric_failures": n_failed,
        "validated_against_humans": False,
        "warning": "LLM-judged and not yet validated against human labels; see judge_check.py",
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Scored {len(to_score)} answers ({len(refused)} refusals skipped, {n_failed} metric failures).")
    for m, s in aggregate.items():
        if isinstance(s, dict) and "mean" in s:
            print(f"  {m:28s} {s['mean']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}] n={s['n']}")
    print("NOTE: judge scores are not validated against human labels (run judge_check.py).")
    print(f"Full results -> {out_path}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", default="eval_runs/generation.json")
    parser.add_argument("--out", default="eval_runs/generation_scored.json")
    parser.add_argument("--repeats", type=int, default=1, help="score N times to measure judge noise")
    args = parser.parse_args()
    score(in_path=args.in_path, out_path=args.out, repeats=args.repeats)

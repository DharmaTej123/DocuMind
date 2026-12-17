"""
Evaluation metrics. Standard library only (no `app` imports).

Two families, kept separate on purpose because they fail for different reasons:

RETRIEVAL (did the right text reach the model?)  needs gold evidence, no LLM judge:
    hit@k      any of the top-k chunks contains gold evidence
    recall@k   share of the question's gold evidence items found in the top-k chunks
    mrr        1 / rank of the first relevant chunk (0 if none)
    ndcg@k     rewards putting relevant chunks near the top
  Measured at two stages: "candidates" (the retriever's list) and "context" (the
  chunks that actually go into the prompt after reranking). Context recall is the
  ceiling on answer quality: the model cannot use text it was never given.

GENERATION (did the answer use it correctly?)  deterministic checks here, plus the
  LLM-judged RAGAS metrics in score.py:
    key_fact_coverage   share of required facts present in the answer (lexical)
    correct_refusal / false_refusal   declines unanswerable / wrongly declines answerable
    citation_valid      [n] markers point at chunks that exist

Relevance is decided by matching a gold snippet inside chunk text, not by chunk id, so
results survive re-chunking when the chunker changes.
"""
import math
import re
from typing import Iterable, Optional, Sequence

_STRIP = re.compile(r"[`*]+")
_WS = re.compile(r"\s+")

REFUSAL_MARKERS = (
    "couldn't find the answer",
    "couldn't find any documents",
    "could not find the answer",
    "not found in",
)
CITATION_RE = re.compile(r"\[(\d+)\]")


def norm(text: str) -> str:
    """Lowercase, drop markdown emphasis/backticks, collapse whitespace. Used for all matching."""
    return _WS.sub(" ", _STRIP.sub("", text or "")).strip().lower()


def chunk_matches(chunk: dict, evidence_item: dict) -> bool:
    """True if this chunk is from the evidence item's document and contains its snippet."""
    if chunk.get("doc") != evidence_item["doc"]:
        return False
    return norm(evidence_item["snippet"]) in norm(chunk.get("content", ""))


def relevance_flags(chunks: Sequence[dict], evidence: Sequence[dict]) -> list[bool]:
    """Per-chunk: does it contain any gold evidence?"""
    return [any(chunk_matches(c, e) for e in evidence) for c in chunks]


def _dcg(flags: Sequence[bool]) -> float:
    return sum((1.0 if f else 0.0) / math.log2(i + 2) for i, f in enumerate(flags))


def retrieval_metrics(
    chunks: Sequence[dict],
    evidence: Sequence[dict],
    ks: Iterable[int] = (3, 5, 8),
    n_relevant_total: Optional[int] = None,
) -> dict:
    """
    Metrics for ONE answerable question over a ranked chunk list.
    n_relevant_total: how many chunks in the whole index contain gold evidence (the
    ideal ranking's length for nDCG). Defaults to the number of evidence items.
    """
    flags = relevance_flags(chunks, evidence)
    out: dict = {}
    first = next((i for i, f in enumerate(flags) if f), None)
    out["mrr"] = 1.0 / (first + 1) if first is not None else 0.0
    ideal_total = max(1, n_relevant_total if n_relevant_total is not None else len(evidence))
    for k in ks:
        top = chunks[:k]
        out[f"hit@{k}"] = 1.0 if any(flags[:k]) else 0.0
        found = sum(1 for e in evidence if any(chunk_matches(c, e) for c in top))
        out[f"recall@{k}"] = found / len(evidence) if evidence else float("nan")
        ideal = _dcg([True] * min(k, ideal_total))
        out[f"ndcg@{k}"] = min(1.0, _dcg(flags[:k]) / ideal) if ideal else 0.0
    return out


def key_fact_coverage(answer: str, key_facts: Sequence[str]) -> float:
    """Share of required facts found in the answer (normalised substring match). NaN if none are required."""
    if not key_facts:
        return float("nan")
    a = norm(answer)
    return sum(1 for k in key_facts if norm(k) in a) / len(key_facts)


def is_refusal(answer: str) -> bool:
    a = norm(answer)
    return any(marker in a for marker in REFUSAL_MARKERS)


def citation_valid(answer: str, n_chunks: int) -> float:
    """
    1.0 if the answer cites at least one chunk and every [n] is within 1..n_chunks,
    else 0.0. NaN for refusals (nothing to cite).
    """
    if is_refusal(answer):
        return float("nan")
    cited = [int(m) for m in CITATION_RE.findall(answer or "")]
    return 1.0 if cited and all(1 <= c <= n_chunks for c in cited) else 0.0


def generation_metrics(item: dict, answer: str, n_chunks: int) -> dict:
    """Deterministic generation checks for one question (no LLM involved)."""
    refused = is_refusal(answer)
    if not item["answerable"]:
        return {"correct_refusal": 1.0 if refused else 0.0}
    out = {"false_refusal": 1.0 if refused else 0.0}
    coverage = key_fact_coverage(answer, item.get("key_facts", []))
    if coverage == coverage:  # not NaN: the question defines required facts
        out["key_fact_coverage"] = coverage
    citation = citation_valid(answer, n_chunks)
    if citation == citation:  # NaN for refusals
        out["citation_valid"] = citation
    return out


def collect(rows: Sequence[dict], key: str) -> list[float]:
    """Values of one metric across rows, skipping rows that don't have it."""
    return [r["metrics"][key] for r in rows if key in r.get("metrics", {})]

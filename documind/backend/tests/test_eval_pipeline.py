"""
End-to-end check of the evaluation harness itself: run the REAL retrieval nodes over a small
synthetic index where the right answer is known, and confirm the harness measures what it
claims. If these fail, no number the harness prints can be trusted.
"""
import pytest

pytest.importorskip("pydantic_settings")
pytest.importorskip("voyageai")  # the embedder module imports it at load time

from app import vectorstore  # noqa: E402
from app.agents import reranker, retriever  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.eval import harness, retrieval_eval  # noqa: E402
from app.vectorstore import hybrid  # noqa: E402

GOLD_DOC = "tutorial_middleware.md"
GOLD_TEXT = "you could add a custom header X-Process-Time containing the time in seconds"
EVIDENCE = [{"doc": GOLD_DOC, "snippet": "custom header X-Process-Time containing the time in seconds"}]


def make_index():
    chunks = [
        {"chunk_id": f"d{i}", "doc": "other.md", "section": f"s{i}", "content": f"unrelated paragraph number {i} about cookies and forms"}
        for i in range(20)
    ]
    chunks.append({"chunk_id": "gold", "doc": GOLD_DOC, "section": "Before and after the response", "content": GOLD_TEXT, "uploaded_ts": None})
    return chunks


class FakeBackend:
    """Vector search that, like a weak embedding, never surfaces the chunk with the exact token."""

    chunks = make_index()

    @classmethod
    def search(cls, embedding, user_id, top_k, ts_from=None, ts_to=None):
        return [c for c in cls.chunks if c["chunk_id"] != "gold"][:top_k]

    @classmethod
    def list_chunks(cls, user_id):
        return list(cls.chunks)


@pytest.fixture
def pipeline(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(vectorstore, "_backend", lambda: FakeBackend)
    monkeypatch.setattr(s, "vector_store", "pgvector")  # irrelevant: backend is patched; keeps active_store() valid
    monkeypatch.setattr(retriever, "embed_query", lambda q: [0.0])
    hybrid.invalidate()
    yield s
    hybrid.invalidate()


ITEM = {
    "id": "t001", "question": "Which X-Process-Time header does the middleware add?", "category": "exact_token",
    "answerable": True, "evidence": EVIDENCE, "history": [],
}


def run(cfg, s, monkeypatch, rerank_scores=None):
    monkeypatch.setattr(s, "hybrid_search", cfg.hybrid)
    hybrid.invalidate()
    if rerank_scores is not None:
        def fake_rerank(query, docs, top_n):
            scored = sorted(((i, rerank_scores(d)) for i, d in enumerate(docs)), key=lambda pair: -pair[1])
            return scored[:top_n]

        monkeypatch.setattr(reranker, "_cohere_rerank", fake_rerank)
    return retrieval_eval.run_question(ITEM, cfg, FakeBackend.chunks)


def test_harness_detects_that_keyword_search_rescues_an_exact_token(pipeline, monkeypatch):
    naive = run(harness.Config("naive", hybrid=False, rerank=False, prefix="none"), pipeline, monkeypatch)
    hybrid_on = run(harness.Config("hybrid", hybrid=True, rerank=False, prefix="none"), pipeline, monkeypatch)

    assert naive["metrics"]["cand_hit@8"] == 0.0 and naive["metrics"]["ctx_recall@3"] == 0.0
    assert hybrid_on["metrics"]["cand_hit@8"] == 1.0 and hybrid_on["metrics"]["ctx_recall@3"] == 1.0
    assert hybrid_on["metrics"]["cand_mrr"] > naive["metrics"]["cand_mrr"]
    assert any(c["via"] == "keyword" for c in hybrid_on["candidates"])  # the rescue came from BM25, not luck


def test_rerank_stage_decides_the_final_context_and_triggers_the_retry_loop(pipeline, monkeypatch):
    cfg = harness.Config("rr", hybrid=True, rerank=True, prefix="none")
    good = run(cfg, pipeline, monkeypatch, rerank_scores=lambda d: 0.9 if "X-Process-Time" in d else 0.2)
    assert good["context"][0]["doc"] == GOLD_DOC and good["metrics"]["ctx_hit@3"] == 1.0 and good["metrics"]["attempts"] == 1.0

    # a reranker that scores everything below the confidence threshold forces the bounded retry loop
    weak = run(cfg, pipeline, monkeypatch, rerank_scores=lambda d: 0.0)
    assert weak["metrics"]["attempts"] == float(retrieval_eval.MAX_ATTEMPTS)
    no_rerank = run(harness.Config("nr", hybrid=True, rerank=False, prefix="none"), pipeline, monkeypatch)
    assert no_rerank["metrics"]["attempts"] == 1.0  # nothing to judge confidence by, so no retry


def test_gold_that_matches_no_chunk_is_flagged_not_silently_scored_as_a_miss(pipeline, monkeypatch):
    item = dict(ITEM, evidence=[{"doc": GOLD_DOC, "snippet": "text that was changed by a new chunker or prefix"}])
    monkeypatch.setattr(get_settings(), "hybrid_search", True)
    row = retrieval_eval.run_question(item, harness.Config(prefix="none", rerank=False), FakeBackend.chunks)
    assert row["metrics"]["gold_in_index"] == 0.0 and row["n_gold_chunks_in_index"] == 0


def test_aggregate_has_intervals_and_marks_small_categories(pipeline, monkeypatch):
    row = run(harness.Config("h", hybrid=True, rerank=False, prefix="none"), pipeline, monkeypatch)
    agg = retrieval_eval.aggregate([row, dict(row, id="t002")])
    assert agg["overall"]["ctx_recall@3"]["n"] == 2 and "ci_low" in agg["overall"]["ctx_recall@3"]
    assert agg["by_category"]["exact_token"]["note"] == "n < 10: descriptive only"

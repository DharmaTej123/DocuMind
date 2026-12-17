"""
Exercises harness.configure / build_index / retrieval_eval.run end to end on the REAL corpus,
real parser, real chunker and real retrieval nodes. Only the paid network services are faked:
embeddings (deterministic bag-of-words), Chroma (in-memory), Cohere (token overlap), the LLM.

Passing proves the wiring works: index build, prefix modes, caching, index reuse and the
metrics plumbing. It says NOTHING about real-world retrieval quality (the fake embedder is
lexical). Real numbers need real API keys.
"""
import math
import re
import sys
import types

import pytest

pytest.importorskip("pydantic_settings")
pytest.importorskip("voyageai")

from app.core.config import get_settings  # noqa: E402
from app.eval import golden, harness, retrieval_eval  # noqa: E402

DOCS = golden.corpus_docs(golden.DEFAULT_CORPUS)
pytestmark = pytest.mark.skipif(not DOCS, reason="sample corpus not found")

DIM = 64
WORD = re.compile(r"[a-z0-9_]+")


def fake_embed(texts):
    out = []
    for t in texts:
        v = [0.0] * DIM
        for w in WORD.findall(t.lower()):
            v[hash(w) % DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / norm for x in v])
    return out


class FakeCollection:
    """The slice of chromadb.Collection that chroma_store uses."""

    def __init__(self):
        self.rows = {}

    def add(self, ids, embeddings, documents, metadatas):
        for i, e, d, m in zip(ids, embeddings, documents, metadatas):
            self.rows[i] = (e, d, m)

    @staticmethod
    def _match(meta, where):
        if where is None:
            return True
        if "$and" in where:
            return all(FakeCollection._match(meta, w) for w in where["$and"])
        (key, cond), = where.items()
        if isinstance(cond, dict):
            (op, val), = cond.items()
            return meta.get(key) is not None and {"$gte": meta.get(key, 0) >= val, "$lt": meta.get(key, 0) < val}[op]
        return meta.get(key) == cond

    def get(self, where=None, include=None):
        ids = [i for i, (_, _, m) in self.rows.items() if self._match(m, where)]
        return {"ids": ids, "documents": [self.rows[i][1] for i in ids], "metadatas": [self.rows[i][2] for i in ids]}

    def delete(self, ids=None, where=None):
        for i in (ids or [i for i, (_, _, m) in self.rows.items() if self._match(m, where)]):
            self.rows.pop(i, None)

    def count(self):
        return len(self.rows)

    def query(self, query_embeddings, n_results, where, include):
        q = query_embeddings[0]
        scored = sorted(
            ((1 - sum(a * b for a, b in zip(q, e)), i) for i, (e, _, m) in self.rows.items() if self._match(m, where))
        )[:n_results]
        ids = [i for _, i in scored]
        return {"ids": [ids], "documents": [[self.rows[i][1] for i in ids]], "metadatas": [[self.rows[i][2] for i in ids]],
                "distances": [[d for d, _ in scored]]}


class FakeLLM:
    def invoke(self, messages):
        return types.SimpleNamespace(content='{"subject": "FastAPI", "kind": "documentation", "topics": ["web", "api"]}')


@pytest.fixture
def env(monkeypatch, tmp_path):
    try:
        import pypdf  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "pypdf", types.SimpleNamespace(PdfReader=object))

    from app.agents import query_interpreter, reranker, synthesizer
    from app.core import llm_client
    from app.ingestion import embedder, metadata
    from app.vectorstore import chroma_store, hybrid

    s = get_settings()
    calls = {"embed": 0, "rerank": 0}

    def counting_embed(texts):
        calls["embed"] += len(texts)
        return fake_embed(texts)

    def fake_rerank(query, docs, top_n):
        q = set(WORD.findall(query.lower()))
        scored = sorted(((i, len(q & set(WORD.findall(d.lower()))) / (len(q) or 1)) for i, d in enumerate(docs)), key=lambda p: -p[1])
        calls["rerank"] += 1
        return scored[:top_n]

    # originals the harness will wrap (preset so the real network functions are never reached)
    monkeypatch.setattr(embedder, "_orig_embed_chunks", counting_embed, raising=False)
    monkeypatch.setattr(reranker, "_orig_cohere_rerank", fake_rerank, raising=False)
    monkeypatch.setattr(llm_client, "_orig_get_llm", lambda: FakeLLM(), raising=False)
    # state the harness mutates; restored afterwards
    for obj, names in ((s, ["vector_store", "chroma_path", "hybrid_search", "rerank_debug"]),
                       (embedder, ["embed_chunks"]), (reranker, ["_cohere_rerank"]),
                       (query_interpreter, ["get_llm"]), (synthesizer, ["get_llm"]), (metadata, ["get_llm"])):
        for n in names:
            monkeypatch.setattr(obj, n, getattr(obj, n))

    collections = {}

    def fake_collection():
        return collections.setdefault(get_settings().chroma_path, FakeCollection())

    fake_collection.cache_clear = lambda: None
    monkeypatch.setattr(chroma_store, "_collection", fake_collection)
    hybrid.invalidate()
    yield types.SimpleNamespace(calls=calls, tmp=tmp_path, collections=collections)
    hybrid.invalidate()


def small_golden():
    items = [i for i in golden.load() if i["answerable"] and i["category"] in ("lookup", "exact_token", "multi_evidence")][:12]
    assert len(items) == 12
    return items


def test_full_pipeline_runs_and_second_run_is_served_from_cache(env):
    items = small_golden()
    rt = harness.Runtime(env.tmp, use_cache=True, rerank_interval=0)
    cfg = harness.Config("t", hybrid=True, rerank=True, prefix="full")

    first = retrieval_eval.run(cfg, items, rt)
    assert first["meta"]["n_questions"] == 12 and first["meta"]["index"]["reused"] is False
    assert first["meta"]["index"]["n_chunks"] > 100  # the real corpus was parsed and chunked
    assert first["meta"]["unlocatable_gold"] == [], "every gold snippet must exist in some indexed chunk"
    for key, summary in first["aggregate"]["overall"].items():
        assert 0.0 <= summary["mean"] <= (1.0 if key != "attempts" else 3.0), key
    embedded_first, reranked_first = env.calls["embed"], env.calls["rerank"]
    assert embedded_first > 100 and reranked_first >= 12

    second = retrieval_eval.run(cfg, items, rt)
    assert second["meta"]["index"]["reused"] is True  # fingerprint matched: no re-ingest
    assert env.calls["embed"] == embedded_first and env.calls["rerank"] == reranked_first, "cache must serve identical calls"
    assert [r["metrics"] for r in second["rows"]] == [r["metrics"] for r in first["rows"]]  # reproducible


def test_prefix_modes_change_the_stored_text_and_get_separate_indexes(env):
    items = small_golden()[:2]
    rt = harness.Runtime(env.tmp, use_cache=False, rerank_interval=0)
    texts = {}
    for mode in harness.PREFIX_MODES:
        retrieval_eval.run(harness.Config(mode, hybrid=False, rerank=False, prefix=mode), items, rt)
        col = env.collections[str(env.tmp / "chroma" / mode)]
        texts[mode] = next(d for _, d, _ in col.rows.values())
    assert not texts["none"].startswith("[")
    assert texts["filename"].startswith("[") and ".md" in texts["filename"].split("\n")[0]
    assert "FastAPI" in texts["full"].split("\n")[0] and "documentation" in texts["full"].split("\n")[0]
    assert len({str(p) for p in env.collections}) == 3  # one index per prefix mode


def test_changing_the_chunking_inputs_invalidates_the_reused_index(env):
    items = small_golden()[:2]
    rt = harness.Runtime(env.tmp, use_cache=False, rerank_interval=0)
    cfg = harness.Config("t", hybrid=False, rerank=False, prefix="none")
    assert retrieval_eval.run(cfg, items, rt)["meta"]["index"]["reused"] is False
    assert retrieval_eval.run(cfg, items, rt)["meta"]["index"]["reused"] is True
    import app.ingestion.chunker as chunker

    original = chunker.MAX_CHUNK_CHARS
    try:
        chunker.MAX_CHUNK_CHARS = original - 100  # any change to the chunker must force a rebuild
        assert retrieval_eval.run(cfg, items, rt)["meta"]["index"]["reused"] is False
    finally:
        chunker.MAX_CHUNK_CHARS = original


def test_configure_twice_does_not_stack_caches(env):
    from app.ingestion import embedder

    rt = harness.Runtime(env.tmp, use_cache=True, rerank_interval=0)
    harness.configure(harness.Config(), rt)
    harness.configure(harness.Config(), rt)
    embedder.embed_chunks(["hello world"])
    embedder.embed_chunks(["hello world"])
    assert env.calls["embed"] == 1

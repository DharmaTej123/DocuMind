"""
On-disk cache for the expensive, paid calls an evaluation repeats: embeddings, query
rewrites / metadata extraction (LLM), and Cohere reranking.

Why: an ablation re-runs the same corpus and questions under several configurations.
Without a cache every run re-pays for identical calls and hits rate limits (Cohere's trial
tier allows ~10 reranks per minute). With one, a configuration change only pays for what it
actually changes, and a rerun is exactly reproducible, which a regression gate needs.

Keys include the provider and model, so switching model never serves stale vectors. Pass
use_cache=False (CLI: --no-cache) to measure real, non-cached behaviour.
"""
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Callable, Optional

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "eval_cache"


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class KV:
    """A tiny sqlite key-value store of JSON values."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self.hits = 0
        self.misses = 0

    def get(self, k: str):
        row = self.db.execute("SELECT v FROM kv WHERE k = ?", (k,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def put(self, k: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", (k, json.dumps(value)))
        self.db.commit()

    def stats(self) -> str:
        total = self.hits + self.misses
        return f"{self.hits}/{total} cache hits" if total else "unused"


def cached_embedder(
    embed_fn: Callable[[list[str]], list[list[float]]], identity: str, kv: Optional[KV], batch_size: int = 64
) -> Callable[[list[str]], list[list[float]]]:
    """
    Wraps a batch embedding function. `identity` names what produced the vectors
    (provider, model, dimension): vectors from different models must never be mixed.
    """

    def embed(texts: list[str]) -> list[list[float]]:
        if kv is None:
            return embed_fn(texts)
        keys = [_key("emb", identity, t) for t in texts]
        out: list[Optional[list[float]]] = [kv.get(k) for k in keys]
        missing = [i for i, v in enumerate(out) if v is None]
        for start in range(0, len(missing), batch_size):
            idx = missing[start : start + batch_size]
            for i, vec in zip(idx, embed_fn([texts[i] for i in idx])):
                kv.put(keys[i], vec)
                out[i] = vec
        return out  # type: ignore[return-value]

    return embed


class CachedLLM:
    """Wraps a chat model so identical message lists return the stored reply. Use at temperature 0."""

    def __init__(self, llm, identity: str, kv: Optional[KV]):
        self.llm, self.identity, self.kv = llm, identity, kv

    def invoke(self, messages):
        if self.kv is None:
            return self.llm.invoke(messages)
        k = _key("llm", self.identity, messages)
        hit = self.kv.get(k)
        if hit is not None:
            return _Reply(hit)
        result = self.llm.invoke(messages)
        content = result.content
        self.kv.put(k, content)
        return _Reply(content)


class _Reply:
    def __init__(self, content):
        self.content = content


def cached_rerank(
    rerank_fn: Callable[[str, list[str], int], list[tuple[int, float]]],
    kv: Optional[KV],
    min_interval_s: float = 0.0,
) -> Callable[[str, list[str], int], list[tuple[int, float]]]:
    """Caches Cohere reranking by (query, documents, top_n); optionally throttles uncached calls."""
    last_call = [0.0]

    def rerank(query: str, documents: list[str], top_n: int):
        if kv is None:
            return rerank_fn(query, documents, top_n)
        k = _key("rerank", query, documents, top_n)
        hit = kv.get(k)
        if hit is not None:
            return [(i, s) for i, s in hit]
        wait = min_interval_s - (time.monotonic() - last_call[0])
        if wait > 0:
            time.sleep(wait)
        result = rerank_fn(query, documents, top_n)
        last_call[0] = time.monotonic()
        kv.put(k, [[i, s] for i, s in result])
        return result

    return rerank

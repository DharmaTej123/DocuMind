"""
Evaluation harness: builds an isolated, reproducible index of the golden-set corpus for one
configuration, and wires caching into the real pipeline code.

Isolation: evaluation always uses Chroma at an eval-only path with a fixed user id, so it
never reads or writes your uploaded documents or your Postgres. (Production defaults to
pgvector; both stores rank by cosine similarity, but the numbers measured here are for
Chroma. Re-check on pgvector before claiming the same numbers for it.)

The pipeline code under test is the real code: chunker, add_context, vectorstore.search
(hybrid), retrieve_node, rerank_node, interpret_query_node, synthesize_node. Only the paid
network calls are wrapped in a cache.
"""
import json
import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.eval import cache, golden

logger = logging.getLogger("documind.eval")

EVAL_USER = "eval-user"
FIXED_UPLOAD_TIME = datetime(2026, 1, 1)
PREFIX_MODES = ("none", "filename", "full")


@dataclass(frozen=True)
class Config:
    """One point in the ablation space. Every field is a thing the pipeline can switch."""

    name: str = "custom"
    hybrid: bool = True      # BM25 + vector fusion (False = vector only)
    rerank: bool = True      # Cohere cross-encoder (False = keep first 3 retrieved)
    prefix: str = "full"     # chunk prefix: none | filename | filename + document metadata
    interpret: bool = False  # LLM query rewrite + follow-up resolution

    def __post_init__(self):
        if self.prefix not in PREFIX_MODES:
            raise ValueError(f"prefix must be one of {PREFIX_MODES}")

    def as_dict(self) -> dict:
        return asdict(self)


class Runtime:
    """Holds everything a run needs: the cache, the per-config Chroma path, and what was patched."""

    def __init__(self, workdir: Path, use_cache: bool, rerank_interval: float):
        self.workdir = workdir
        self.use_cache = use_cache
        self.rerank_interval = rerank_interval
        self.kv = cache.KV(workdir / "cache.sqlite") if use_cache else None


def embedding_identity(settings) -> str:
    """Which model produced the vectors. Part of every embedding cache key."""
    model = {
        "anthropic": settings.voyageai_embedding_model,
        "groq": settings.voyageai_embedding_model,
        "openai": "text-embedding-3-small",
        "gemini": settings.gemini_embedding_model,
    }[str(settings.llm_provider)]
    return f"{settings.llm_provider}:{model}:{settings.embedding_dim}"


def configure(cfg: Config, rt: Runtime) -> None:
    """Point the real pipeline at the eval index for `cfg` and wrap paid calls in the cache."""
    from app.agents import query_interpreter, reranker, synthesizer
    from app.core import llm_client
    from app.core.config import get_settings
    from app.ingestion import embedder, metadata
    from app.vectorstore import chroma_store, hybrid

    s = get_settings()
    s.vector_store = "chroma"
    s.chroma_path = str(rt.workdir / "chroma" / cfg.prefix)
    s.hybrid_search = cfg.hybrid
    s.rerank_debug = False
    chroma_store._collection.cache_clear()
    hybrid.invalidate()

    identity = embedding_identity(s)
    # Remember each original once, so calling configure() again re-wraps the ORIGINAL
    # function rather than stacking caches on top of caches.
    for module, name in ((embedder, "embed_chunks"), (reranker, "_cohere_rerank"), (llm_client, "get_llm")):
        if not hasattr(module, f"_orig_{name}"):
            setattr(module, f"_orig_{name}", getattr(module, name))
    embedder.embed_chunks = cache.cached_embedder(embedder._orig_embed_chunks, identity, rt.kv)
    reranker._cohere_rerank = cache.cached_rerank(reranker._orig_cohere_rerank, rt.kv, rt.rerank_interval)

    def wrapped_get_llm():
        return cache.CachedLLM(llm_client._orig_get_llm(), f"{s.llm_provider}:{getattr(s, f'{s.llm_provider}_model')}", rt.kv)

    for module in (query_interpreter, synthesizer, metadata):
        module.get_llm = wrapped_get_llm


def build_index(cfg: Config, rt: Runtime, docs_dir: Path = golden.DEFAULT_CORPUS) -> dict:
    """
    Ingest the corpus with the real parser, chunker and prefixing under `cfg.prefix`.
    Skips work if an identical index (same corpus, prefix mode, embedding model) exists.
    """
    from app.core.config import get_settings
    from app.ingestion import embedder, metadata
    from app.ingestion.chunker import add_context, chunk_text
    from app.ingestion.parser import parse_document
    from app.vectorstore import chroma_store

    s = get_settings()
    docs = golden.corpus_docs(docs_dir)
    marker_path = Path(s.chroma_path) / "index.json"
    fingerprint = {
        "corpus": golden.corpus_fingerprint(docs),
        "prefix": cfg.prefix,
        "embedding": embedding_identity(s),
        "chunker_max": __import__("app.ingestion.chunker", fromlist=["MAX_CHUNK_CHARS"]).MAX_CHUNK_CHARS,
    }
    if marker_path.exists() and json.loads(marker_path.read_text()).get("fingerprint") == fingerprint:
        n = json.loads(marker_path.read_text())["n_chunks"]
        logger.info("index reused | prefix=%s chunks=%d", cfg.prefix, n)
        return {"reused": True, "n_chunks": n, "prefix": cfg.prefix}

    # Rebuild from scratch so a stale or half-written index can't leak into results.
    col = chroma_store._collection()
    existing = col.get()["ids"]
    if existing:
        col.delete(ids=existing)

    total = 0
    for name in docs:
        parsed = parse_document(str(Path(docs_dir) / name), "markdown")
        chunks = chunk_text(parsed, "markdown")
        meta = metadata.extract_doc_metadata(parsed, name) if cfg.prefix == "full" else {}
        if cfg.prefix != "none":
            chunks = add_context(chunks, name, meta)
        vectors = embedder.embed_chunks([c.content for c in chunks])
        chroma_store.add_chunks(
            uuid.uuid5(uuid.NAMESPACE_URL, name), EVAL_USER, name, chunks, vectors,
            doc_meta=meta, uploaded_at=FIXED_UPLOAD_TIME,
        )
        total += len(chunks)
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.write_text(json.dumps({"fingerprint": fingerprint, "n_chunks": total}))
    logger.info("index built | prefix=%s docs=%d chunks=%d", cfg.prefix, len(docs), total)
    return {"reused": False, "n_chunks": total, "prefix": cfg.prefix}


def git_sha() -> Optional[str]:
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None

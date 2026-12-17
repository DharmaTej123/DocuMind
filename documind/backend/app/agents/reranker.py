"""
Rerank node — reorders retrieved chunks with Cohere Rerank, which scores
query-chunk relevance far more accurately than raw vector distance (FR6).
Keeps only the top RERANK_KEEP chunks that actually go to synthesis.

The reranker is given the user's ORIGINAL question, not the keyword rewrite
used for retrieval: Cohere's reranker is trained on natural-language queries
and scores keyword strings lower.
"""
from app.core.config import get_settings

RERANK_KEEP = 3
RERANK_MODEL = "rerank-english-v3.0"


def _cohere_rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    """
    The only place that talks to Cohere: [(index into documents, relevance score)], best first.
    Kept separate so the evaluation harness can cache it (reruns would otherwise cost API
    calls and hit Cohere's rate limits).
    """
    import cohere

    client = cohere.Client(get_settings().cohere_api_key)
    response = client.rerank(model=RERANK_MODEL, query=query, documents=documents, top_n=top_n)
    return [(r.index, r.relevance_score) for r in response.results]


def rerank_node(state: dict) -> dict:
    # The reranker can't see conversation history, so use the self-contained
    # version of a follow-up ("and what tech did he use?" -> full question).
    query = state.get("standalone_question") or state["question"]
    candidates = state["retrieved_chunks"]

    if not candidates:
        trace_entry = {
            "stage": "rerank",
            "summary": "No candidates to rerank.",
            "detail": "retrieved_chunks was empty",
        }
        return {"reranked_chunks": [], "trace": state.get("trace", []) + [trace_entry]}

    settings = get_settings()

    # With rerank_debug on, ask Cohere to score EVERY candidate (same single
    # API call) so the full ranking can be inspected; we still keep RERANK_KEEP.
    top_n = len(candidates) if settings.rerank_debug else min(RERANK_KEEP, len(candidates))
    ranking = _cohere_rerank(query, [c["content"] for c in candidates], top_n)

    # --- TEMPORARY DEBUG (remove, or set RERANK_DEBUG=false) ---------------
    if settings.rerank_debug:
        print(f"\n===== RERANK DEBUG | query sent to Cohere: {query!r} | candidates={len(candidates)} =====")
        for position, (index, score) in enumerate(ranking, start=1):
            candidate = candidates[index]
            kept = "KEPT   " if position <= RERANK_KEEP else "dropped"
            print(f"\n#{position} [{kept}] Rank(index in retrieved list): {index}")
            print("Score:", repr(score))
            print("Source:", candidate["doc"], "|", candidate.get("section"), "| via:", candidate.get("retrieved_via", "vector"))
            print("Document:", candidate["content"][:500])
        print("===== END RERANK DEBUG =====\n", flush=True)
    # -----------------------------------------------------------------------

    reranked = []
    scores = []
    for index, score in ranking[:RERANK_KEEP]:
        chunk = candidates[index]
        reranked.append({**chunk, "relevance_score": score})
        scores.append(round(score, 3))

    trace_entry = {
        "stage": "rerank",
        "summary": f"Reranked {len(candidates)} candidates, kept top {len(reranked)}.",
        "detail": f"scores={scores}, dropped={len(candidates) - len(reranked)}",
    }

    return {
        "reranked_chunks": reranked,
        "trace": state.get("trace", []) + [trace_entry],
    }

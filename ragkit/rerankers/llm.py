from ..types import Chunk


def llm_reranker(chunks: list[Chunk], query: str, llm, top_k: int = 3) -> list[Chunk]:
    """
    Re-rank retrieved chunks using an LLM as a relevance judge.

    WHY RERANK?
    Vector similarity measures *semantic closeness* — two texts about
    similar topics will score high. But "similar topic" is not the same
    as "directly answers this specific question."

    Example: query = "What is the cancellation penalty?"
    - Chunk A (similarity 0.81): General info about subscriptions
    - Chunk B (similarity 0.79): Exact paragraph about cancellation fees

    Top-k retrieval picks A. The reranker sees both and picks B because
    it can actually *read* and *reason* about relevance.

    HOW IT WORKS:
    For each chunk, ask the LLM: "Does this passage answer the question?
    Score 1-10." Sort by score. This is called "LLM-as-judge" reranking.

    TRADE-OFF:
    1 LLM call per chunk. With 10 candidates, that's 10 LLM calls.
    Use a cheap/fast model (llama3-8b on Groq is free and fast enough).
    Only use reranking when answer quality matters more than speed/cost.

    BETTER ALTERNATIVE AT SCALE:
    Cross-encoder models (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2)
    are faster than LLM reranking and often better. But they require
    sentence-transformers. Use LLM reranking first; switch to
    cross-encoders when you have >1K queries/day.
    """
    scored = []

    for chunk in chunks:
        prompt = (
            f"Query: {query}\n\n"
            f"Passage:\n{chunk.text}\n\n"
            "On a scale of 1-10, how well does this passage answer the query?\n"
            "Respond with ONLY the number (e.g. 7). No explanation."
        )

        try:
            response = llm.complete(prompt)
            score = float(response.strip())
        except (ValueError, Exception):
            score = 0.0

        scored.append((chunk, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [chunk for chunk, _ in scored[:top_k]]

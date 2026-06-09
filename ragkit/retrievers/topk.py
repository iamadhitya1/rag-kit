from ..types import Chunk


def topk_retriever(
    store,
    query_embedding: list[float],
    top_k: int = 5,
    min_score: float = 0.0,
) -> list[Chunk]:
    """
    Retrieve the top_k most similar chunks above min_score.

    This is the default retrieval strategy and works well for most queries.

    min_score: discard chunks below this similarity threshold.
      - 0.0 = no filter (return whatever is closest, even if irrelevant)
      - 0.5 = only reasonably related content
      - 0.75 = only highly relevant content

    Start with 0.0 during development so you can see what's actually
    being retrieved. Tune upward once you know your typical score range.
    """
    results = store.search(query_embedding, top_k=top_k)
    return [chunk for chunk, score in results if score >= min_score]

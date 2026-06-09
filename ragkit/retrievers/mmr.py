import math
from ..types import Chunk


def mmr_retriever(
    store,
    query_embedding: list[float],
    top_k: int = 5,
    fetch_k: int = 20,
    lambda_mult: float = 0.5,
) -> list[Chunk]:
    """
    Maximal Marginal Relevance (MMR) retrieval — balances relevance with diversity.

    THE PROBLEM WITH PLAIN TOP-K:
    If your document repeats the same information in multiple chunks
    (e.g., a refund policy mentioned in 3 different sections), top-k
    will return all 3. You waste context window tokens on duplicates,
    and the LLM gets confused by repetition.

    HOW MMR FIXES THIS:
    MMR picks chunks one at a time. At each step it scores candidates by:
      score = lambda * similarity_to_query - (1 - lambda) * max_similarity_to_already_selected

    The second term *penalizes* chunks that are similar to ones you've
    already picked. This forces diversity: each selected chunk must
    contribute *new* information.

    lambda_mult controls the relevance/diversity trade-off:
      1.0 = pure relevance (same as top-k)
      0.0 = pure diversity (maximally different chunks)
      0.5 = balanced (recommended default)

    WHEN TO USE MMR:
    - Documents with repetitive content (legal docs, FAQs)
    - When you want to summarize a topic from multiple angles
    - When you notice the LLM repeating itself in answers

    fetch_k: how many candidates to pull from the store before re-ranking.
    Should be >> top_k to give MMR enough candidates to pick from.
    """
    candidates_with_scores = store.search(query_embedding, top_k=fetch_k)
    if not candidates_with_scores:
        return []

    candidates = [chunk for chunk, _ in candidates_with_scores]
    candidate_embeddings = [chunk.embedding for chunk in candidates]
    query_scores = [score for _, score in candidates_with_scores]

    selected_indices = []
    remaining_indices = list(range(len(candidates)))

    while len(selected_indices) < top_k and remaining_indices:
        best_idx = None
        best_score = float("-inf")

        for i in remaining_indices:
            relevance = query_scores[i]

            if not selected_indices:
                redundancy = 0.0
            else:
                # Penalize by similarity to already-selected chunks
                redundancy = max(
                    _cosine_similarity(candidate_embeddings[i], candidate_embeddings[j])
                    for j in selected_indices
                )

            mmr_score = lambda_mult * relevance - (1 - lambda_mult) * redundancy

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = i

        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)

    return [candidates[i] for i in selected_indices]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x ** 2 for x in a))
    mag_b = math.sqrt(sum(x ** 2 for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)

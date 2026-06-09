import math
from ..types import Chunk


class MemoryStore:
    """
    In-memory vector store using pure Python cosine similarity.
    No database, no API key. Perfect for development and small datasets.

    HOW VECTOR SEARCH WORKS:
    1. You store chunks alongside their embeddings (the list of floats).
    2. At query time, you embed the query string to get a query vector.
    3. You compute the cosine similarity between the query vector and
       every stored chunk's vector.
    4. You return the top-k chunks with the highest similarity scores.

    COSINE SIMILARITY:
    Measures the angle between two vectors. Score of 1.0 = identical
    direction (same meaning). Score of 0.0 = perpendicular (unrelated).
    Score of -1.0 = opposite directions (antonyms).

    For RAG retrieval, anything above 0.7 is usually a good match.

    LIMITATION:
    This store holds everything in RAM and does a linear scan for every
    query (O(n) per query). Fine for < 10K chunks. For production at
    scale, switch to SupabaseStore which uses an HNSW index (O(log n)).
    """

    def __init__(self):
        self._chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk]) -> None:
        """Store chunks. They must already have embeddings set."""
        for chunk in chunks:
            if not chunk.embedding:
                raise ValueError(
                    f"Chunk has no embedding. Run embedder.embed() before storing.\n"
                    f"Chunk text: {chunk.text[:80]}..."
                )
        self._chunks.extend(chunks)

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[tuple[Chunk, float]]:
        """
        Return top_k most similar chunks with their similarity scores.
        Returns list of (chunk, score) tuples, sorted by score descending.
        """
        scored = []
        for chunk in self._chunks:
            score = _cosine_similarity(query_embedding, chunk.embedding)
            scored.append((chunk, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks = []


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x ** 2 for x in a))
    mag_b = math.sqrt(sum(x ** 2 for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)

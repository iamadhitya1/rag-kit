from ..types import Chunk, Document


def semantic_chunker(
    doc: Document,
    embedder,
    breakpoint_threshold: float = 0.3,
) -> list[Chunk]:
    """
    Split text where the semantic meaning shifts significantly.

    This is the most advanced chunking strategy. Instead of splitting
    at fixed sizes or text boundaries, it embeds every sentence, then
    looks for places where adjacent sentences are semantically distant.
    Those "distance spikes" are the natural topic boundaries.

    HOW IT WORKS:
    1. Split text into sentences.
    2. Embed each sentence individually.
    3. Compute cosine distance between consecutive sentence embeddings.
    4. Where distance > breakpoint_threshold, start a new chunk.

    WHY THIS IS THE BEST STRATEGY:
    A chunk produced this way always covers exactly one coherent topic.
    Retrieval is cleaner because there's no noise from adjacent topics
    bleeding into the same chunk.

    TRADE-OFF:
    Requires embedding every sentence up front — ~2-5x more embedding calls
    than fixed or recursive chunking. Worth it for high-quality knowledge bases.
    Not worth it for real-time ingestion pipelines.

    breakpoint_threshold: distance above which a new chunk starts (0-1).
      Lower = more chunks, higher topic purity.
      Higher = fewer chunks, more context per chunk.
    """
    import math

    def cosine_distance(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        mag_a = math.sqrt(sum(x ** 2 for x in a))
        mag_b = math.sqrt(sum(x ** 2 for x in b))
        if mag_a == 0 or mag_b == 0:
            return 1.0
        return 1.0 - (dot / (mag_a * mag_b))

    # Split into sentences (simple heuristic — no NLTK dep)
    import re
    sentences = re.split(r"(?<=[.!?])\s+", doc.text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if len(sentences) <= 1:
        # Single sentence or empty doc — return as one chunk
        return [Chunk(text=doc.text, metadata={**doc.metadata, "source": doc.source, "chunk_index": 0, "total_chunks": 1, "strategy": "semantic"})]

    # Embed all sentences (one batch call)
    embeddings = embedder.embed_batch(sentences)

    # Find breakpoints where topic shifts
    chunk_texts = []
    current_sentences = [sentences[0]]

    for i in range(1, len(sentences)):
        dist = cosine_distance(embeddings[i - 1], embeddings[i])
        if dist > breakpoint_threshold:
            chunk_texts.append(" ".join(current_sentences))
            current_sentences = [sentences[i]]
        else:
            current_sentences.append(sentences[i])

    if current_sentences:
        chunk_texts.append(" ".join(current_sentences))

    chunks = []
    for idx, text in enumerate(chunk_texts):
        chunks.append(Chunk(
            text=text,
            metadata={
                **doc.metadata,
                "source": doc.source,
                "chunk_index": idx,
                "total_chunks": len(chunk_texts),
                "strategy": "semantic",
            },
        ))

    return chunks

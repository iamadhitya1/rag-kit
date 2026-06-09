from ..types import Chunk, Document


def fixed_chunker(doc: Document, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    """
    Split text into fixed-size character chunks with overlap.

    This is the simplest chunking strategy and a good baseline.

    chunk_size: how many characters per chunk
    overlap:    how many characters the next chunk shares with the previous one

    WHY overlap?
    Without overlap, a sentence that lands right at the boundary gets
    split mid-thought. The next chunk has no context for how that thought
    started. Overlap ensures every chunk starts with enough context to
    be independently meaningful when retrieved later.

    TRADE-OFF:
    Fixed chunking ignores sentence/paragraph boundaries. A chunk might
    start mid-sentence. Use recursive_chunker if that matters for your use case.

    Example (chunk_size=20, overlap=5):
      text  = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
      chunks = ["ABCDEFGHIJKLMNOPQRST", "PQRSTUVWXYZ"]
               overlap ↑ (PQRST repeated)
    """
    text = doc.text
    chunks = []
    start = 0
    idx = 0

    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]

        chunks.append(Chunk(
            text=chunk_text,
            metadata={
                **doc.metadata,
                "source": doc.source,
                "chunk_index": idx,
                "char_start": start,
                "char_end": end,
                "strategy": "fixed",
            },
        ))

        start += chunk_size - overlap
        idx += 1

    # Backfill total_chunks now that we know it
    for c in chunks:
        c.metadata["total_chunks"] = len(chunks)

    return chunks

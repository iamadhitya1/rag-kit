from ..types import Chunk, Document


def recursive_chunker(
    doc: Document,
    chunk_size: int = 500,
    overlap: int = 50,
    separators: list[str] | None = None,
) -> list[Chunk]:
    """
    Split text by trying progressively smaller separators until chunks fit.

    This is what LangChain's RecursiveCharacterTextSplitter does — built
    from scratch here so you understand it without the abstraction tax.

    HOW IT WORKS:
    1. Try splitting on "\n\n" (paragraphs) first.
    2. If any piece is still > chunk_size, split that piece on "\n" (lines).
    3. Still too big? Split on ". " (sentences).
    4. Still too big? Split on " " (words).
    5. Still too big? Hard-split by character (same as fixed_chunker).

    WHY THIS IS BETTER THAN FIXED:
    Chunks respect natural text boundaries — a paragraph, a section, a sentence.
    These boundaries matter because embedding models assign meaning to coherent
    units of text. A chunk that ends mid-sentence produces a "confused" embedding
    that retrieves poorly.

    WHY NOT JUST USE SENTENCE SPLITTERS?
    Sentence splitters (spaCy, NLTK) are accurate but slow and add heavy deps.
    Recursive splitting is a fast, good-enough approximation that works for 90%
    of real documents.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(text: str, sep_list: list[str]) -> list[str]:
        if not sep_list or len(text) <= chunk_size:
            return [text] if text.strip() else []

        sep = sep_list[0]
        if sep == "":
            # Last resort: hard character split
            return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]

        pieces = text.split(sep)
        results = []
        current = ""

        for piece in pieces:
            candidate = current + (sep if current else "") + piece
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    results.append(current)
                # piece itself might be too large — recurse with next separator
                if len(piece) > chunk_size:
                    results.extend(_split(piece, sep_list[1:]))
                    current = ""
                else:
                    current = piece

        if current:
            results.append(current)

        return results

    raw_chunks = _split(doc.text, separators)

    # Apply overlap: prepend tail of previous chunk to current chunk
    final_texts = []
    for i, text in enumerate(raw_chunks):
        if i == 0 or overlap == 0:
            final_texts.append(text)
        else:
            tail = raw_chunks[i - 1][-overlap:]
            final_texts.append(tail + text)

    chunks = []
    for idx, text in enumerate(final_texts):
        if not text.strip():
            continue
        chunks.append(Chunk(
            text=text,
            metadata={
                **doc.metadata,
                "source": doc.source,
                "chunk_index": idx,
                "strategy": "recursive",
            },
        ))

    for c in chunks:
        c.metadata["total_chunks"] = len(chunks)

    return chunks

class OpenAIEmbedder:
    """
    Embed text using OpenAI's text-embedding-3-small model.

    WHY EMBEDDINGS?
    An embedding is a list of numbers (a vector) that represents the
    *meaning* of a piece of text. Two texts with similar meaning will
    have vectors that point in roughly the same direction in high-dimensional
    space. This is what makes semantic search possible — we compare vectors
    instead of matching keywords.

    text-embedding-3-small:
    - 1536 dimensions (each embedding is a list of 1536 floats)
    - ~$0.00002 per 1K tokens (~free for most use cases)
    - Strong multilingual support
    - Deterministic: same text always produces the same vector

    WHY NOT text-embedding-3-large?
    3072 dimensions = 2x storage, 5x cost. For most RAG applications
    small is indistinguishable from large in retrieval quality.
    Use large only for high-precision legal/medical retrieval.

    Requires: pip install rag-kit[openai]
    """

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "OpenAI embeddings require the openai package:\n"
                "  pip install rag-kit[openai]"
            )
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def embed(self, text: str) -> list[float]:
        """Embed a single string. Returns a list of floats."""
        response = self.client.embeddings.create(
            input=[text],
            model=self.model,
        )
        return response.data[0].embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed multiple strings in one API call.

        Always prefer batch over calling embed() in a loop.
        One API call with 100 texts costs the same in latency as one text.
        """
        response = self.client.embeddings.create(
            input=texts,
            model=self.model,
        )
        # OpenAI guarantees results are in the same order as inputs
        return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]

class LocalEmbedder:
    """
    Embed text using a local sentence-transformers model. No API key needed.

    WHY USE LOCAL EMBEDDINGS?
    - Zero cost: runs entirely on your machine
    - Privacy: your text never leaves your infrastructure
    - Offline: works without internet

    BEST FREE MODELS:
    - "all-MiniLM-L6-v2"   : 384 dims, very fast, good quality. Default.
    - "all-mpnet-base-v2"  : 768 dims, slower, better quality.
    - "BAAI/bge-small-en"  : 384 dims, state-of-art for retrieval tasks.

    TRADE-OFF vs OpenAI:
    Local models are 10-30% weaker on retrieval benchmarks than
    text-embedding-3-small, but for most RAG use cases the difference
    is invisible to end users. The free + private benefits usually win.

    Requires: pip install rag-kit[local]
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "Local embeddings require sentence-transformers:\n"
                "  pip install rag-kit[local]"
            )
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> list[float]:
        return self.model.encode(text).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts).tolist()

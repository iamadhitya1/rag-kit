"""
Integration tests using stub embedder + generator — no API keys needed.
"""
import math
from ragkit import RAGPipeline, QueryResult
from ragkit.types import Chunk


class StubEmbedder:
    """Returns deterministic fake embeddings based on text hash."""
    def embed(self, text: str) -> list[float]:
        h = hash(text) % 1000
        v = [math.sin(h + i) for i in range(8)]
        mag = math.sqrt(sum(x**2 for x in v))
        return [x / mag for x in v]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class StubGenerator:
    def complete(self, prompt: str) -> str:
        return "5"

    def generate(self, query: str, chunks: list[Chunk], system: str = "") -> str:
        return f"Stub answer for: {query}"


def test_ingest_and_query():
    rag = RAGPipeline(embedder=StubEmbedder(), generator=StubGenerator())
    n = rag.ingest_text("The refund policy allows returns within 7 days.", source_label="policy.txt")
    assert n >= 1

    result = rag.query("refund policy")
    assert isinstance(result, QueryResult)
    assert result.answer
    assert len(result.sources) >= 1


def test_no_match_returns_graceful_message():
    rag = RAGPipeline(embedder=StubEmbedder(), generator=StubGenerator(), min_score=0.9999)
    rag.ingest_text("Some unrelated content.")

    result = rag.query("totally unrelated question")
    # With min_score=0.9999, nothing should match — pipeline should handle gracefully
    assert isinstance(result, QueryResult)


def test_multiple_sources():
    rag = RAGPipeline(embedder=StubEmbedder(), generator=StubGenerator())
    rag.ingest_text("Source A content about pricing.", source_label="pricing.txt")
    rag.ingest_text("Source B content about shipping.", source_label="shipping.txt")

    result = rag.query("pricing")
    assert result.sources
    sources = {c.metadata.get("source") for c in result.sources}
    assert len(sources) >= 1  # at least one source used


def test_mmr_retriever():
    rag = RAGPipeline(embedder=StubEmbedder(), generator=StubGenerator(), retriever="mmr", top_k=3)
    for i in range(10):
        rag.ingest_text(f"Chunk {i}: content about topic {i % 3}.", source_label=f"doc{i}.txt")

    result = rag.query("topic")
    assert isinstance(result, QueryResult)
    assert len(result.sources) <= 3

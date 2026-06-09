"""
rag-kit — Build production RAG pipelines without the abstraction tax.

Quick start:
    from ragkit import RAGPipeline
    from ragkit.embedders import OpenAIEmbedder
    from ragkit.generators import GroqGenerator

    rag = RAGPipeline(
        embedder=OpenAIEmbedder(api_key="sk-..."),
        generator=GroqGenerator(api_key="gsk_..."),
    )
    rag.ingest("docs/handbook.pdf")
    result = rag.query("What is the vacation policy?")
    print(result.answer)
"""

from .pipeline import RAGPipeline
from .types import Chunk, Document, QueryResult

__version__ = "0.1.0"
__all__ = ["RAGPipeline", "Chunk", "Document", "QueryResult"]

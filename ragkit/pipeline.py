from pathlib import Path
from .types import Document, Chunk, QueryResult
from .loaders import load_text, load_pdf, load_url
from .chunkers import fixed_chunker, recursive_chunker, semantic_chunker
from .stores import MemoryStore
from .retrievers import topk_retriever, mmr_retriever


class RAGPipeline:
    """
    The main entry point. Wires together loader → chunker → embedder → store → retriever → generator.

    FULL RAG PIPELINE EXPLAINED:

    ┌─────────────┐    ┌──────────┐    ┌──────────┐    ┌───────────┐
    │   Document  │───▶│  Chunker │───▶│ Embedder │───▶│   Store   │
    │ (PDF/TXT/URL│    │          │    │          │    │(RAM/pgvec)│
    └─────────────┘    └──────────┘    └──────────┘    └───────────┘
                                                              │
    ┌─────────────┐    ┌──────────┐    ┌──────────┐          │
    │   Answer    │◀───│Generator │◀───│ Retriever│◀─────────┘
    │             │    │  (LLM)   │    │ (search) │
    └─────────────┘    └──────────┘    └──────────┘

    INGESTION (done once per document):
    1. Load: read the file/URL into a Document
    2. Chunk: split into overlapping pieces (Chunks)
    3. Embed: convert each chunk's text into a vector
    4. Store: save (text, vector, metadata) to the vector DB

    QUERY (done for every user question):
    5. Embed the query
    6. Retrieve: find chunks whose vectors are closest to the query vector
    7. (Optional) Rerank: re-score chunks for precise relevance
    8. Generate: feed chunks + question to the LLM, get an answer
    """

    def __init__(
        self,
        embedder,
        generator,
        store=None,
        chunker: str = "recursive",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        retriever: str = "topk",
        top_k: int = 5,
        min_score: float = 0.0,
        reranker=None,
    ):
        """
        embedder  : an OpenAIEmbedder or LocalEmbedder instance
        generator : a GroqGenerator, OpenAIGenerator, or AnthropicGenerator instance
        store     : MemoryStore() (default) or SupabaseStore(...) for persistence
        chunker   : "fixed" | "recursive" | "semantic"
        retriever : "topk" | "mmr"
        reranker  : optional llm_reranker function (pass the generator itself)
        """
        self.embedder = embedder
        self.generator = generator
        self.store = store or MemoryStore()
        self.chunker = chunker
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retriever = retriever
        self.top_k = top_k
        self.min_score = min_score
        self.reranker = reranker

    # ─── INGESTION ────────────────────────────────────────────────────────────

    def ingest(self, source: str) -> int:
        """
        Load, chunk, embed, and store a document.

        source: file path (PDF or text), URL, or raw text string.
        Returns the number of chunks stored.

        You can call ingest() multiple times to build up a knowledge base
        from many documents. All chunks are searched together at query time.
        """
        doc = self._load(source)
        chunks = self._chunk(doc)
        self._embed_chunks(chunks)
        self.store.add(chunks)
        return len(chunks)

    def ingest_text(self, text: str, source_label: str = "raw") -> int:
        """Ingest a raw string directly (no file needed)."""
        doc = Document(text=text, source=source_label)
        chunks = self._chunk(doc)
        self._embed_chunks(chunks)
        self.store.add(chunks)
        return len(chunks)

    # ─── QUERYING ─────────────────────────────────────────────────────────────

    def query(self, question: str) -> QueryResult:
        """
        Ask a question against all ingested documents.

        Returns a QueryResult with:
          .answer  — the LLM's response, grounded in retrieved chunks
          .sources — the chunks that were used (show these as citations)
        """
        query_embedding = self.embedder.embed(question)
        retrieved = self._retrieve(query_embedding, question)

        if not retrieved:
            return QueryResult(
                answer="I couldn't find relevant information to answer this question.",
                sources=[],
            )

        answer = self.generator.generate(query=question, chunks=retrieved)
        return QueryResult(answer=answer, sources=retrieved)

    # ─── INTERNAL ─────────────────────────────────────────────────────────────

    def _load(self, source: str) -> Document:
        if source.startswith("http://") or source.startswith("https://"):
            return load_url(source)

        path = Path(source)
        if path.suffix.lower() == ".pdf":
            return load_pdf(source)

        if path.exists():
            return load_text(source)

        # Treat as raw text if not a valid path
        return Document(text=source, source="raw")

    def _chunk(self, doc: Document) -> list[Chunk]:
        if self.chunker == "fixed":
            return fixed_chunker(doc, self.chunk_size, self.chunk_overlap)
        elif self.chunker == "semantic":
            return semantic_chunker(doc, self.embedder)
        else:
            return recursive_chunker(doc, self.chunk_size, self.chunk_overlap)

    def _embed_chunks(self, chunks: list[Chunk]) -> None:
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_batch(texts)
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

    def _retrieve(self, query_embedding: list[float], query: str) -> list[Chunk]:
        if self.retriever == "mmr":
            chunks = mmr_retriever(self.store, query_embedding, top_k=self.top_k)
        else:
            chunks = topk_retriever(self.store, query_embedding, self.top_k, self.min_score)

        if self.reranker and chunks:
            from .rerankers import llm_reranker
            chunks = llm_reranker(chunks, query, self.generator, top_k=min(3, len(chunks)))

        return chunks

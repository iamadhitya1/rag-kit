import json
from ..types import Chunk


SETUP_SQL = """
-- Run this once in your Supabase SQL editor before using SupabaseStore.

-- Enable the pgvector extension (free on all Supabase plans)
create extension if not exists vector;

-- Create the chunks table
create table if not exists ragkit_chunks (
    id          bigserial primary key,
    text        text not null,
    embedding   vector(1536),     -- change to 384 for local/MiniLM embeddings
    metadata    jsonb default '{}'
);

-- Create an HNSW index for fast approximate nearest-neighbor search.
-- HNSW = Hierarchical Navigable Small World graph.
-- WHY HNSW over IVFFlat?
-- IVFFlat requires a training step and degrades with new data.
-- HNSW builds incrementally, no training needed, better recall at same speed.
create index if not exists ragkit_embedding_idx
    on ragkit_chunks
    using hnsw (embedding vector_cosine_ops)
    with (m = 16, ef_construction = 64);

-- The match_chunks function uses pgvector's <=> operator (cosine distance).
-- We expose it as a Postgres function so the Supabase Python client can call it via RPC.
create or replace function match_chunks(
    query_embedding vector(1536),
    match_count     int default 5,
    filter          jsonb default '{}'
)
returns table (
    id       bigint,
    text     text,
    metadata jsonb,
    similarity float
)
language sql stable
as $$
    select
        id,
        text,
        metadata,
        1 - (embedding <=> query_embedding) as similarity
    from ragkit_chunks
    where metadata @> filter
    order by embedding <=> query_embedding
    limit match_count;
$$;
"""


class SupabaseStore:
    """
    Production vector store backed by Supabase + pgvector.

    WHY SUPABASE OVER PINECONE / WEAVIATE?
    - You already pay for Supabase (your auth + DB)
    - pgvector runs inside Postgres — your vectors live next to your app data
    - No extra service to manage, no extra API key, no extra bill
    - HNSW index gives sub-10ms retrieval for millions of vectors

    WHEN TO USE A DEDICATED VECTOR DB (Pinecone, Qdrant):
    - > 10M vectors AND you need <5ms P99 latency
    - Multi-tenant with per-tenant vector isolation
    - Hybrid search (vector + BM25 keyword) at scale
    For 99% of SaaS apps, pgvector is the right call.

    SETUP:
    Run SETUP_SQL (printed in ragkit.stores.supabase.SETUP_SQL) once in your
    Supabase SQL editor before using this store.

    Requires: pip install rag-kit[supabase]
    """

    def __init__(self, url: str, key: str, table: str = "ragkit_chunks"):
        try:
            from supabase import create_client
        except ImportError:
            raise ImportError(
                "Supabase store requires the supabase package:\n"
                "  pip install rag-kit[supabase]"
            )
        self.client = create_client(url, key)
        self.table = table

    def add(self, chunks: list[Chunk]) -> None:
        """Upsert chunks into Supabase. Chunks must have embeddings."""
        rows = []
        for chunk in chunks:
            if not chunk.embedding:
                raise ValueError(f"Chunk missing embedding: {chunk.text[:80]}")
            rows.append({
                "text": chunk.text,
                "embedding": chunk.embedding,
                "metadata": chunk.metadata,
            })

        # Batch insert in chunks of 100 to stay under Supabase request size limits
        for i in range(0, len(rows), 100):
            self.client.table(self.table).insert(rows[i : i + 100]).execute()

    def search(self, query_embedding: list[float], top_k: int = 5, filter: dict | None = None) -> list[tuple[Chunk, float]]:
        """
        Run approximate nearest-neighbor search via the match_chunks RPC function.

        filter: optional metadata filter, e.g. {"source": "report.pdf"}
        Only chunks whose metadata contains all filter keys/values are returned.
        """
        result = self.client.rpc(
            "match_chunks",
            {
                "query_embedding": query_embedding,
                "match_count": top_k,
                "filter": filter or {},
            },
        ).execute()

        output = []
        for row in result.data:
            chunk = Chunk(
                text=row["text"],
                embedding=[],  # not returned from DB to save bandwidth
                metadata=row["metadata"],
            )
            output.append((chunk, row["similarity"]))

        return output

    def count(self) -> int:
        result = self.client.table(self.table).select("id", count="exact").execute()
        return result.count or 0

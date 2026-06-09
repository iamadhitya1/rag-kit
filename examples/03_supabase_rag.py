"""
Example 3: Persistent RAG with Supabase pgvector.

What you'll learn:
  - Setting up pgvector on Supabase (free tier works)
  - Ingesting once, querying many times (vectors persist across restarts)
  - Filtering retrieved chunks by source document

SETUP:
  1. Create a Supabase project at supabase.com (free)
  2. Go to SQL Editor and paste the SQL from:
       python -c "from ragkit.stores.supabase import SETUP_SQL; print(SETUP_SQL)"
  3. Run it. Creates the ragkit_chunks table + HNSW index + match_chunks function.
  4. Get your URL and anon key from Project Settings > API.

Run:
  pip install rag-kit[openai,groq,supabase,pdf]
  export OPENAI_API_KEY=sk-...
  export GROQ_API_KEY=gsk_...
  export SUPABASE_URL=https://xxxx.supabase.co
  export SUPABASE_KEY=eyJ...
  python examples/03_supabase_rag.py
"""

import os
from ragkit import RAGPipeline
from ragkit.embedders import OpenAIEmbedder
from ragkit.generators import GroqGenerator
from ragkit.stores import SupabaseStore

store = SupabaseStore(
    url=os.environ["SUPABASE_URL"],
    key=os.environ["SUPABASE_KEY"],
)

rag = RAGPipeline(
    embedder=OpenAIEmbedder(api_key=os.environ["OPENAI_API_KEY"]),
    generator=GroqGenerator(api_key=os.environ["GROQ_API_KEY"]),
    store=store,
)

# Only ingest if the store is empty (safe to re-run)
if store.count() == 0:
    print("Empty store — ingesting documents...")
    rag.ingest("docs/employee-handbook.pdf")
    rag.ingest("docs/hr-policy.pdf")
    print(f"Done. {store.count()} chunks in Supabase.")
else:
    print(f"Store already has {store.count()} chunks. Skipping ingestion.")

result = rag.query("What is the work-from-home policy?")
print("\nAnswer:", result.answer)

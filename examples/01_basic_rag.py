"""
Example 1: The simplest possible RAG pipeline.

What you'll learn:
  - How ingest() works end to end
  - How query() returns grounded answers
  - How to show citations to the user

Run:
  pip install rag-kit[openai,groq]
  export OPENAI_API_KEY=sk-...
  export GROQ_API_KEY=gsk_...
  python examples/01_basic_rag.py
"""

import os
from ragkit import RAGPipeline
from ragkit.embedders import OpenAIEmbedder
from ragkit.generators import GroqGenerator

rag = RAGPipeline(
    embedder=OpenAIEmbedder(api_key=os.environ["OPENAI_API_KEY"]),
    generator=GroqGenerator(api_key=os.environ["GROQ_API_KEY"]),
)

# Ingest: you can pass a file path, URL, or raw text string
chunks_stored = rag.ingest_text(
    """
    Rewrite Labs refund policy:
    All purchases are final. We do not offer refunds after 7 days of purchase.
    Within 7 days, contact support@rewritelabs.com for a full refund.
    Subscription cancellations take effect at the end of the billing period.

    Rewrite Labs pricing:
    Pro Monthly: ₹399/month
    Pro Yearly: ₹2,999/year (save 37%)
    Enterprise: contact sales
    """,
    source_label="refund-policy.txt",
)

print(f"Ingested {chunks_stored} chunks.\n")

# Query
result = rag.query("Can I get a refund after 10 days?")

print("Answer:", result.answer)
print()
print("Sources used:")
for i, chunk in enumerate(result.sources, 1):
    print(f"  [{i}] {chunk.metadata.get('source')} — \"{chunk.text[:80].strip()}...\"")

"""
Example 4: Advanced retrieval — MMR diversity + LLM reranking.

What you'll learn:
  - When and why to use MMR over plain top-k
  - How LLM reranking improves answer precision
  - How to compare retrieval strategies side by side

Run:
  pip install rag-kit[openai,groq]
  export OPENAI_API_KEY=sk-...
  export GROQ_API_KEY=gsk_...
  python examples/04_mmr_and_reranking.py
"""

import os
from ragkit import RAGPipeline
from ragkit.embedders import OpenAIEmbedder
from ragkit.generators import GroqGenerator

embedder = OpenAIEmbedder(api_key=os.environ["OPENAI_API_KEY"])
generator = GroqGenerator(api_key=os.environ["GROQ_API_KEY"])

DOC = """
Cancellation policy: Subscriptions can be cancelled at any time.
Cancellations take effect at the end of the current billing period.
After cancellation, you retain access until the period ends.

Refund policy: We offer full refunds within 7 days of purchase.
After 7 days, no refunds are issued.
Contact support@example.com for refund requests.

Cancellation vs Refund: Cancelling stops future charges.
A refund returns money already charged. These are different actions.
Cancellations do not automatically trigger refunds.

Payment methods: We accept all major credit cards and UPI.
Payments are processed securely via Razorpay.
We do not store your card details.

Subscription plans: Monthly at ₹399, Yearly at ₹2,999.
The yearly plan saves 37% compared to monthly.
"""

# Strategy 1: plain top-k (may return duplicate/redundant chunks)
rag_topk = RAGPipeline(embedder=embedder, generator=generator, retriever="topk", top_k=4)
rag_topk.ingest_text(DOC)

# Strategy 2: MMR (diverse chunks — good when doc has repetitive content)
rag_mmr = RAGPipeline(embedder=embedder, generator=generator, retriever="mmr", top_k=4)
rag_mmr.ingest_text(DOC)

# Strategy 3: top-k + reranking (most precise, more LLM calls)
rag_rerank = RAGPipeline(embedder=embedder, generator=generator, retriever="topk", top_k=8, reranker=True)
rag_rerank.ingest_text(DOC)

query = "What happens if I cancel? Do I get my money back?"

print("=" * 60)
print(f"Query: {query}")
print("=" * 60)

for name, pipeline in [("Top-K", rag_topk), ("MMR", rag_mmr), ("Top-K + Rerank", rag_rerank)]:
    result = pipeline.query(query)
    print(f"\n[{name}]")
    print(result.answer)
    print(f"  ({len(result.sources)} source chunks used)")

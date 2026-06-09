"""
Example 2: Chat with a PDF document.

What you'll learn:
  - PDF ingestion and text extraction
  - Building a simple interactive chat loop
  - Printing sources as citations

Run:
  pip install rag-kit[openai,groq,pdf]
  export OPENAI_API_KEY=sk-...
  export GROQ_API_KEY=gsk_...
  python examples/02_chat_with_pdf.py path/to/your.pdf
"""

import os
import sys
from ragkit import RAGPipeline
from ragkit.embedders import OpenAIEmbedder
from ragkit.generators import GroqGenerator

if len(sys.argv) < 2:
    print("Usage: python 02_chat_with_pdf.py <path_to_pdf>")
    sys.exit(1)

pdf_path = sys.argv[1]

print(f"Loading {pdf_path}...")
rag = RAGPipeline(
    embedder=OpenAIEmbedder(api_key=os.environ["OPENAI_API_KEY"]),
    generator=GroqGenerator(api_key=os.environ["GROQ_API_KEY"], model="llama3-70b-8192"),
    chunker="recursive",
    chunk_size=600,
    chunk_overlap=80,
    top_k=4,
)

n = rag.ingest(pdf_path)
print(f"Ready. Indexed {n} chunks from {pdf_path}.\n")
print("Ask anything. Type 'quit' to exit.\n")

while True:
    question = input("You: ").strip()
    if question.lower() in ("quit", "exit", "q"):
        break
    if not question:
        continue

    result = rag.query(question)
    print(f"\nAssistant: {result.answer}\n")

    if result.sources:
        print("Sources:")
        for i, chunk in enumerate(result.sources, 1):
            page = chunk.metadata.get("chunk_index", "?")
            print(f"  [{i}] chunk #{page}: {chunk.text[:100].strip()}...")
    print()

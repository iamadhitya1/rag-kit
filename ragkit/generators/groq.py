from ..types import Chunk


DEFAULT_SYSTEM = (
    "You are a helpful assistant. Answer questions using ONLY the provided context. "
    "If the context does not contain enough information to answer, say so clearly. "
    "Never make up information. Cite which part of the context supports your answer."
)


class GroqGenerator:
    """
    Generate answers using Groq's LLM API (free tier available).

    WHY GROQ?
    Groq runs LLMs on custom LPU hardware — the fastest inference available.
    llama3-8b-8192 is free and generates ~800 tokens/second. For a RAG
    app, this means near-instant responses even with large context.

    RECOMMENDED MODELS ON GROQ:
    - "llama3-8b-8192"    : Fast, free, good for most RAG tasks
    - "llama3-70b-8192"   : Smarter, still fast, for complex reasoning
    - "mixtral-8x7b-32768": 32K context window — use for large document RAG

    THE PROMPT STRUCTURE:
    Good RAG generation prompts have three parts:
    1. System message: tells the LLM to only use the context, not hallucinate
    2. Context block: the retrieved chunks, formatted clearly
    3. User question: what the user actually asked

    WHY "use only the context"?
    Without this instruction, the LLM will blend retrieved facts with its
    training knowledge. Sometimes that's fine; often it hallucinates
    confidently. The instruction forces groundedness.

    Requires: pip install rag-kit[groq]
    """

    def __init__(self, api_key: str, model: str = "llama3-8b-8192"):
        try:
            from groq import Groq
        except ImportError:
            raise ImportError(
                "Groq generator requires the groq package:\n"
                "  pip install rag-kit[groq]"
            )
        self.client = Groq(api_key=api_key)
        self.model = model

    def complete(self, prompt: str) -> str:
        """Simple single-turn completion. Used by the reranker."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content or ""

    def generate(self, query: str, chunks: list[Chunk], system: str = DEFAULT_SYSTEM) -> str:
        """
        Generate an answer from retrieved chunks.

        Formats chunks into a numbered context block, then asks the LLM.
        Numbered sources make it easy for the LLM to cite them in the answer.
        """
        context = _format_context(chunks)

        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,  # deterministic — RAG answers should not be "creative"
        )
        return response.choices[0].message.content or ""


def _format_context(chunks: list[Chunk]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.metadata.get("source", "unknown")
        parts.append(f"[{i}] (source: {source})\n{chunk.text}")
    return "\n\n---\n\n".join(parts)

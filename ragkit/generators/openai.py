from .groq import DEFAULT_SYSTEM, _format_context
from ..types import Chunk


class OpenAIGenerator:
    """
    Generate answers using OpenAI's GPT models.

    WHEN TO USE GPT-4o OVER LLAMA3?
    - Complex multi-hop reasoning ("Based on section 3 AND section 7...")
    - Code generation from retrieved docs
    - When answer accuracy matters more than cost/speed

    gpt-4o-mini is a good middle ground: smarter than llama3-8b,
    cheaper than gpt-4o, fast enough for most SaaS use cases.

    Requires: pip install rag-kit[openai]
    """

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install rag-kit[openai]")
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def complete(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content or ""

    def generate(self, query: str, chunks: list[Chunk], system: str = DEFAULT_SYSTEM) -> str:
        context = _format_context(chunks)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
            temperature=0,
        )
        return response.choices[0].message.content or ""

from .groq import DEFAULT_SYSTEM, _format_context
from ..types import Chunk


class AnthropicGenerator:
    """
    Generate answers using Anthropic's Claude models.

    WHEN TO USE CLAUDE?
    Claude excels at long-context RAG (up to 200K tokens on claude-3-5-sonnet).
    If your use case requires ingesting entire codebases, books, or massive
    policy documents into context, Claude is the right choice.

    claude-haiku-3-5: Fast + cheap, comparable to GPT-4o-mini.
    claude-sonnet-4-6: Best for complex reasoning, large context.

    Requires: pip install rag-kit[anthropic]
    """

    def __init__(self, api_key: str, model: str = "claude-haiku-4-5-20251001"):
        try:
            import anthropic
        except ImportError:
            raise ImportError("pip install rag-kit[anthropic]")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def complete(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    def generate(self, query: str, chunks: list[Chunk], system: str = DEFAULT_SYSTEM) -> str:
        context = _format_context(chunks)
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
        )
        return response.content[0].text

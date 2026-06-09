from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """A single piece of a document after splitting."""
    text: str
    embedding: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # metadata carries: source, chunk_index, total_chunks, char_start, char_end


@dataclass
class Document:
    """Raw loaded document before chunking."""
    text: str
    source: str  # file path, URL, or "raw"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryResult:
    """What you get back from rag.query()."""
    answer: str
    sources: list[Chunk]
    # sources lets you show citations to the user

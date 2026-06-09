from pathlib import Path
from ..types import Document


def load_text(source: str) -> Document:
    """
    Load a plain text or markdown file.

    Why a loader layer at all?
    Every source type (PDF, URL, raw text) needs to become a single
    Document object before chunking. The loader handles the I/O so
    the rest of the pipeline only ever sees Document objects.
    """
    path = Path(source)
    text = path.read_text(encoding="utf-8")
    return Document(text=text, source=source, metadata={"type": "text"})

from ragkit.types import Document
from ragkit.chunkers import fixed_chunker, recursive_chunker


def make_doc(text: str) -> Document:
    return Document(text=text, source="test")


def test_fixed_chunker_basic():
    doc = make_doc("A" * 1000)
    chunks = fixed_chunker(doc, chunk_size=200, overlap=20)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)
    # Overlap: second chunk should start with tail of first
    assert chunks[1].text[:20] == chunks[0].text[-20:]


def test_fixed_chunker_short_doc():
    doc = make_doc("hello world")
    chunks = fixed_chunker(doc, chunk_size=500, overlap=50)
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"


def test_fixed_chunker_metadata():
    doc = make_doc("A" * 600)
    chunks = fixed_chunker(doc, chunk_size=200, overlap=0)
    assert chunks[0].metadata["chunk_index"] == 0
    assert all(c.metadata["total_chunks"] == len(chunks) for c in chunks)
    assert all(c.metadata["source"] == "test" for c in chunks)


def test_recursive_chunker_respects_paragraphs():
    doc = make_doc("Paragraph one.\n\nParagraph two.\n\nParagraph three.")
    chunks = recursive_chunker(doc, chunk_size=500, overlap=0)
    # All text fits in one chunk — should not split
    assert len(chunks) == 1


def test_recursive_chunker_splits_long_text():
    long_text = "word " * 500  # 2500 chars
    doc = make_doc(long_text)
    chunks = recursive_chunker(doc, chunk_size=200, overlap=20)
    assert len(chunks) > 1


def test_recursive_chunker_metadata():
    doc = make_doc("Hello world. " * 200)
    chunks = recursive_chunker(doc, chunk_size=100, overlap=10)
    assert all(c.metadata["strategy"] == "recursive" for c in chunks)

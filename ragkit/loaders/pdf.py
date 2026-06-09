from ..types import Document


def load_pdf(source: str) -> Document:
    """
    Load a PDF file and extract its text.

    Requires: pip install rag-kit[pdf]  (pulls in pypdf)

    Why pypdf and not pdfminer or PyMuPDF?
    pypdf is pure Python, zero C deps, works on every OS including
    Vercel serverless. Trade-off: slower on large scanned PDFs.
    For scanned docs you'd add OCR (pytesseract) on top — out of scope here.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError(
            "PDF support requires pypdf. Install it with:\n"
            "  pip install rag-kit[pdf]"
        )

    reader = PdfReader(source)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)

    full_text = "\n\n".join(pages)
    return Document(
        text=full_text,
        source=source,
        metadata={"type": "pdf", "pages": len(reader.pages)},
    )

from ..types import Document


def load_url(url: str) -> Document:
    """
    Fetch a webpage and extract its readable text.

    Requires: pip install rag-kit[url]  (pulls in httpx + beautifulsoup4)

    Why strip HTML? You don't want your LLM reasoning about <div> tags.
    The goal is clean prose the embedder can turn into meaningful vectors.
    """
    try:
        import httpx
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError(
            "URL loading requires httpx and beautifulsoup4. Install with:\n"
            "  pip install rag-kit[url]"
        )

    response = httpx.get(url, follow_redirects=True, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove noise that adds no semantic value
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    # Collapse runs of blank lines
    lines = [l for l in text.splitlines() if l.strip()]
    clean = "\n".join(lines)

    return Document(
        text=clean,
        source=url,
        metadata={"type": "url", "status_code": response.status_code},
    )

"""Build the document corpus for the in-memory vector store.

The original setup read from a pre-ingested Couchbase collection. Here we
instead fetch the Couchbase documentation pages that cover the evaluation
questions, keep only the main article text, and cache it under
``corpus/`` so later runs work offline and stay reproducible.
"""

from html.parser import HTMLParser
from pathlib import Path

import httpx
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CORPUS_DIR = Path(__file__).parent / "corpus"

# One or more pages per question in create_dataset.example_questions,
# plus a few neighbouring pages that act as distractors for retrieval.
SOURCE_URLS = [
    "https://docs.couchbase.com/operator/current/overview.html",
    "https://docs.couchbase.com/python-sdk/current/hello-world/start-using-sdk.html",
    "https://docs.couchbase.com/python-sdk/current/howtos/error-handling.html",
    "https://docs.couchbase.com/python-sdk/current/ref/error-codes.html",
    "https://docs.couchbase.com/python-sdk/current/howtos/full-text-searching-with-sdk.html",
    "https://docs.couchbase.com/python-sdk/current/howtos/vector-searching-with-sdk.html",
    "https://docs.couchbase.com/cloud/clusters/allow-ip-address.html",
    "https://docs.couchbase.com/server/7.6/introduction/whats-new.html",
    "https://docs.couchbase.com/server/current/learn/data/expiration.html",
    "https://docs.couchbase.com/cloud/management-api-guide/management-api-start.html",
    "https://docs.couchbase.com/cloud/vector-search/create-vector-search-index-ui.html",
    "https://docs.couchbase.com/server/current/search/create-quick-index.html",
    "https://docs.couchbase.com/server/current/tools/cbimport-csv.html",
]


class _ArticleText(HTMLParser):
    """Collect the visible text inside the page's <article> element."""

    SKIP = {"script", "style", "nav", "header", "footer", "aside"}
    BLOCK = {"p", "div", "li", "pre", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br", "dt", "dd"}

    def __init__(self):
        super().__init__()
        self.article_depth = 0
        self.skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "article":
            self.article_depth += 1
        elif self.article_depth and tag in self.SKIP:
            self.skip_depth += 1
        if self.article_depth and tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "article":
            self.article_depth -= 1
        elif self.article_depth and tag in self.SKIP:
            self.skip_depth -= 1
        if self.article_depth and tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.article_depth and not self.skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        lines = (line.rstrip() for line in "".join(self.parts).splitlines())
        out, blank = [], False
        for line in lines:
            if line.strip():
                out.append(line)
                blank = False
            elif not blank:
                out.append("")
                blank = True
        return "\n".join(out).strip()


def _cache_path(url: str) -> Path:
    slug = url.split("docs.couchbase.com/", 1)[-1].removesuffix(".html").replace("/", "__")
    return CORPUS_DIR / f"{slug}.txt"


def load_pages(refresh: bool = False) -> list[Document]:
    """Return one Document per source page, fetching any not yet cached."""
    CORPUS_DIR.mkdir(exist_ok=True)
    docs = []
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        for url in SOURCE_URLS:
            path = _cache_path(url)
            if refresh or not path.exists():
                resp = client.get(url)
                resp.raise_for_status()
                parser = _ArticleText()
                parser.feed(resp.text)
                path.write_text(parser.text(), encoding="utf-8")
            docs.append(Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": url}))
    return docs


def load_chunks(chunk_size: int = 1500, chunk_overlap: int = 150) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(load_pages())


if __name__ == "__main__":
    chunks = load_chunks()
    print(f"{len(SOURCE_URLS)} pages -> {len(chunks)} chunks cached in {CORPUS_DIR}")

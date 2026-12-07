"""Vector search over web search results: chunk with overlap, embed, rank by cosine, keep the top k, and count the
tokens saved. Built from Po's spec and design (2026-11-29): one class, a config dict, a chunk function,
an embedding function, a data structure that keeps each chunk's text, tokens and embedding together, and a search.

Revision 1 (Po, after the first review): chunks are 1,000 tokens with 20% overlap; each source's chunks are embedded
in one call of their own, and a source the embedding endpoint rejects (content screening) is dropped whole."""
from dataclasses import dataclass, field

import numpy as np
import tiktoken

import labkit

DEFAULT_CONFIG = {
    "chunk_size": 1000,                                 # tokens per chunk
    "overlap_pct": 20,                                  # % of chunk_size shared by neighbouring chunks
    "top_k": 3,                                         # chunks handed to the LLM
    "embedding_model": "nvidia/nemotron-3.5-embed-1b",  # one model for chunks and question (asymmetric: passage/query)
    "token_model": "gpt-5",                             # tiktoken encoding used to count and cut tokens
}
REJECTED = 422                                          # the embedding endpoint refused the input (content screening)


@dataclass
class Chunk:
    """One piece of a search result, with everything about it kept together."""
    text: str
    title: str
    url: str
    tokens: int
    embedding: np.ndarray | None = field(default=None, repr=False)


@dataclass
class TokenReport:
    received: int                                       # tokens the web search returned
    sent: int                                           # tokens handed to the LLM
    dropped: list[str] = field(default_factory=list)    # sources discarded: their URLs

    @property
    def removed(self) -> int:
        return self.received - self.sent

    @property
    def saving_pct(self) -> float:
        return 100 * self.removed / self.received if self.received else 0.0

    def __str__(self) -> str:
        line = (f"received {self.received:,} tokens · sent to the LLM {self.sent:,} · "
                f"removed {self.removed:,} · saving {self.saving_pct:.1f}%")
        return line + (f" · dropped {len(self.dropped)} source(s) on content screening" if self.dropped else "")


class VectorSearch:
    """Keeps only the passages of some search results that are relevant to a question."""

    def __init__(self, config: dict | None = None, client=None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        size, pct = self.config["chunk_size"], self.config["overlap_pct"]
        if size <= 0 or not 0 <= pct < 100:
            raise ValueError("chunk_size must be > 0 and overlap_pct between 0 and 99")
        self.overlap = round(size * pct / 100)          # tokens shared with the next chunk
        self.client = client or labkit.nvidia_client()
        try:
            self.encoder = tiktoken.encoding_for_model(self.config["token_model"])
        except KeyError:
            self.encoder = tiktoken.get_encoding("o200k_base")
        self.embedding_calls = 0                        # API calls made, so "one call per source" can be checked

    # ── tokens ──────────────────────────────────────────────────────────────────────────────────────────────
    def count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))

    # ── 1 · chunk ───────────────────────────────────────────────────────────────────────────────────────────
    def split(self, text: str) -> list[str]:
        """Pieces of chunk_size tokens, cut from the original text at token boundaries; each one starts `overlap`
        tokens before the previous one ended."""
        tokens = self.encoder.encode(text)
        _, starts = self.encoder.decode_with_offsets(tokens)       # character where each token starts
        n, size = len(tokens), self.config["chunk_size"]

        def at(i: int) -> int:                                     # token index → character position
            return starts[i] if i < n else len(text)

        pieces, start = [], 0
        while start < n:
            end = start + size
            piece = text[at(start):at(end)]
            if piece.strip():
                pieces.append(piece)
            start = end - self.overlap if end < n else end         # step back by the overlap, or stop
        return pieces

    @staticmethod
    def result_text(result: dict) -> str:
        """A Tavily result as text: its title in front of its full page text (or its snippet, if no raw content)."""
        body = result.get("raw_content") or result.get("content") or ""
        return f"Title: {result.get('title', '')}\n{body}"

    def chunk(self, results: list[dict]) -> list[Chunk]:
        """Tavily results → chunks, each carrying its result's title and URL."""
        chunks = []
        for r in results:
            for piece in self.split(self.result_text(r)):
                chunks.append(Chunk(text=piece, title=r.get("title", ""), url=r.get("url", ""),
                                    tokens=self.count_tokens(piece)))
        return chunks

    # ── 2 · embed ───────────────────────────────────────────────────────────────────────────────────────────
    def _embed(self, texts: list[str], input_type: str) -> np.ndarray:
        self.embedding_calls += 1
        response = self.client.embeddings.create(model=self.config["embedding_model"], input=texts,
                                                 extra_body={"input_type": input_type})
        return np.array([d.embedding for d in response.data])

    def embed(self, chunks: list[Chunk]) -> list[Chunk]:
        """All the given chunks in ONE call; each chunk gets its vector."""
        if chunks:
            vectors = self._embed([c.text for c in chunks], "passage")
            for c, v in zip(chunks, vectors):
                c.embedding = v
        return chunks

    def embed_by_source(self, results: list[dict]) -> tuple[list[Chunk], list[str]]:
        """One call per source, with all of that source's chunks. A source the endpoint rejects is dropped whole;
        any other failure is raised."""
        kept, dropped = [], []
        for r in results:
            try:
                kept += self.embed(self.chunk([r]))
            except Exception as e:
                if getattr(e, "status_code", None) != REJECTED:
                    raise
                dropped.append(r.get("url", ""))
        return kept, dropped

    # ── 3 · search ──────────────────────────────────────────────────────────────────────────────────────────
    def search(self, question: str, chunks: list[Chunk], top_k: int | None = None) -> list[dict]:
        """Embed the question with the same model, cosine against every chunk, keep the top k."""
        top_k = self.config["top_k"] if top_k is None else top_k
        if not chunks or top_k <= 0:
            return []
        if any(c.embedding is None for c in chunks):
            raise ValueError("search needs embedded chunks: call embed() first")
        q = self._embed([question], "query")[0]
        m = np.stack([c.embedding for c in chunks])
        scores = (m @ q) / (np.linalg.norm(m, axis=1) * np.linalg.norm(q))
        best = np.argsort(scores)[::-1][:top_k]
        return [{"text": chunks[i].text, "score": float(scores[i]), "title": chunks[i].title,
                 "url": chunks[i].url} for i in best]

    # ── all three, with the token report ────────────────────────────────────────────────────────────────────
    def run(self, results: list[dict], question: str) -> tuple[list[dict], TokenReport]:
        received = self.count_tokens("\n\n".join(self.result_text(r) for r in results))
        chunks, dropped = self.embed_by_source(results)
        passages = self.search(question, chunks)
        sent = self.count_tokens("\n\n".join(p["text"] for p in passages))
        return passages, TokenReport(received=received, sent=sent, dropped=dropped)

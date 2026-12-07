"""Vector search: the done-when checks, revision included.   python -m checks.check_vector_search"""
import os
from types import SimpleNamespace

import labkit  # noqa: F401  loads the root .env
from tavily import TavilyClient

from rag.vector_search import VectorSearch


def check(n, name: str, ok: bool, detail: str = "") -> None:
    print(f"{'🟩' if ok else '🟥'} {n} · {name}" + (f"\n     {detail}" if detail else ""))


# 2 · chunk size and overlap can be set (in tokens); neighbours share exactly the overlap's text
vs = VectorSearch({"chunk_size": 100, "overlap_pct": 20})
text = " ".join(f"word{i}" for i in range(400))
tokens = vs.encoder.encode(text)
_, starts = vs.encoder.decode_with_offsets(tokens)
pieces = vs.split(text)
shared_ok = []
for k, (a, b) in enumerate(zip(pieces, pieces[1:])):
    end = (k + 1) * 100 - k * vs.overlap                         # token where chunk k ends
    shared = text[starts[end - vs.overlap]:starts[end]]          # the 20 tokens the next chunk must repeat
    shared_ok.append(a.endswith(shared) and b.startswith(shared))
check(2, "overlap, in tokens", all(shared_ok),
      f"{len(tokens)} tokens, size 100, overlap 20% → {len(pieces)} chunks of "
      f"{[vs.count_tokens(p) for p in pieces]} tokens; every pair shares exactly {vs.overlap} tokens' text: "
      f"{all(shared_ok)}")

# 3 · a query sharing no words with the right passage still ranks it first
docs = ["Python is a programming language", "Machine learning uses Python extensively",
        "Deep learning is a subset of machine learning", "Cats are popular pets"]
vs = VectorSearch({"top_k": 4})
hits = vs.search("Artificial Intelligence", vs.embed(vs.chunk([{"title": "", "url": f"doc{i}", "content": d}
                                                               for i, d in enumerate(docs)])))
check(3, "no shared words", "learning" in hits[0]["text"],
      " · ".join(f"{h['score']:.3f} {h['text'].split(chr(10))[1]}" for h in hits))

# 1, 4, 5 · live: raw web results → top k with score, title and URL; token report; one embedding call per source
vs = VectorSearch()
response = TavilyClient(api_key=os.getenv("TAVILY_API_KEY")).search(
    "2025 Nobel Prize winners", max_results=10, include_raw_content=True)
results = [r for r in response["results"] if r.get("raw_content")]
passages, report = vs.run(results, "quantum computing")
check(1, "top k passages with score, title and URL", len(passages) == 3 and all(p["title"] and p["url"] for p in passages),
      "\n     ".join(f"[{n}] {p['score']:.3f} {p['title'][:50]} · {p['url'][:60]}" for n, p in enumerate(passages, 1)))
check(4, "token report", report.received > report.sent > 0, str(report))
chunks = vs.chunk(results)
check(5, "one embedding call per source, all its chunks together", vs.embedding_calls == len(results) + 1,
      f"{len(chunks)} chunks from {len(results)} sources → {vs.embedding_calls - 1} passage calls + 1 for the question")


# R1 · a source rejected by content screening is dropped whole; the others still answer
class Rejected(Exception):
    status_code = 422


class ScreeningClient:
    """The real client, except that any batch containing "FORBIDDEN" is refused with a 422."""

    def __init__(self, real):
        self.real = real
        self.embeddings = self

    def create(self, input, **kwargs):
        if any("FORBIDDEN" in t for t in input):
            raise Rejected("input rejected by content safety screening")
        return self.real.embeddings.create(input=input, **kwargs)


vs = VectorSearch(client=ScreeningClient(labkit.nvidia_client()))
sources = [{"title": "Physics", "url": "good-1", "content": "Superconducting circuits showed quantum tunnelling."},
           {"title": "Mixed", "url": "bad", "content": "Quantum computing roadmap. FORBIDDEN"},
           {"title": "Chemistry", "url": "good-2", "content": "Metal-organic frameworks store gases."}]
passages, report = vs.run(sources, "quantum")
check("R1", "a rejected source is dropped whole", report.dropped == ["bad"] and
      {p["url"] for p in passages} == {"good-1", "good-2"}, f"{report} · kept {[p['url'] for p in passages]}")

# R2 · top_k 0 → no passages, and the agent is told nothing meaningful was found
vs = VectorSearch({"top_k": 0})
check("R2a", "top_k 0 returns nothing", vs.search("x", []) == [] and
      vs.search("quantum", vs.embed(vs.chunk(sources[:1]))) == [])
from toolbox import relevant_search  # noqa: E402
relevant_search.vector_search = vs
relevant_search.tavily = SimpleNamespace(search=lambda *a, **k: {"results": sources[:1]})
reply = relevant_search.search_web.func(context=SimpleNamespace(items=[], state={}), query="quantum")
check("R2b", "the agent reads a clear message", reply.startswith("Not able to find anything meaningful"), reply)

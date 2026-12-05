"""Search data/chunks.jsonl: dense (bge-small) and BM25, fused with RRF, then an optional cross-encoder rerank.

    python -m defi_rag.retrieve build            # embed and index every chunk (a few minutes on CPU)
    python -m defi_rag.retrieve "question" [mode] # mode: dense, bm25, hybrid, rerank (default)
"""

import hashlib
import json
import sys
from pathlib import Path

import bm25s
import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

CHUNKS = Path("data/chunks.jsonl")
INDEX = Path("data/index")
MODELS = Path("models")
EMBEDDER = "BAAI/bge-small-en-v1.5"
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge v1.5 query instruction
THREADS = 2  # the host is shared with other processes
CANDIDATES = 50  # per retriever, before fusion and rerank
MODES = ("dense", "bm25", "hybrid", "rerank")


def passage(chunk: dict) -> str:
    """Text that gets embedded and indexed: the heading path gives each chunk its context."""
    title, section = chunk["title"], chunk["section"]
    head = section if section.startswith(title) else f"{title} > {section}".removesuffix(" > ")
    return f"{head}\n{chunk['text']}"


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank of d)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            scores[i] = scores.get(i, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


def load_chunks() -> list[dict]:
    return [json.loads(line) for line in CHUNKS.open()]


def chunks_hash() -> str:
    return hashlib.sha256(CHUNKS.read_bytes()).hexdigest()


def embedder() -> TextEmbedding:
    return TextEmbedding(EMBEDDER, cache_dir=str(MODELS), threads=THREADS)


def build() -> None:
    chunks = load_chunks()
    texts = [passage(c) for c in chunks]
    INDEX.mkdir(parents=True, exist_ok=True)
    # batches are padded to their longest text: embedding in length order roughly halves the work
    order = np.argsort([len(t) for t in texts])
    vectors = np.empty((len(texts), 384), dtype=np.float32)
    vectors[order] = list(embedder().embed([texts[i] for i in order], batch_size=32))
    np.save(INDEX / "dense.npy", vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    bm25 = bm25s.BM25()
    bm25.index(bm25s.tokenize(texts, show_progress=False), show_progress=False)
    bm25.save(str(INDEX / "bm25"))
    (INDEX / "chunks.sha256").write_text(chunks_hash())
    print(f"indexed {len(chunks)} chunks in {INDEX}")


class Retriever:
    def __init__(self) -> None:
        self.chunks = load_chunks()
        stamp = INDEX / "chunks.sha256"
        if not stamp.exists() or stamp.read_text() != chunks_hash():
            raise SystemExit("index does not match data/chunks.jsonl, run: python -m defi_rag.retrieve build")
        self.vectors = np.load(INDEX / "dense.npy")
        self.bm25 = bm25s.BM25.load(str(INDEX / "bm25"))
        self.embedder = embedder()
        self.reranker: TextCrossEncoder | None = None  # loaded on first use

    def dense(self, query: str, k: int) -> list[int]:
        q = next(iter(self.embedder.query_embed(QUERY_PREFIX + query)))
        return [int(i) for i in np.argsort(-(self.vectors @ (q / np.linalg.norm(q))))[:k]]

    def sparse(self, query: str, k: int) -> list[int]:
        tokens = bm25s.tokenize([query], show_progress=False)
        if not tokens.vocab:  # only stopwords: BM25 has nothing to match
            return []
        ids, scores = self.bm25.retrieve(tokens, k=k, show_progress=False)
        return [int(i) for i, s in zip(ids[0], scores[0]) if s > 0]

    def rerank(self, query: str, ids: list[int], k: int) -> list[int]:
        if self.reranker is None:
            self.reranker = TextCrossEncoder(RERANKER, cache_dir=str(MODELS), threads=THREADS)
        scores = list(self.reranker.rerank(query, [passage(self.chunks[i]) for i in ids]))
        return [ids[j] for j in np.argsort(scores)[::-1][:k]]

    def search(self, query: str, k: int = 5, mode: str = "rerank") -> list[dict]:
        if mode == "dense":
            ids = self.dense(query, k)
        elif mode == "bm25":
            ids = self.sparse(query, k)
        else:
            fused = rrf([self.dense(query, CANDIDATES), self.sparse(query, CANDIDATES)])
            ids = fused[:k] if mode == "hybrid" else self.rerank(query, fused[:CANDIDATES], k)
        return [self.chunks[i] for i in ids]


def main() -> None:
    if sys.argv[1:] == ["build"]:
        return build()
    if not 2 <= len(sys.argv) <= 3 or (len(sys.argv) == 3 and sys.argv[2] not in MODES):
        raise SystemExit(__doc__)
    for c in Retriever().search(sys.argv[1], mode=sys.argv[2] if len(sys.argv) == 3 else "rerank"):
        print(f"\n[{c['protocol']}] {c['url']}\n  {c['section']}\n  {c['text'][:200]!r}")


if __name__ == "__main__":
    main()

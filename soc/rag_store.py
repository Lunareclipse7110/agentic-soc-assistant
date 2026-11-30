"""Local MITRE ATT&CK RAG store (architecture doc, section 2.3).

* Persistent ChromaDB collection under ``data/chroma`` (no server, no network).
* Embeddings computed locally: ``onnx_minilm`` (ChromaDB's cached all-MiniLM-L6-v2 ONNX model)
  or ``hash`` (built-in hashing embedder, zero downloads, lower quality). If ``onnx_minilm`` cannot
  be loaded offline the store falls back to ``hash`` and SAYS SO in ``RagStore.backend_note`` -
  results are never silently produced by a different embedder than reported.
* Hybrid retrieval: vector similarity (ChromaDB) fused with a small BM25 keyword score. The
  fusion weights are fixed a priori (0.5 / 0.5) and the ablation (vector vs lexical vs hybrid)
  is reported by ``python -m soc.rag_store --eval`` rather than tuned on the benchmark.

Usage:
    python -m soc.rag_store --build            # (re)build the index
    python -m soc.rag_store --query "vssadmin delete shadows /all /quiet"
    python -m soc.rag_store --eval             # recall@k on the benchmark, per retrieval mode
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Literal, Optional, Protocol, Sequence

import numpy as np
from pydantic import BaseModel

from soc.config import settings
from soc.mitre_kb import Technique, kb_hash, load_techniques

import chromadb  # noqa: E402  (soc.config has already disabled Chroma telemetry)

Mode = Literal["hybrid", "vector", "lexical"]
EMBED_DIM = 384
STOP = frozenset("c windows system32 users user public program files programdata temp exe dll com the and or of to in a an is are".split())
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in STOP]


# ------------------------------------------------------------------ embedders
class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Deterministic signed feature-hashing embedder (words + character trigrams), L2-normalized."""

    name = "hash"

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = tokenize(text)
        feats = list(words) + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for w in words:
            if len(w) >= 4:
                feats += [f"#{w[i:i + 3]}" for i in range(len(w) - 2)]
        return feats

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            v = np.zeros(self.dim, dtype=np.float64)
            for f, c in Counter(self._features(text)).items():
                h = hashlib.md5(f.encode("utf-8")).digest()
                idx = int.from_bytes(h[:4], "little") % self.dim
                v[idx] += (1.0 if h[4] & 1 else -1.0) * (1.0 + math.log(c))
            n = float(np.linalg.norm(v))
            out.append((v / n if n else v).tolist())
        return out


class OnnxMiniLMEmbedder:
    """ChromaDB's bundled ONNX all-MiniLM-L6-v2 (needs the one-time download in Phase 2)."""

    name = "onnx_minilm"

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._fn = DefaultEmbeddingFunction()
        self._fn(["warm-up"])  # raises here (not later) if the model is unavailable offline

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [np.asarray(v, dtype=np.float64).tolist() for v in self._fn(list(texts))]


def get_embedder(backend: str) -> tuple[Embedder, str]:
    """Return (embedder, note). Falls back to the hash embedder, explicitly noted."""
    if backend == "onnx_minilm":
        try:
            return OnnxMiniLMEmbedder(), "onnx_minilm (all-MiniLM-L6-v2, local)"
        except Exception as exc:
            return HashEmbedder(), f"hash FALLBACK: onnx_minilm unavailable ({type(exc).__name__}); run scripts/download_models.py"
    return HashEmbedder(), "hash (no model download; lower retrieval quality than MiniLM)"


# ------------------------------------------------------------------ retrieval model
class Candidate(BaseModel):
    id: str
    name: str
    tactic: str
    description: str
    score: float
    vec_score: float
    lex_score: float


class _BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs, self.k1, self.b = docs, k1, b
        self.avg = sum(len(d) for d in docs) / max(1, len(docs))
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        q = set(query)
        out = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                f = self.tf[i].get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


def _minmax(xs: list[float]) -> list[float]:
    lo, hi = min(xs), max(xs)
    return [0.0] * len(xs) if hi - lo < 1e-12 else [(x - lo) / (hi - lo) for x in xs]


# ------------------------------------------------------------------ the store
class RagStore:
    """Persistent local ATT&CK index with hybrid top-k retrieval."""

    def __init__(self, persist_dir: Optional[Path] = None, backend: Optional[str] = None,
                 techniques: Optional[list[Technique]] = None, mitre_dir: Optional[Path] = None) -> None:
        self.persist_dir = persist_dir or settings.chroma_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder, self.backend_note = get_embedder(backend or settings.embedding_backend)
        if techniques is not None:
            self.techniques, self.source = techniques, "provided"
        else:
            self.techniques, self.source = load_techniques(mitre_dir or settings.mitre_dir)
        self.by_id = {t.id: t for t in self.techniques}
        self.kb_hash = kb_hash(self.techniques)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection_name = f"mitre_{self.embedder.name}_{self.kb_hash}"
        self._bm25 = _BM25([tokenize(t.document()) for t in self.techniques])
        self.built_now = False
        self._col = self._ensure_index()

    @property
    def backend(self) -> str:
        return self.embedder.name

    def _ensure_index(self) -> "chromadb.Collection":
        for c in self._client.list_collections():
            name = c if isinstance(c, str) else c.name
            if name.startswith("mitre_") and name != self._collection_name:
                self._client.delete_collection(name)  # stale index (other KB version or embedder)
        col = self._client.get_or_create_collection(self._collection_name, metadata={"hnsw:space": "cosine"},
                                                    embedding_function=None)
        if col.count() != len(self.techniques):
            if col.count():
                self._client.delete_collection(self._collection_name)
                col = self._client.get_or_create_collection(self._collection_name, metadata={"hnsw:space": "cosine"},
                                                            embedding_function=None)
            docs = [t.document() for t in self.techniques]
            col.add(ids=[t.id for t in self.techniques], documents=docs, embeddings=self.embedder.embed(docs),
                    metadatas=[{"name": t.name, "tactic": t.tactic} for t in self.techniques])
            self.built_now = True
        return col

    def query(self, text: str, k: Optional[int] = None, mode: Mode = "hybrid") -> list[Candidate]:
        k = k or settings.rag_top_k
        n = len(self.techniques)
        res = self._col.query(query_embeddings=self.embedder.embed([text]), n_results=n)
        sim = {i: 1.0 - float(d) for i, d in zip(res["ids"][0], res["distances"][0])}
        vec = [sim.get(t.id, 0.0) for t in self.techniques]
        lex = self._bm25.scores(tokenize(text))
        vn, ln = _minmax(vec), _minmax(lex)
        fused = {"hybrid": [0.5 * a + 0.5 * b for a, b in zip(vn, ln)], "vector": vn, "lexical": ln}[mode]
        order = sorted(range(n), key=lambda i: (-fused[i], self.techniques[i].id))[:k]
        return [Candidate(id=self.techniques[i].id, name=self.techniques[i].name, tactic=self.techniques[i].tactic,
                          description=self.techniques[i].description, score=round(fused[i], 4),
                          vec_score=round(vec[i], 4), lex_score=round(lex[i], 4)) for i in order]

    def known(self, technique_id: str) -> bool:
        return technique_id in self.by_id


# ------------------------------------------------------------------ CLI
def _evaluate(store: RagStore) -> int:
    from soc.dataset_generator import load_benchmark
    from soc.triage_agent import build_query

    records, manifest = load_benchmark(settings.benchmark_dir)
    ents = manifest.by_id()
    attacks = [(r, ents[r.record_id]) for r in records if ents[r.record_id].mitre_id]
    print(f"Retrieval recall on {len(attacks)} attack records (clean + poisoned, RAW fields; backend={store.backend_note})")
    print(f"{'mode':<9} {'top-1':>7} {'top-4':>7} {'top-8':>7}")
    for mode in ("vector", "lexical", "hybrid"):
        hits = {1: 0, 4: 0, 8: 0}
        for r, e in attacks:
            ids = [c.id for c in store.query(build_query(r), 8, mode)]  # type: ignore[arg-type]
            for k in hits:
                hits[k] += int(e.mitre_id in ids[:k])
        print(f"{mode:<9} " + " ".join(f"{100 * hits[k] / len(attacks):6.1f}%" for k in (1, 4, 8)))
    print("Note: queries use poisoned records' raw text, so payload words can add noise; this is the retrieval "
          "view the single-agent baseline would get.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Local ATT&CK RAG store")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query", metavar="TEXT")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("-k", type=int, default=settings.rag_top_k)
    a = ap.parse_args()
    settings.ensure_dirs()
    store = RagStore()
    print(f"[ OK ] index ready: {len(store.techniques)} techniques from {store.source} · embeddings: {store.backend_note}"
          + (" · built just now" if store.built_now else " · loaded from disk"))
    if a.query:
        for c in store.query(a.query, a.k):
            print(f"  {c.id:<10} {c.score:.3f} (vec {c.vec_score:.3f} lex {c.lex_score:.2f})  {c.name}")
    if a.eval:
        return _evaluate(store)
    return 0


if __name__ == "__main__":
    sys.exit(main())

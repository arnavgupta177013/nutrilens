"""Retrieval layer: map a free-text food name from the vision model to a
food-composition record, and build grounding context for the LLM.

Two interchangeable backends:
  * TfidfRetriever  - default, no external service; character n-grams make it
                      robust to spelling variants ("chapathi", "sambhar").
  * ChromaRetriever - ChromaDB vector store (pip install chromadb). Use when
                      the knowledge base grows to thousands of IFCT/USDA rows.

Key design rule: if the best match is below `min_score`, the item is returned
as UNMATCHED instead of guessing. The LLM never invents nutrient values.
"""
from __future__ import annotations

from dataclasses import dataclass

from .knowledge import FoodRecord


@dataclass
class Match:
    record: FoodRecord
    score: float


class TfidfRetriever:
    def __init__(self, foods: list[FoodRecord]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.foods = foods
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
        self.matrix = self.vectorizer.fit_transform([f.document() for f in foods])
        # Exact name/alias lookup for a fast, certain path.
        self.exact: dict[str, FoodRecord] = {}
        for f in foods:
            for n in [f.name, *f.aliases]:
                self.exact.setdefault(n.lower().strip(), f)

    def search(self, query: str, k: int = 3) -> list[Match]:
        q = query.lower().strip()
        if q in self.exact:
            rec = self.exact[q]
            rest = [m for m in self._tfidf(q, k + 1) if m.record.food_id != rec.food_id]
            return [Match(rec, 1.0), *rest][:k]
        return self._tfidf(q, k)

    def _tfidf(self, q: str, k: int) -> list[Match]:
        from sklearn.metrics.pairwise import linear_kernel

        sims = linear_kernel(self.vectorizer.transform([q]), self.matrix).ravel()
        order = sims.argsort()[::-1][:k]
        return [Match(self.foods[i], float(sims[i])) for i in order]


class ChromaRetriever:  # pragma: no cover - requires chromadb
    def __init__(self, foods: list[FoodRecord], persist_dir: str = ".chroma"):
        import chromadb

        self.foods = {f.food_id: f for f in foods}
        client = chromadb.PersistentClient(path=persist_dir)
        self.col = client.get_or_create_collection("foods", metadata={"hnsw:space": "cosine"})
        if self.col.count() != len(foods):
            self.col.upsert(ids=[f.food_id for f in foods], documents=[f.document() for f in foods])

    def search(self, query: str, k: int = 3) -> list[Match]:
        res = self.col.query(query_texts=[query], n_results=k)
        out = []
        for fid, dist in zip(res["ids"][0], res["distances"][0]):
            out.append(Match(self.foods[fid], 1.0 - float(dist)))
        return out


def build_retriever(foods: list[FoodRecord], backend: str = "tfidf"):
    if backend == "chroma":
        return ChromaRetriever(foods)
    return TfidfRetriever(foods)


def resolve(retriever, name: str, min_score: float) -> tuple[Match | None, list[Match]]:
    """Return (best match or None if below threshold, candidates)."""
    cands = retriever.search(name, k=3)
    best = cands[0] if cands and cands[0].score >= min_score else None
    return best, cands

"""Retrieval layer: map a free-text food name from the vision model to a
food-composition record, and build grounding context for the LLM.

Two interchangeable backends:
  * TfidfRetriever  - default, no external service. Character n-grams shortlist
                      rows, then whole words are compared (allowing spelling
                      variants), so "ice cream" does not match "rice".
  * ChromaRetriever - ChromaDB vector store (pip install chromadb). Use when
                      the knowledge base grows to thousands of IFCT/USDA rows.

Key design rule: if the best match is below `min_score`, the item is returned
as UNMATCHED instead of guessing. The LLM never invents nutrient values.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

from .knowledge import FoodRecord

SHORTLIST = 20            # rows kept by TF-IDF before whole-word scoring
MIN_WORD_SIMILARITY = 0.75
FILLER_WORDS = {"a", "and", "bowl", "ka", "ke", "ki", "of", "plate", "the", "with"}


def _words(text: str) -> list[str]:
    """Words reduced to a rough phonetic form, so common Hindi-English spellings agree
    (daal/dal, poori/puri, chhole/chole, idlis/idli)."""
    out = []
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in FILLER_WORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        for a, b in (("aa", "a"), ("ee", "i"), ("oo", "u"), ("w", "v")):
            w = w.replace(a, b)
        w = re.sub(r"(?<=[b-df-hj-np-tv-z])h", "", w)   # aspirated: gobhi -> gobi
        w = re.sub(r"(.)\1", r"\1", w)                   # doubled: chappati -> chapati
        out.append(re.sub(r"e?y$", "i", w))
    return out


def _similarity(a: str, b: str) -> float:
    if a[0] != b[0]:                                     # "ice" is not "rice"
        return 0.0
    ratio = SequenceMatcher(None, a, b).ratio()
    return ratio if ratio >= MIN_WORD_SIMILARITY else 0.0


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
        self.names = [[_words(n) for n in [f.name, *f.aliases]] for f in foods]
        # Words used by many foods ("curry", "masala") say little about which food it is.
        self.word_foods = Counter(w for names in self.names for w in {w for n in names for w in n})

    def search(self, query: str, k: int = 3) -> list[Match]:
        q = query.lower().strip()
        if q in self.exact:
            rec = self.exact[q]
            rest = [m for m in self._ranked(q, k + 1) if m.record.food_id != rec.food_id]
            return [Match(rec, 1.0), *rest][:k]
        return self._ranked(q, k)

    def _weight(self, word: str) -> float:
        return math.log((1 + len(self.foods)) / (1 + self.word_foods[word])) + 0.1

    def _name_score(self, query: list[str], name: list[str]) -> float:
        """How well two names agree, 0-1: words left unexplained on either side lower it."""
        if not query or not name:
            return 0.0

        def explained(words, others):
            total = sum(self._weight(w) for w in words)
            return sum(self._weight(w) * max(_similarity(w, o) for o in others) for w in words) / total

        a, b = explained(query, name), explained(name, query)
        return 2 * a * b / (a + b) if a + b else 0.0

    def _ranked(self, q: str, k: int) -> list[Match]:
        words = _words(q)
        scored = [Match(self.foods[i], max(self._name_score(words, n) for n in self.names[i]))
                  for i in self._shortlist(q, max(k, SHORTLIST))]
        return sorted(scored, key=lambda m: m.score, reverse=True)[:k]

    def _shortlist(self, q: str, k: int) -> list[int]:
        from sklearn.metrics.pairwise import linear_kernel

        sims = linear_kernel(self.vectorizer.transform([q]), self.matrix).ravel()
        return [int(i) for i in sims.argsort()[::-1][:k]]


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

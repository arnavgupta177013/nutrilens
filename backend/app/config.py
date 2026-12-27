"""Settings from environment variables, and a factory that wires the pipeline."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"


def _load_dotenv(path: Path = BACKEND_DIR / ".env") -> None:
    """Minimal .env reader (works on Windows; no python-dotenv needed).
    Real environment variables take precedence over the file."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" not in line:
            continue
        key, val = (s.strip() for s in line.split("=", 1))
        if key and val:
            os.environ.setdefault(key, val.strip('"').strip("'"))


_load_dotenv()


class Settings:
    vision_provider = os.getenv("VISION_PROVIDER", "mock")   # mock | gemini | openai | openrouter
    llm_provider = os.getenv("LLM_PROVIDER", "mock")         # mock | gemini | openai | openrouter
    retriever_backend = os.getenv("RETRIEVER", "tfidf")      # tfidf | chroma
    min_match_score = float(os.getenv("MIN_MATCH_SCORE", "0.60"))  # tuned on research/eval/matching/tune.csv
    db_path = os.getenv("DB_PATH", "nutrilens.db")
    # Seed first; official exports (written by scripts/ingest_*.py) override by food_id.
    food_files = [p for p in [DATA_DIR / "foods_seed.csv", DATA_DIR / "ifct.csv", DATA_DIR / "usda.csv",
                              DATA_DIR / "dishes_custom.csv"] if p.exists()]


@lru_cache
def get_analyzer():
    from .knowledge import load_foods
    from .pipeline import Analyzer
    from .providers import get_provider
    from .rag import build_retriever

    s = Settings()
    foods = load_foods(s.food_files)
    return Analyzer(build_retriever(foods, s.retriever_backend), get_provider(s.vision_provider),
                    get_provider(s.llm_provider), s.min_match_score)


@lru_cache
def get_store():
    from .storage import Store
    return Store(Settings().db_path)

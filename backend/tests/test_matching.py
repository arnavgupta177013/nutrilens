"""Food-name matching. Names here come from research/eval/matching/tune.csv, never from
test.csv, so the reported test score stays independent of this suite."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.knowledge import load_foods  # noqa: E402
from app.rag import TfidfRetriever, resolve  # noqa: E402

RET = TfidfRetriever(load_foods([ROOT / "data" / "foods_seed.csv"]))


@pytest.mark.parametrize("name", ["ice cream", "chicken nuggets", "fish fingers"])
def test_sharing_letters_or_one_word_is_not_a_match(name):
    best, cands = resolve(RET, name, Settings.min_match_score)
    assert best is None and cands


@pytest.mark.parametrize("name,expected", [
    ("aloo parantha", "IN004"), ("coconut chatni", "IN029"), ("pooris", "IN006"), ("hyderabadi chicken biryani", "IN021"),
])
def test_spelling_plurals_and_extra_words_still_match(name, expected):
    best, _ = resolve(RET, name, Settings.min_match_score)
    assert best is not None and best.record.food_id == expected


def test_jeera_rice_counts_as_steamed_rice():
    best, _ = resolve(RET, "jeera rice", Settings.min_match_score)
    assert best is not None and best.record.food_id == "IN001"

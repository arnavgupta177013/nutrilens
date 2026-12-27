import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.knowledge import load_foods  # noqa: E402
from app.pipeline import Analyzer, compute_nutrients  # noqa: E402
from app.portion import estimate  # noqa: E402
from app.providers import MockProvider  # noqa: E402
from app.rag import TfidfRetriever, resolve  # noqa: E402
from app.storage import Store  # noqa: E402

FOODS = load_foods([ROOT / "data" / "foods_seed.csv"])
RET = TfidfRetriever(FOODS)
BY_ID = {f.food_id: f for f in FOODS}


@pytest.mark.parametrize("query,expected", [
    ("chapathi", "IN002"), ("roti", "IN002"), ("dal", "IN007"), ("sambhar", "IN010"),
    ("aloo gobhi", "IN017"), ("dahi", "IN024"), ("paneer makhani", "IN011"), ("idly", "IN026"),
    ("chana masala", "IN009"), ("biriyani", "IN021"),
])
def test_retrieval_handles_names_and_spellings(query, expected):
    best, _ = resolve(RET, query, 0.35)
    assert best is not None and best.record.food_id == expected


def test_unknown_food_is_not_guessed():
    best, cands = resolve(RET, "dragonfruit smoothie bowl", 0.35)
    assert best is None and cands


def test_count_portion():
    pe = estimate({"name": "roti", "count": 3}, BY_ID["IN002"])
    assert pe.method == "count" and pe.grams == 120 and pe.low < 120 < pe.high


def test_container_portion():
    pe = estimate({"container": "katori", "fill_fraction": 1.0}, BY_ID["IN007"])
    assert pe.method == "container" and pe.grams == pytest.approx(150 * 1.05)


def test_area_portion_uses_reference_scale():
    food = BY_ID["IN001"]
    calibrated = estimate({"area_fraction": 0.2}, food, {"type": "coin_inr_10", "size_ratio_to_plate": 0.1})
    uncal = estimate({"area_fraction": 0.2}, food, None)
    assert calibrated.method == "area" and calibrated.grams == pytest.approx(0.2 * 3.14159 * 13.5 ** 2 * 2.5 * 0.8, rel=1e-3)
    # uncalibrated estimate has a wider interval relative to its point estimate
    assert (uncal.high - uncal.low) / uncal.grams > (calibrated.high - calibrated.low) / calibrated.grams


def test_user_grams_override():
    pe = estimate({"count": 5, "user_grams": 77}, BY_ID["IN002"])
    assert pe.method == "user" and pe.grams == 77


def test_oil_adjustment_changes_fat_and_energy():
    dal = BY_ID["IN007"]
    base = compute_nutrients(dal, 100)
    oily = compute_nutrients(dal, 100, fat_delta_per100g=5.0)
    assert oily["fat_g"] == pytest.approx(base["fat_g"] + 5)
    assert oily["kcal"] == pytest.approx(base["kcal"] + 45)


def test_pipeline_end_to_end_mock():
    mock = MockProvider()
    an = Analyzer(RET, mock, mock, 0.35)
    res = an.analyze_image(b"fake-bytes")
    assert res["unmatched"] == ["dragonfruit smoothie bowl"]
    names = {i["food_id"] for i in res["items"] if i["matched"]}
    assert names == {"IN002", "IN007", "IN001", "IN017", "IN024"}
    t, lo, hi = res["total"], res["total_low"], res["total_high"]
    assert lo["kcal"] < t["kcal"] < hi["kcal"]
    assert 400 < t["kcal"] < 1200
    assert "[IN" in res["explanation"]          # template explanation cites sources
    again = an.recompute([{"name": "roti", "user_grams": 80}])
    assert again["total"]["kcal"] == pytest.approx(297 * 0.8, abs=0.2)


def test_storage_dashboard(tmp_path):
    store = Store(str(tmp_path / "t.db"))
    mock = MockProvider()
    res = Analyzer(RET, mock, mock, 0.35).analyze_image(b"x")
    store.save_meal(res, eaten_at="2026-12-24T13:00:00")
    store.save_meal(res, eaten_at="2026-12-25T20:00:00")
    day = store.daily("2026-12-25")
    assert day["meals"] == 1 and day["totals"]["kcal"] == pytest.approx(res["total"]["kcal"], abs=0.2)
    tr = store.trends(3, end="2026-12-25")
    assert [d["date"] for d in tr] == ["2026-12-23", "2026-12-24", "2026-12-25"]
    assert tr[0]["kcal"] == 0 and tr[2]["kcal"] > 0
    store.set_goals("default", 1800, 70)
    assert store.get_goals()["protein_g"] == 70
    meal_id = store.list_meals()[0]["id"]
    assert store.delete_meal(meal_id)

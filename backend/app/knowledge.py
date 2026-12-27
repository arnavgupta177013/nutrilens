"""Food composition knowledge base.

Loads dish-level nutrient rows (per 100 g edible portion) from CSV files.
The shipped `foods_seed.csv` holds APPROXIMATE seed values so the system runs
end-to-end. For real use and for any research claim, replace / extend it with
official exports via `scripts/ingest_ifct.py` and `scripts/ingest_usda.py`.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

NUTRIENTS = ("kcal", "protein_g", "carbs_g", "fat_g", "fiber_g")


@dataclass
class FoodRecord:
    food_id: str
    name: str
    aliases: list[str]
    category: str
    per100g: dict[str, float]
    unit_name: str | None = None
    unit_grams: float | None = None
    density_g_per_ml: float | None = None
    source: str = "unknown"
    extra: dict = field(default_factory=dict)

    def document(self) -> str:
        """Text used for retrieval (names + aliases + category)."""
        names = " ; ".join([self.name, *self.aliases])
        return f"{names} ; category {self.category.replace('_', ' ')}"

    def context_line(self) -> str:
        """Compact, citable line passed to the LLM as grounding context."""
        n = self.per100g
        return (
            f"[{self.food_id}] {self.name} (source: {self.source}) per 100 g: "
            f"{n['kcal']:.0f} kcal, protein {n['protein_g']:.1f} g, carbs {n['carbs_g']:.1f} g, "
            f"fat {n['fat_g']:.1f} g, fibre {n['fiber_g']:.1f} g"
        )


def _f(v: str | None) -> float | None:
    if v is None or str(v).strip() == "":
        return None
    return float(v)


def load_foods(paths: list[Path]) -> list[FoodRecord]:
    """Load and merge CSVs. Later files override earlier ones by food_id."""
    by_id: dict[str, FoodRecord] = {}
    for path in paths:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                rec = FoodRecord(
                    food_id=row["food_id"].strip(),
                    name=row["name"].strip(),
                    aliases=[a.strip() for a in (row.get("aliases") or "").split("|") if a.strip()],
                    category=(row.get("category") or "other").strip(),
                    per100g={k: float(row.get(k) or 0.0) for k in NUTRIENTS},
                    unit_name=(row.get("unit_name") or "").strip() or None,
                    unit_grams=_f(row.get("unit_grams")),
                    density_g_per_ml=_f(row.get("density_g_per_ml")),
                    source=(row.get("source") or "unknown").strip(),
                )
                by_id[rec.food_id] = rec
    return list(by_id.values())

"""Build cooked-dish nutrient rows from recipes over raw-ingredient tables.

This addresses a core gap: IFCT lists mostly RAW ingredients, but people eat
COOKED dishes. A recipe lists raw ingredient weights plus the final cooked
weight (water gained/lost); per-100 g cooked values follow by mass balance.

recipes.csv columns:
  dish_id, dish_name, aliases, category, density_g_per_ml, cooked_total_g, ingredient_food_id, raw_g

  python scripts/build_dishes.py data/recipes.csv     # writes data/dishes_custom.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import Settings  # noqa: E402
from app.knowledge import NUTRIENTS, load_foods  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "dishes_custom.csv"

recipes = pd.read_csv(sys.argv[1])
foods = {f.food_id: f for f in load_foods([p for p in Settings.food_files if p.name != "dishes_custom.csv"])}
rows = []
for dish_id, g in recipes.groupby("dish_id"):
    total = {k: 0.0 for k in NUTRIENTS}
    missing = [i for i in g.ingredient_food_id if i not in foods]
    if missing:
        print(f"skip {dish_id}: unknown ingredients {missing}")
        continue
    for _, r in g.iterrows():
        f = foods[r.ingredient_food_id]
        for k in NUTRIENTS:
            total[k] += f.per100g[k] * r.raw_g / 100.0
    cooked = float(g.cooked_total_g.iloc[0])
    first = g.iloc[0]
    rows.append({"food_id": dish_id, "name": first.dish_name, "aliases": first.get("aliases", ""),
                 "category": first.category, **{k: round(total[k] / cooked * 100, 2) for k in NUTRIENTS},
                 "unit_name": "", "unit_grams": "", "density_g_per_ml": first.get("density_g_per_ml", ""),
                 "source": "recipe-derived (" + ", ".join(sorted({foods[i].source for i in g.ingredient_food_id})) + ")"})
pd.DataFrame(rows).fillna("").to_csv(OUT, index=False)
print(f"wrote {len(rows)} dishes -> {OUT}")

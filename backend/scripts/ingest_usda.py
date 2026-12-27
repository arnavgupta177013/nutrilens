"""Convert a USDA FoodData Central CSV download (Foundation / SR Legacy) into data/usda.csv.

Download the CSV zip from https://fdc.nal.usda.gov/download-datasets and unzip it.
  python scripts/ingest_usda.py path/to/FoodData_Central_csv_folder [--query "rice,lentil,chicken"]
"""
import argparse
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "usda.csv"
NUTRIENT_IDS = {1008: "kcal", 1003: "protein_g", 1005: "carbs_g", 1004: "fat_g", 1079: "fiber_g"}

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--query", default="", help="optional comma list of keywords to keep")
a = ap.parse_args()
d = Path(a.folder)

food = pd.read_csv(d / "food.csv", usecols=["fdc_id", "description"])
fn = pd.read_csv(d / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"])
fn = fn[fn.nutrient_id.isin(NUTRIENT_IDS)]
wide = fn.pivot_table(index="fdc_id", columns="nutrient_id", values="amount", aggfunc="first").rename(columns=NUTRIENT_IDS)
df = food.merge(wide, left_on="fdc_id", right_index=True).dropna(subset=["kcal"])
if a.query:
    keys = [k.strip().lower() for k in a.query.split(",")]
    df = df[df.description.str.lower().apply(lambda s: any(k in s for k in keys))]

out = pd.DataFrame({
    "food_id": "USDA_" + df.fdc_id.astype(str), "name": df.description, "aliases": "", "category": "ingredient",
    **{c: df.get(c, 0).fillna(0).round(2) for c in NUTRIENT_IDS.values()},
    "unit_name": "", "unit_grams": "", "density_g_per_ml": "", "source": "USDA FDC",
})
out.to_csv(OUT, index=False)
print(f"wrote {len(out)} USDA rows -> {OUT}")

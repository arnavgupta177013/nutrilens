"""Convert an IFCT 2017 table (digitised to CSV) into data/ifct.csv.

IFCT 2017 (ICMR-NIN) reports nutrients per 100 g edible portion and energy in kJ.
Prepare a CSV with at least these columns (rename yours with --map):
  code, name, energy_kj, protein_g, fat_g, carbs_g, fibre_g
Optional: aliases (pipe-separated local names), category.

  python scripts/ingest_ifct.py ifct_raw.csv
  python scripts/ingest_ifct.py ifct_raw.csv --map "Food Code=code,Food Name=name,ENERC=energy_kj"
"""
import argparse
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "ifct.csv"
KJ_PER_KCAL = 4.184

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--map", default="", help="comma list of Source=target column renames")
a = ap.parse_args()

df = pd.read_csv(a.src)
if a.map:
    df = df.rename(columns=dict(kv.split("=", 1) for kv in a.map.split(",")))
out = pd.DataFrame({
    "food_id": "IFCT_" + df["code"].astype(str),
    "name": df["name"].str.strip(),
    "aliases": df.get("aliases", ""),
    "category": df.get("category", "ingredient"),
    "kcal": (df["energy_kj"] / KJ_PER_KCAL).round(1),
    "protein_g": df["protein_g"], "carbs_g": df["carbs_g"], "fat_g": df["fat_g"],
    "fiber_g": df.get("fibre_g", 0),
    "unit_name": "", "unit_grams": "", "density_g_per_ml": "",
    "source": "IFCT 2017",
})
out.fillna("").to_csv(OUT, index=False)
print(f"wrote {len(out)} IFCT rows -> {OUT}")

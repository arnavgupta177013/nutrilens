"""Generate SYNTHETIC truth + prediction files so evaluate.py can be tried
before real data exists. These numbers are simulated - never report them."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
out = Path(__file__).parent / "demo_data"
out.mkdir(exist_ok=True)
n = 120
truth = pd.DataFrame({
    "meal_id": [f"M{i:03d}" for i in range(n)],
    "setting": rng.choice(["home", "restaurant"], n, p=[0.7, 0.3]),
    "has_reference": rng.choice([0, 1], n),
})
truth["added_fat_g"] = np.where(truth.setting == "restaurant", rng.normal(28, 8, n), rng.normal(14, 6, n)).clip(2)
truth["protein_g"] = rng.normal(22, 7, n).clip(5)
truth["carbs_g"] = rng.normal(95, 25, n).clip(20)
truth["fat_g"] = truth["added_fat_g"] + rng.normal(8, 3, n).clip(1)
truth["kcal"] = 4 * truth.protein_g + 4 * truth.carbs_g + 9 * truth.fat_g
truth.round(1).to_csv(out / "meals_truth.csv", index=False)


def simulate(portion_sd, fat_seen_frac, ref_gain):
    sd = np.where(truth.has_reference == 1, portion_sd * (1 - ref_gain), portion_sd)
    scale = rng.normal(1.0, sd)
    p = truth.protein_g * scale
    c = truth.carbs_g * scale
    f = (truth.fat_g - truth.added_fat_g) * scale + truth.added_fat_g * fat_seen_frac + rng.normal(0, 3, n)
    return pd.DataFrame({"meal_id": truth.meal_id, "protein_g": p, "carbs_g": c, "fat_g": f.clip(0),
                         "kcal": 4 * p + 4 * c + 9 * f.clip(0)}).round(1)


simulate(0.35, 0.55, 0.0).to_csv(out / "preds_llm_direct.csv", index=False)
simulate(0.25, 0.75, 0.0).to_csv(out / "preds_rag_noref.csv", index=False)
simulate(0.25, 0.75, 0.35).to_csv(out / "preds_rag.csv", index=False)
print(f"wrote synthetic demo files to {out}")

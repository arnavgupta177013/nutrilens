"""Run every experimental configuration over a folder of meal photos and write
one predictions CSV per config (input for evaluate.py).

  python run_benchmark.py --images ../dataset/images --out preds/ --provider gemini

Configs (the ablation ladder for the paper):
  llm_direct   multimodal LLM asked for nutrients directly          (baseline)
  rag          LLM detects items -> retrieval -> portion model     (full system)
  rag_noref    same, but reference-object scale is discarded       (does the coin help?)
  rag_nooil    same, but oil level forced to 'typical'             (does oil cue help?)
Image file names must be <meal_id>.jpg / .png (first photo per meal is used).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.config import Settings  # noqa: E402
from app.knowledge import load_foods  # noqa: E402
from app.pipeline import Analyzer  # noqa: E402
from app.providers import get_provider  # noqa: E402
from app.rag import build_retriever  # noqa: E402

FIELDS = ["meal_id", "kcal", "protein_g", "carbs_g", "fat_g"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--provider", default="mock")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    provider = get_provider(a.provider)
    analyzer = Analyzer(build_retriever(load_foods(Settings.food_files)), provider, get_provider("mock"))
    writers, files = {}, []
    for cfg in ("llm_direct", "rag", "rag_noref", "rag_nooil"):
        fh = open(out / f"preds_{cfg}.csv", "w", newline="")
        files.append(fh)
        writers[cfg] = csv.DictWriter(fh, fieldnames=FIELDS)
        writers[cfg].writeheader()

    seen = set()
    for img in sorted(Path(a.images).glob("*")):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        meal_id = img.stem.split("_")[0]
        if meal_id in seen:
            continue
        seen.add(meal_id)
        mime = "image/png" if img.suffix.lower() == ".png" else "image/jpeg"
        data = img.read_bytes()
        try:
            direct = provider.direct_nutrition(data, mime)["total"]
            writers["llm_direct"].writerow({"meal_id": meal_id, **{k: direct.get(k, 0) for k in FIELDS[1:]}})

            det = provider.detect(data, mime)   # one vision call, reused for all ablations
            variants = {
                "rag": det,
                "rag_noref": {**det, "reference": None},
                "rag_nooil": {**det, "items": [{**i, "oil_level": "typical"} for i in det.get("items", [])]},
            }
            for cfg, d in variants.items():
                t = analyzer.analyze_detection(d)["total"]
                writers[cfg].writerow({"meal_id": meal_id, **{k: t[k] for k in FIELDS[1:]}})
            print(f"{meal_id}: ok")
        except Exception as exc:  # keep going; log failures for the paper's error analysis
            print(f"{meal_id}: FAILED {exc}", file=sys.stderr)
    for fh in files:
        fh.close()


if __name__ == "__main__":
    main()

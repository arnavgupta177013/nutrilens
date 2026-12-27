"""Evaluate nutrition-estimation configs against weighed ground truth.

Usage:
  python evaluate.py --truth meals_truth.csv --pred llm_direct=preds_llm_direct.csv \
      --pred rag=preds_rag.csv --pred rag_noref=preds_rag_noref.csv --baseline llm_direct

truth CSV columns : meal_id, kcal, protein_g, carbs_g, fat_g, setting, has_reference, added_fat_g
pred  CSV columns : meal_id, kcal, protein_g, carbs_g, fat_g

Reports per config: MAE, MAPE, median APE, bias, % within 20 %, subgroup MAE
(home vs restaurant, reference vs none, high vs low added fat), and a paired
bootstrap 95 % CI for the MAE difference against the baseline.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

TARGETS = ["kcal", "protein_g", "carbs_g", "fat_g"]


def metrics(truth: pd.Series, pred: pd.Series) -> dict:
    err = pred - truth
    ape = (err.abs() / truth.replace(0, np.nan)).dropna()
    return {
        "MAE": round(float(err.abs().mean()), 2),
        "MAPE_%": round(float(ape.mean() * 100), 1),
        "MedAPE_%": round(float(ape.median() * 100), 1),
        "bias": round(float(err.mean()), 2),
        "within20_%": round(float((ape <= 0.20).mean() * 100), 1),
        "n": int(len(err)),
    }


def paired_bootstrap(abs_err_a: np.ndarray, abs_err_b: np.ndarray, n_boot: int = 5000, seed: int = 0):
    """95 % CI of mean(|err_a|) - mean(|err_b|) over resampled meals."""
    rng = np.random.default_rng(seed)
    n = len(abs_err_a)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = abs_err_a[idx].mean(axis=1) - abs_err_b[idx].mean(axis=1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def evaluate(truth: pd.DataFrame, preds: dict[str, pd.DataFrame], baseline: str | None) -> dict:
    report: dict = {"configs": {}, "vs_baseline": {}}
    fat_cut = truth["added_fat_g"].median() if "added_fat_g" in truth else None
    merged = {}
    for name, p in preds.items():
        m = truth.merge(p, on="meal_id", suffixes=("_true", "_pred"))
        merged[name] = m
        cfg = {t: metrics(m[f"{t}_true"], m[f"{t}_pred"]) for t in TARGETS}
        groups = {}
        for col in ("setting", "has_reference"):
            if col in m:
                for g, sub in m.groupby(col):
                    groups[f"{col}={g}"] = metrics(sub["kcal_true"], sub["kcal_pred"])["MAE"]
        if fat_cut is not None:
            hi = m[m["added_fat_g"] > fat_cut]
            lo = m[m["added_fat_g"] <= fat_cut]
            groups["added_fat=high"] = metrics(hi["kcal_true"], hi["kcal_pred"])["MAE"]
            groups["added_fat=low"] = metrics(lo["kcal_true"], lo["kcal_pred"])["MAE"]
            # How much of the kcal error does unseen fat explain?
            err = (m["kcal_pred"] - m["kcal_true"]).to_numpy()
            groups["corr(kcal_error, added_fat_g)"] = round(float(np.corrcoef(err, m["added_fat_g"])[0, 1]), 3)
        cfg["kcal_MAE_by_group"] = groups
        report["configs"][name] = cfg
    if baseline and baseline in merged:
        b = merged[baseline]
        for name, m in merged.items():
            if name == baseline:
                continue
            j = b[["meal_id", "kcal_true", "kcal_pred"]].merge(m[["meal_id", "kcal_pred"]], on="meal_id", suffixes=("_b", "_m"))
            ea = (j["kcal_pred_m"] - j["kcal_true"]).abs().to_numpy()
            eb = (j["kcal_pred_b"] - j["kcal_true"]).abs().to_numpy()
            lo, hi = paired_bootstrap(ea, eb)
            report["vs_baseline"][f"{name} - {baseline}"] = {
                "kcal_MAE_diff": round(float(ea.mean() - eb.mean()), 2),
                "95%_CI": [round(lo, 2), round(hi, 2)],
                "significant": bool(hi < 0 or lo > 0),
            }
    return report


def print_table(report: dict):
    print(f"{'config':<14}{'kcal MAE':>10}{'MAPE%':>8}{'MedAPE%':>9}{'bias':>8}{'<=20%':>7}{'prot MAE':>10}{'fat MAE':>9}")
    for name, cfg in report["configs"].items():
        k = cfg["kcal"]
        print(f"{name:<14}{k['MAE']:>10}{k['MAPE_%']:>8}{k['MedAPE_%']:>9}{k['bias']:>8}{k['within20_%']:>7}"
              f"{cfg['protein_g']['MAE']:>10}{cfg['fat_g']['MAE']:>9}")
    print("\nkcal MAE by subgroup:")
    for name, cfg in report["configs"].items():
        print(f"  {name}: " + ", ".join(f"{g}: {v}" for g, v in cfg["kcal_MAE_by_group"].items()))
    if report["vs_baseline"]:
        print("\nPaired bootstrap vs baseline (negative = better than baseline):")
        for k, v in report["vs_baseline"].items():
            print(f"  {k}: {v['kcal_MAE_diff']} kcal, 95% CI {v['95%_CI']}, significant={v['significant']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--pred", action="append", required=True, help="name=path.csv (repeatable)")
    ap.add_argument("--baseline")
    ap.add_argument("--json", help="write full report to this path")
    a = ap.parse_args()
    truth = pd.read_csv(a.truth)
    preds = {kv.split("=", 1)[0]: pd.read_csv(kv.split("=", 1)[1]) for kv in a.pred}
    rep = evaluate(truth, preds, a.baseline)
    print_table(rep)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rep, fh, indent=2)


if __name__ == "__main__":
    main()

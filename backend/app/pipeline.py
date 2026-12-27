"""End-to-end analysis: image -> items -> retrieval -> grams -> nutrients -> explanation."""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

from . import portion as portion_mod
from .knowledge import NUTRIENTS, FoodRecord
from .rag import resolve


@dataclass
class AnalyzedItem:
    detected_name: str
    matched: bool
    food_id: str | None
    food_name: str | None
    match_score: float
    source: str | None
    grams: float
    grams_low: float
    grams_high: float
    portion_method: str
    portion_note: str
    nutrients: dict
    nutrients_low: dict
    nutrients_high: dict
    confidence: float | None = None
    candidates: list = field(default_factory=list)


def compute_nutrients(food: FoodRecord, grams: float, fat_delta_per100g: float = 0.0) -> dict:
    n = dict(food.per100g)
    if fat_delta_per100g:
        new_fat = max(0.0, n["fat_g"] + fat_delta_per100g)
        n["kcal"] = n["kcal"] + 9.0 * (new_fat - n["fat_g"])
        n["fat_g"] = new_fat
    return {k: round(n[k] * grams / 100.0, 1) for k in NUTRIENTS}


def _sum(dicts: list[dict]) -> dict:
    return {k: round(sum(d.get(k, 0.0) for d in dicts), 1) for k in NUTRIENTS}


class Analyzer:
    def __init__(self, retriever, vision, llm, min_score: float = 0.35):
        self.retriever = retriever
        self.vision = vision
        self.llm = llm
        self.min_score = min_score

    # ------------------------------------------------------------------ core
    def analyze_detection(self, detection: dict) -> dict:
        reference = detection.get("reference") or None
        if reference and reference.get("type") in (None, "none"):
            reference = None
        items: list[AnalyzedItem] = []
        for raw in detection.get("items", []):
            name = (raw.get("name") or "").strip()
            if not name:
                continue
            best, cands = resolve(self.retriever, name, self.min_score)
            cand_view = [{"food_id": c.record.food_id, "name": c.record.name, "score": round(c.score, 3)} for c in cands]
            if best is None:
                pe = portion_mod.estimate(raw, None, reference)
                zero = {k: 0.0 for k in NUTRIENTS}
                items.append(AnalyzedItem(name, False, None, None, round(cands[0].score, 3) if cands else 0.0,
                                          None, pe.grams, pe.low, pe.high, pe.method,
                                          "Not found in nutrition database - excluded from totals. Pick a match or add the food.",
                                          zero, zero, zero, raw.get("confidence"), cand_view))
                continue
            food = best.record
            pe = portion_mod.estimate(raw, food, reference)
            items.append(AnalyzedItem(
                detected_name=name, matched=True, food_id=food.food_id, food_name=food.name,
                match_score=round(best.score, 3), source=food.source,
                grams=pe.grams, grams_low=pe.low, grams_high=pe.high,
                portion_method=pe.method, portion_note=pe.note,
                nutrients=compute_nutrients(food, pe.grams, pe.fat_delta_per100g),
                nutrients_low=compute_nutrients(food, pe.low, pe.fat_delta_per100g),
                nutrients_high=compute_nutrients(food, pe.high, pe.fat_delta_per100g),
                confidence=raw.get("confidence"), candidates=cand_view,
            ))
        matched = [i for i in items if i.matched]
        result = {
            "items": [asdict(i) for i in items],
            "total": _sum([i.nutrients for i in matched]),
            "total_low": _sum([i.nutrients_low for i in matched]),
            "total_high": _sum([i.nutrients_high for i in matched]),
            "unmatched": [i.detected_name for i in items if not i.matched],
            "reference_used": bool(reference),
            "vision_notes": detection.get("notes", ""),
        }
        result["explanation"] = self.explain(result)
        return result

    def analyze_image(self, image: bytes, mime: str = "image/jpeg") -> dict:
        return self.analyze_detection(self.vision.detect(image, mime))

    def recompute(self, items: list[dict], reference: dict | None = None) -> dict:
        """Re-run with user edits (corrected names / grams). Each item may carry
        `name` and `user_grams`. User corrections are also research data."""
        return self.analyze_detection({"items": items, "reference": reference})

    # ------------------------------------------------------------- grounding
    def context_for(self, result: dict) -> str:
        lines = []
        for it in result["items"]:
            if it["matched"]:
                rec = next(m.record for m in self.retriever.search(it["food_name"], k=1))
                lines.append(rec.context_line())
        return "\n".join(dict.fromkeys(lines))

    def _meal_summary(self, result: dict) -> str:
        rows = []
        for it in result["items"]:
            if it["matched"]:
                n = it["nutrients"]
                rows.append(f"- {it['food_name']}: ~{it['grams']:.0f} g ({it['grams_low']:.0f}-{it['grams_high']:.0f} g, "
                            f"{it['portion_method']}) -> {n['kcal']:.0f} kcal, P {n['protein_g']} g, C {n['carbs_g']} g, F {n['fat_g']} g")
            else:
                rows.append(f"- {it['detected_name']}: NOT IN DATABASE (excluded)")
        t, lo, hi = result["total"], result["total_low"], result["total_high"]
        rows.append(f"TOTAL: {t['kcal']:.0f} kcal (range {lo['kcal']:.0f}-{hi['kcal']:.0f}), protein {t['protein_g']} g, "
                    f"carbs {t['carbs_g']} g, fat {t['fat_g']} g, fibre {t['fiber_g']} g")
        return "\n".join(rows)

    def explain(self, result: dict) -> str:
        prompt = (
            "You are a careful nutrition assistant for Indian meals. Using ONLY the computed meal "
            "breakdown and the database context below, write a short (4-6 sentence) explanation: what "
            "drives the calories, protein adequacy, and one practical suggestion. Cite food ids like [IN007]. "
            "Mention the uncertainty range. Never invent numbers not shown.\n\n"
            f"MEAL BREAKDOWN:\n{self._meal_summary(result)}\n\nDATABASE CONTEXT:\n{self.context_for(result)}"
        )
        try:
            text = self.llm.complete(prompt).strip()
        except Exception as exc:  # network / quota errors should not break analysis
            text = ""
            result.setdefault("warnings", []).append(f"LLM explanation unavailable: {exc}")
        return text or self._template_explanation(result)

    def ask(self, result: dict, question: str) -> str:
        prompt = (
            "Answer the user's question about their meal using ONLY the breakdown and database context. "
            "If the answer is not supported by them, say so. Cite food ids.\n\n"
            f"MEAL BREAKDOWN:\n{self._meal_summary(result)}\n\nDATABASE CONTEXT:\n{self.context_for(result)}\n\n"
            f"QUESTION: {question}"
        )
        try:
            text = self.llm.complete(prompt).strip()
        except Exception as exc:
            text = f"(LLM unavailable: {exc})"
        return text or "LLM provider is not configured (mock mode). Set LLM_PROVIDER=gemini or openai to enable Q&A.\n\n" + self._meal_summary(result)

    @staticmethod
    def _template_explanation(result: dict) -> str:
        matched = [i for i in result["items"] if i["matched"]]
        if not matched:
            return "No foods could be matched to the nutrition database."
        t, lo, hi = result["total"], result["total_low"], result["total_high"]
        top = max(matched, key=lambda i: i["nutrients"]["kcal"])
        prot = max(matched, key=lambda i: i["nutrients"]["protein_g"])
        kcal_from_fat = 9 * t["fat_g"] / t["kcal"] * 100 if t["kcal"] else 0
        parts = [
            f"This meal is about {t['kcal']:.0f} kcal (likely range {lo['kcal']:.0f}-{hi['kcal']:.0f}).",
            f"The largest calorie source is {top['food_name']} [{top['food_id']}] at ~{top['nutrients']['kcal']:.0f} kcal.",
            f"Protein totals {t['protein_g']:.0f} g, mainly from {prot['food_name']} [{prot['food_id']}].",
            f"About {kcal_from_fat:.0f}% of energy comes from fat; added oil/ghee is the most uncertain part of the estimate.",
        ]
        if result["unmatched"]:
            parts.append("Not counted (not in database): " + ", ".join(result["unmatched"]) + ".")
        return " ".join(parts)

"""Portion estimation: turn the vision model's visual cues into grams,
with an uncertainty range.

Three estimation paths, chosen per item:
  1. COUNT      - countable items (roti, idli, samosa): count x unit weight.
  2. CONTAINER  - food in a katori / bowl / glass: volume x fill x density.
  3. AREA       - food spread on the plate: area x typical height x density,
                  where the plate area comes from a reference object
                  (coin / card / known plate size) when one is visible.

Hidden fat: Indian dishes vary hugely in tadka oil and ghee. The vision model
reports an oil level (low / typical / high); we shift fat per 100 g by a
category-specific delta. This is an explicit, measurable assumption - the
research protocol weighs actual oil so this term can be evaluated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Typical Indian serveware volumes (ml). Tune with your own measurements.
CONTAINER_ML = {
    "katori": 150.0,     # small steel bowl
    "small_bowl": 150.0,
    "bowl": 250.0,
    "large_bowl": 400.0,
    "glass": 250.0,
    "cup": 150.0,        # chai cup
    "tumbler": 200.0,
}

# Reference objects with known real-world size (used for scale).
REFERENCE_SIZES_CM = {
    "coin_inr_10": 2.7,       # diameter
    "coin_inr_5": 2.3,
    "credit_card": 8.56,      # long side
    "standard_plate": 27.0,   # thali/dinner plate diameter
    "quarter_plate": 20.0,
}
DEFAULT_PLATE_DIAMETER_CM = 27.0

# Effective height (cm) of food spread on a plate, by category.
SPREAD_HEIGHT_CM = {
    "rice": 2.5, "dry_curry": 1.8, "breakfast": 2.0, "raw": 2.5,
    "gravy": 1.0, "legume_gravy": 1.0, "dairy": 1.0, "protein": 2.5,
    "sweet": 2.0, "condiment": 0.8, "fried": 2.5,
}

# Fat delta (g per 100 g of dish) for reported oil level, by category.
OIL_DELTA_G_PER_100G = {
    "gravy": {"low": -4.0, "typical": 0.0, "high": 6.0},
    "legume_gravy": {"low": -2.5, "typical": 0.0, "high": 5.0},
    "dry_curry": {"low": -3.0, "typical": 0.0, "high": 6.0},
    "rice": {"low": -2.0, "typical": 0.0, "high": 4.0},
    "flatbread": {"low": -3.0, "typical": 0.0, "high": 5.0},
    "breakfast": {"low": -2.0, "typical": 0.0, "high": 4.0},
}

# Relative 1-sigma uncertainty of each path (initial priors; calibrate on data).
REL_UNCERTAINTY = {"count": 0.12, "container": 0.20, "area": 0.35, "default": 0.45, "user": 0.03}


@dataclass
class PortionEstimate:
    grams: float
    low: float
    high: float
    method: str
    fat_delta_per100g: float = 0.0
    note: str = ""


def plate_scale_cm(reference: dict | None) -> tuple[float, bool]:
    """Return (plate diameter cm, whether a reference object calibrated it)."""
    if not reference:
        return DEFAULT_PLATE_DIAMETER_CM, False
    if reference.get("plate_diameter_cm"):
        return float(reference["plate_diameter_cm"]), True
    rtype = reference.get("type")
    ratio = reference.get("size_ratio_to_plate")  # object size / plate diameter, from the image
    if rtype in REFERENCE_SIZES_CM and ratio:
        return REFERENCE_SIZES_CM[rtype] / float(ratio), True
    if rtype in ("standard_plate", "quarter_plate"):
        return REFERENCE_SIZES_CM[rtype], True
    return DEFAULT_PLATE_DIAMETER_CM, False


def estimate(item: dict, food, reference: dict | None = None) -> PortionEstimate:
    """item: one vision item dict. food: matched FoodRecord (or None)."""
    category = food.category if food else "default"
    oil = (item.get("oil_level") or "typical").lower()
    fat_delta = OIL_DELTA_G_PER_100G.get(category, {}).get(oil, 0.0)

    # 0. User correction always wins.
    if item.get("user_grams"):
        g = float(item["user_grams"])
        return _range(g, "user", fat_delta, "user-entered weight")

    # 1. Countable
    count = item.get("count")
    if count and food and food.unit_grams:
        g = float(count) * food.unit_grams
        return _range(g, "count", fat_delta, f"{count} x {food.unit_grams:.0f} g {food.unit_name}")

    density = (food.density_g_per_ml if food and food.density_g_per_ml else 0.9)

    # 2. Container
    container = (item.get("container") or "").lower()
    if container in CONTAINER_ML:
        fill = float(item.get("fill_fraction") or 0.75)
        ml = CONTAINER_ML[container] * max(0.05, min(fill, 1.1))
        g = ml * density
        return _range(g, "container", fat_delta, f"{container} ~{CONTAINER_ML[container]:.0f} ml x fill {fill:.2f} x {density:.2f} g/ml")

    # 3. Area on plate
    area_frac = item.get("area_fraction")
    if area_frac:
        diam, calibrated = plate_scale_cm(reference)
        plate_area = math.pi * (diam / 2.0) ** 2
        height = SPREAD_HEIGHT_CM.get(category, 1.5)
        ml = float(area_frac) * plate_area * height
        g = ml * density
        est = _range(g, "area", fat_delta,
                     f"{area_frac:.2f} of {diam:.0f} cm plate x {height} cm x {density:.2f} g/ml"
                     + ("" if calibrated else " (uncalibrated: no reference object)"))
        if not calibrated:  # widen interval when the scale is a guess
            est.low *= 0.85
            est.high *= 1.2
        return est

    # 4. Fallback: a single typical serving
    g = food.unit_grams if food and food.unit_grams else 150.0
    return _range(g, "default", fat_delta, "no portion cues; assumed one typical serving")


def _range(g: float, method: str, fat_delta: float, note: str) -> PortionEstimate:
    r = REL_UNCERTAINTY[method]
    return PortionEstimate(grams=round(g, 1), low=round(g * (1 - r), 1), high=round(g * (1 + r), 1),
                           method=method, fat_delta_per100g=fat_delta, note=note)

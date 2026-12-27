"""FastAPI app.  Run:  uvicorn app.main:app --reload  (from backend/)"""
from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import get_analyzer, get_store

app = FastAPI(title="NutriLens API", version="0.1.0",
              description="Photo -> food items -> portions -> grounded nutrition for Indian meals")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])

MAX_IMAGE_BYTES = 8 * 1024 * 1024


class RecomputeIn(BaseModel):
    items: list[dict[str, Any]] = Field(..., description="items with `name` and optional `user_grams`, `count`, `container`...")
    reference: dict[str, Any] | None = None


class SaveMealIn(BaseModel):
    result: dict[str, Any]
    meal_type: str | None = None
    eaten_at: str | None = None


class AskIn(BaseModel):
    result: dict[str, Any]
    question: str


class GoalsIn(BaseModel):
    kcal: float
    protein_g: float


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/api/analyze")
async def analyze(image: UploadFile = File(...), analyzer=Depends(get_analyzer)):
    if image.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(415, "Upload a JPEG, PNG or WEBP image")
    data = await image.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image larger than 8 MB")
    try:
        return analyzer.analyze_image(data, image.content_type)
    except Exception as exc:
        raise HTTPException(502, f"Vision provider failed: {exc}") from exc


@app.post("/api/recompute")
def recompute(body: RecomputeIn, analyzer=Depends(get_analyzer)):
    return analyzer.recompute(body.items, body.reference)


@app.post("/api/ask")
def ask(body: AskIn, analyzer=Depends(get_analyzer)):
    return {"answer": analyzer.ask(body.result, body.question)}


@app.get("/api/foods/search")
def search_foods(q: str, k: int = 5, analyzer=Depends(get_analyzer)):
    return [{"food_id": m.record.food_id, "name": m.record.name, "score": round(m.score, 3),
             "category": m.record.category, "per100g": m.record.per100g, "source": m.record.source}
            for m in analyzer.retriever.search(q, k)]


@app.post("/api/meals")
def save_meal(body: SaveMealIn, store=Depends(get_store)):
    return {"id": store.save_meal(body.result, meal_type=body.meal_type, eaten_at=body.eaten_at)}


@app.get("/api/meals")
def list_meals(limit: int = 50, store=Depends(get_store)):
    return store.list_meals(limit=limit)


@app.delete("/api/meals/{meal_id}")
def delete_meal(meal_id: int, store=Depends(get_store)):
    if not store.delete_meal(meal_id):
        raise HTTPException(404, "Meal not found")
    return {"deleted": meal_id}


@app.get("/api/dashboard/daily")
def daily(day: str | None = None, store=Depends(get_store)):
    return store.daily(day)


@app.get("/api/dashboard/trends")
def trends(days: int = 7, store=Depends(get_store)):
    return store.trends(days)


@app.put("/api/goals")
def set_goals(body: GoalsIn, store=Depends(get_store)):
    store.set_goals("default", body.kcal, body.protein_g)
    return store.get_goals("default")

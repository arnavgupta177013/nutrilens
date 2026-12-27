"""Meal log + dashboard aggregates on SQLite (standard library only)."""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta

SCHEMA = """
CREATE TABLE IF NOT EXISTS meals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'default',
    eaten_at TEXT NOT NULL,
    meal_type TEXT,
    items_json TEXT NOT NULL,
    kcal REAL, protein_g REAL, carbs_g REAL, fat_g REAL, fiber_g REAL,
    image_path TEXT
);
CREATE INDEX IF NOT EXISTS idx_meals_user_time ON meals(user_id, eaten_at);
CREATE TABLE IF NOT EXISTS goals (
    user_id TEXT PRIMARY KEY, kcal REAL, protein_g REAL
);
"""


class Store:
    def __init__(self, path: str = "nutrilens.db"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def save_meal(self, result: dict, user_id: str = "default", meal_type: str | None = None,
                  eaten_at: str | None = None, image_path: str | None = None) -> int:
        t = result["total"]
        cur = self.conn.execute(
            "INSERT INTO meals(user_id, eaten_at, meal_type, items_json, kcal, protein_g, carbs_g, fat_g, fiber_g, image_path)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (user_id, eaten_at or datetime.now().isoformat(timespec="seconds"), meal_type,
             json.dumps(result["items"]), t["kcal"], t["protein_g"], t["carbs_g"], t["fat_g"], t["fiber_g"], image_path))
        self.conn.commit()
        return cur.lastrowid

    def list_meals(self, user_id: str = "default", limit: int = 50) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM meals WHERE user_id=? ORDER BY eaten_at DESC LIMIT ?", (user_id, limit))
        out = []
        for r in rows:
            d = dict(r)
            d["items"] = json.loads(d.pop("items_json"))
            out.append(d)
        return out

    def delete_meal(self, meal_id: int, user_id: str = "default") -> bool:
        cur = self.conn.execute("DELETE FROM meals WHERE id=? AND user_id=?", (meal_id, user_id))
        self.conn.commit()
        return cur.rowcount > 0

    def set_goals(self, user_id: str, kcal: float, protein_g: float):
        self.conn.execute("INSERT OR REPLACE INTO goals(user_id,kcal,protein_g) VALUES (?,?,?)", (user_id, kcal, protein_g))
        self.conn.commit()

    def get_goals(self, user_id: str = "default") -> dict:
        r = self.conn.execute("SELECT kcal, protein_g FROM goals WHERE user_id=?", (user_id,)).fetchone()
        return dict(r) if r else {"kcal": 2000.0, "protein_g": 60.0}

    def daily(self, day: str | None = None, user_id: str = "default") -> dict:
        day = day or date.today().isoformat()
        r = self.conn.execute(
            "SELECT COUNT(*) n, COALESCE(SUM(kcal),0) kcal, COALESCE(SUM(protein_g),0) protein_g,"
            " COALESCE(SUM(carbs_g),0) carbs_g, COALESCE(SUM(fat_g),0) fat_g, COALESCE(SUM(fiber_g),0) fiber_g"
            " FROM meals WHERE user_id=? AND substr(eaten_at,1,10)=?", (user_id, day)).fetchone()
        d = {k: round(v, 1) if isinstance(v, float) else v for k, v in dict(r).items()}
        return {"date": day, "meals": d.pop("n"), "totals": d, "goals": self.get_goals(user_id)}

    def trends(self, days: int = 7, user_id: str = "default", end: str | None = None) -> list[dict]:
        end_d = date.fromisoformat(end) if end else date.today()
        start = end_d - timedelta(days=days - 1)
        rows = self.conn.execute(
            "SELECT substr(eaten_at,1,10) d, SUM(kcal) kcal, SUM(protein_g) protein_g, SUM(carbs_g) carbs_g, SUM(fat_g) fat_g"
            " FROM meals WHERE user_id=? AND substr(eaten_at,1,10) BETWEEN ? AND ? GROUP BY d",
            (user_id, start.isoformat(), end_d.isoformat()))
        by_day = {r["d"]: dict(r) for r in rows}
        out = []
        for i in range(days):
            d = (start + timedelta(days=i)).isoformat()
            r = by_day.get(d, {})
            out.append({"date": d, **{k: round(r.get(k) or 0.0, 1) for k in ("kcal", "protein_g", "carbs_g", "fat_g")}})
        return out

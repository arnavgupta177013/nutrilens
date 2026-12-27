# NutriLens: grounded nutrition estimation for Indian meals

Take a photo of a meal and get each food item, its estimated grams (with an uncertainty range) and a nutrition breakdown grounded in food-composition tables. You also get an LLM explanation you can question, and a dashboard for daily intake and trends. The repo includes evaluation scripts for benchmarking it on weighed meals.

<p align="center">
  <img src="docs/screenshot.png" width="48%" align="top" alt="NutriLens results for a photo of rajma chawal: 1150 kcal (range 747–1552), a table of foods with estimated grams, and a written explanation">
  <img src="docs/screenshot-dosa.png" width="48%" align="top" alt="NutriLens results for a photo of a dosa with green chutney: 423 kcal (range 351–495), a table of foods with estimated grams, and a written explanation">
</p>

<p align="center"><em>Real runs using Gemini 3.5 Flash-Lite. Nutrition values come from the approximate seed table, not IFCT 2017. Left: tomato, onion and chilli are not in the table, so they are flagged and left out of the totals. Right: the green chutney was matched to coconut chutney, the closest entry.</em></p>

```
photo ──► Vision LLM (Gemini / OpenAI / OpenRouter) ──► items + visual cues (count, katori, plate area, oil level, coin)
                                              │
            IFCT / USDA / recipe-derived ◄── RAG retriever (TF-IDF char n-grams | ChromaDB)
                     dishes                   │   unmatched → flagged, never guessed
                                              ▼
                         Portion model: count · container volume · plate area × reference scale
                                              │   + oil adjustment, low–high range
                                              ▼
                 nutrients per item + totals ──► LLM explanation / Q&A (cites food ids)
                                              ▼
                       SQLite meal log ──► dashboard (daily vs goals, 7-day trends, history)
```

## What's in the box
| Path | What it does |
|---|---|
| `backend/app/knowledge.py` | Loads food tables (per 100 g) and merges seed, IFCT, USDA and custom dishes |
| `backend/app/rag.py` | Retrieval with a match threshold. TF-IDF shortlists rows, then whole-word comparison handles spellings like "chapathi" and "sambhar"; ChromaDB is optional |
| `backend/app/portion.py` | Three-path portion estimator, reference-object scaling, oil-level fat adjustment, uncertainty ranges |
| `backend/app/providers/` | Gemini, OpenAI, OpenRouter and Mock providers (stdlib HTTP, no SDK lock-in) |
| `backend/app/pipeline.py` | End-to-end analysis, user-correction recompute, grounded explanation and Q&A |
| `backend/app/storage.py` | Meal log, goals, daily totals, trends |
| `backend/app/main.py` | FastAPI endpoints |
| `backend/scripts/` | `ingest_ifct.py`, `ingest_usda.py`, `build_dishes.py` (recipe → cooked-dish nutrients) |
| `frontend/` | React + Vite app: Analyse (editable results, ask a question), Dashboard, History |
| `research/eval/` | `run_benchmark.py` (4-config ablation), `evaluate.py` (MAE/MAPE/subgroups/bootstrap CI), synthetic demo data |

## Run it
```bash
# backend
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # add GEMINI_API_KEY, OPENAI_API_KEY or OPENROUTER_API_KEY; mock mode works without keys
pytest -q               # 33 tests (the app reads backend/.env automatically)
uvicorn app.main:app --reload       # http://localhost:8000/docs

# frontend (second terminal)
cd frontend && npm install && npm run dev   # http://localhost:5173
```
On Windows (PowerShell), use `venv\Scripts\Activate.ps1` and `copy` in place of `source` and `cp`.

With `VISION_PROVIDER=mock`, every photo returns the same demo thali, so you can build the UI offline.

### API
`POST /api/analyze` (multipart `image`) · `POST /api/recompute` · `POST /api/ask` · `GET /api/foods/search?q=` · `POST/GET /api/meals` · `DELETE /api/meals/{id}` · `GET /api/dashboard/daily` · `GET /api/dashboard/trends?days=7` · `PUT /api/goals`

## Food matching score
Measured on 40 hand-written food names that were not used for tuning (`research/eval/matching/test.csv`):

| | Before | After |
|---|---|---|
| In the table, matched to the right row | 24/25 | 23/25 |
| Not in the table, correctly rejected | 12/15 | 15/15 |
| **Overall** | **36/40** | **38/40** |

"Before" scored shared letter fragments, so "ice cream" matched "steamed rice". "After" compares whole words. The method and the cutoff (0.60) were chosen on a separate list of 40 names (`tune.csv`). This is a small test of name matching only; it does not measure photo recognition, portions or nutrition accuracy.

```bash
cd research/eval && python evaluate_matching.py --names matching/test.csv --details
```

## Design decisions worth talking about in interviews
- **The LLM never produces nutrient numbers.** It only detects items and visual cues. Numbers come from retrieved table rows, so they can be audited and cited.
- **Unmatched foods are flagged, not guessed.** Below `MIN_MATCH_SCORE`, an item is excluded from the totals and the user can pick a match.
- **Uncertainty is part of the output.** Every estimate has a low–high range, and the range widens when there's no reference object.
- **Hidden fat is explicit.** The oil level shifts fat per 100 g using a category-specific delta. It's a measurable assumption that can be tested on weighed meals.
- **User corrections are data.** Edited names and grams go through `/api/recompute`. Log them to measure and improve the model.

## ⚠️ Before you use the numbers
- `backend/data/foods_seed.csv` holds **approximate seed values** so the system runs end-to-end. They are **not IFCT 2017 figures.** Replace or extend them with official data (`scripts/ingest_ifct.py`, `scripts/ingest_usda.py`) before any real use or research claim. Unit weights, densities and serveware volumes in `portion.py` are starting priors too, so calibrate them on your weighed data.
- The numbers in `research/eval/demo_data/` are **synthetic**. They exist only to show the evaluation script working. Never report them.
- Default model names (`gemini-3.5-flash-lite`, `gpt-4.1-mini`, `google/gemini-3.8-flash` on OpenRouter) are set by environment variables. Check each provider's current model list.
- This is not medical advice.

## Roadmap
1. Collect the weighed dataset and ingest IFCT.
2. Run the benchmark across 2–3 models, then calibrate the portion priors and uncertainty on a training split.
3. Optional: fine-tune a segmentation model (SAM-style masks) on the IIIT thali data or your own masks to replace LLM area estimates, and compare.
4. Deploy (Render or Fly for the API, Vercel for the frontend), add auth, and put the live link on your resume.

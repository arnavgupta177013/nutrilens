import React, { useEffect, useState } from "react";
import { api } from "./api.js";

const r0 = (x) => Math.round(x ?? 0);

export default function App() {
  const [tab, setTab] = useState("analyse");
  return (
    <div className="app">
      <header>
        <h1>NutriLens</h1>
        <nav>
          {["analyse", "dashboard", "history"].map((t) => (
            <button key={t} className={tab === t ? "active" : ""} onClick={() => setTab(t)}>
              {t[0].toUpperCase() + t.slice(1)}
            </button>
          ))}
        </nav>
      </header>
      {tab === "analyse" && <Analyse onSaved={() => setTab("dashboard")} />}
      {tab === "dashboard" && <Dashboard />}
      {tab === "history" && <History />}
    </div>
  );
}

/* ------------------------------------------------------------ Analyse */
function Analyse({ onSaved }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [mealType, setMealType] = useState("lunch");

  const pick = (f) => {
    setFile(f);
    setPreview(f ? URL.createObjectURL(f) : null);
    setResult(null);
    setAnswer("");
  };

  const run = async () => {
    setBusy(true); setError("");
    try { setResult(await api.analyze(file)); } catch (e) { setError(e.message); }
    setBusy(false);
  };

  // User corrections: rename an item or set its weight, then recompute.
  const edit = async (idx, patch) => {
    const items = result.items.map((it, i) => ({
      name: it.food_name || it.detected_name,
      user_grams: it.grams,
      ...(i === idx ? patch : {}),
    }));
    setResult(await api.recompute(items));
  };

  const ask = async () => {
    if (!question.trim()) return;
    setAnswer("Thinking…");
    try { setAnswer((await api.ask(result, question)).answer); } catch (e) { setAnswer(e.message); }
  };

  const save = async () => { await api.saveMeal(result, mealType); onSaved(); };

  return (
    <main>
      <section className="card upload">
        <input type="file" accept="image/*" capture="environment" onChange={(e) => pick(e.target.files[0])} />
        {preview && <img src={preview} alt="meal" />}
        <p className="hint">Tip: place a ₹10 coin or a card next to the plate for better portion estimates.</p>
        <button disabled={!file || busy} onClick={run}>{busy ? "Analysing…" : "Analyse meal"}</button>
        {error && <p className="error">{error}</p>}
      </section>

      {result && (
        <>
          <section className="card">
            <div className="totals">
              <Stat label="Calories" value={`${r0(result.total.kcal)} kcal`}
                    sub={`${r0(result.total_low.kcal)}–${r0(result.total_high.kcal)}`} />
              <Stat label="Protein" value={`${r0(result.total.protein_g)} g`} />
              <Stat label="Carbs" value={`${r0(result.total.carbs_g)} g`} />
              <Stat label="Fat" value={`${r0(result.total.fat_g)} g`} />
            </div>
            {!result.reference_used && <p className="hint">No reference object seen — portion ranges are wider.</p>}
          </section>

          <section className="card">
            <table>
              <thead><tr><th>Food</th><th>Grams</th><th>kcal</th><th>Protein</th><th>How</th></tr></thead>
              <tbody>
                {result.items.map((it, i) => (
                  <tr key={i} className={it.matched ? "" : "unmatched"}>
                    <td>
                      <FoodName item={it} onPick={(name) => edit(i, { name, user_grams: it.grams })} />
                    </td>
                    <td>
                      <input type="number" defaultValue={r0(it.grams)} min="0"
                             onBlur={(e) => Number(e.target.value) !== r0(it.grams) && edit(i, { user_grams: Number(e.target.value) })} />
                      <div className="hint">{r0(it.grams_low)}–{r0(it.grams_high)}</div>
                    </td>
                    <td>{it.matched ? r0(it.nutrients.kcal) : "—"}</td>
                    <td>{it.matched ? `${it.nutrients.protein_g} g` : "—"}</td>
                    <td className="hint" title={it.portion_note}>{it.portion_method}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>

          <section className="card">
            <h3>Why these numbers</h3>
            <p>{result.explanation}</p>
            <div className="row">
              <input placeholder="Ask about this meal, e.g. how can I add 15 g protein?" value={question}
                     onChange={(e) => setQuestion(e.target.value)} onKeyDown={(e) => e.key === "Enter" && ask()} />
              <button onClick={ask}>Ask</button>
            </div>
            {answer && <p className="answer">{answer}</p>}
          </section>

          <section className="card row">
            <select value={mealType} onChange={(e) => setMealType(e.target.value)}>
              {["breakfast", "lunch", "snack", "dinner"].map((m) => <option key={m}>{m}</option>)}
            </select>
            <button onClick={save}>Save to log</button>
          </section>
        </>
      )}
    </main>
  );
}

function FoodName({ item, onPick }) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const [opts, setOpts] = useState(item.candidates || []);
  useEffect(() => {
    if (q.length < 2) return;
    const t = setTimeout(() => api.searchFoods(q).then(setOpts), 250);
    return () => clearTimeout(t);
  }, [q]);
  return (
    <div className="foodname">
      <span onClick={() => setOpen(!open)}>
        {item.food_name || item.detected_name}
        {!item.matched && <em> (not found — tap to fix)</em>}
      </span>
      {item.food_id && <span className="src">{item.food_id}</span>}
      {open && (
        <div className="picker">
          <input autoFocus placeholder="Search food…" value={q} onChange={(e) => setQ(e.target.value)} />
          {opts.map((o) => (
            <div key={o.food_id} onClick={() => { setOpen(false); onPick(o.name); }}>{o.name}</div>
          ))}
        </div>
      )}
    </div>
  );
}

/* ---------------------------------------------------------- Dashboard */
function Dashboard() {
  const [day, setDay] = useState(null);
  const [trend, setTrend] = useState([]);
  useEffect(() => { api.daily().then(setDay); api.trends(7).then(setTrend); }, []);
  if (!day) return <main><p>Loading…</p></main>;
  const { totals, goals } = day;
  return (
    <main>
      <section className="card totals">
        <Progress label="Calories" value={totals.kcal} goal={goals.kcal} unit="kcal" />
        <Progress label="Protein" value={totals.protein_g} goal={goals.protein_g} unit="g" />
        <Stat label="Meals today" value={day.meals} />
      </section>
      <section className="card">
        <h3>Last 7 days — calories</h3>
        <Bars data={trend} field="kcal" goal={goals.kcal} />
        <h3>Last 7 days — protein (g)</h3>
        <Bars data={trend} field="protein_g" goal={goals.protein_g} />
      </section>
      <Goals goals={goals} onSaved={() => api.daily().then(setDay)} />
    </main>
  );
}

function Goals({ goals, onSaved }) {
  const [k, setK] = useState(goals.kcal);
  const [p, setP] = useState(goals.protein_g);
  return (
    <section className="card row">
      <label>Calorie goal <input type="number" value={k} onChange={(e) => setK(+e.target.value)} /></label>
      <label>Protein goal (g) <input type="number" value={p} onChange={(e) => setP(+e.target.value)} /></label>
      <button onClick={() => api.setGoals(k, p).then(onSaved)}>Save goals</button>
    </section>
  );
}

function Bars({ data, field, goal }) {
  const max = Math.max(goal || 0, ...data.map((d) => d[field]), 1);
  return (
    <div className="bars">
      {data.map((d) => (
        <div key={d.date} className="bar" title={`${d.date}: ${r0(d[field])}`}>
          <div className="fill" style={{ height: `${(d[field] / max) * 100}%` }} />
          <span>{d.date.slice(5)}</span>
        </div>
      ))}
      {goal && <div className="goal" style={{ bottom: `${(goal / max) * 100}%` }} />}
    </div>
  );
}

/* ------------------------------------------------------------ History */
function History() {
  const [meals, setMeals] = useState([]);
  const load = () => api.meals().then(setMeals);
  useEffect(() => { load(); }, []);
  return (
    <main>
      {meals.length === 0 && <p className="hint">No meals logged yet.</p>}
      {meals.map((m) => (
        <section key={m.id} className="card">
          <div className="row spread">
            <strong>{m.meal_type || "meal"} · {new Date(m.eaten_at).toLocaleString()}</strong>
            <button className="ghost" onClick={() => api.deleteMeal(m.id).then(load)}>Delete</button>
          </div>
          <p>{r0(m.kcal)} kcal · P {r0(m.protein_g)} g · C {r0(m.carbs_g)} g · F {r0(m.fat_g)} g</p>
          <p className="hint">{m.items.filter((i) => i.matched).map((i) => `${i.food_name} ${r0(i.grams)}g`).join(", ")}</p>
        </section>
      ))}
    </main>
  );
}

/* ------------------------------------------------------------ bits */
function Stat({ label, value, sub }) {
  return <div className="stat"><div className="label">{label}</div><div className="value">{value}</div>{sub && <div className="hint">{sub}</div>}</div>;
}
function Progress({ label, value, goal, unit }) {
  const pct = Math.min(100, (value / goal) * 100 || 0);
  return (
    <div className="stat">
      <div className="label">{label}</div>
      <div className="value">{r0(value)} / {r0(goal)} {unit}</div>
      <div className="progress"><div style={{ width: `${pct}%` }} /></div>
    </div>
  );
}

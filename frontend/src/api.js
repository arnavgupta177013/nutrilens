async function req(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
  return res.json();
}
const json = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  analyze: (file) => {
    const fd = new FormData();
    fd.append("image", file);
    return req("/api/analyze", { method: "POST", body: fd });
  },
  recompute: (items) => req("/api/recompute", json("POST", { items })),
  ask: (result, question) => req("/api/ask", json("POST", { result, question })),
  searchFoods: (q) => req(`/api/foods/search?q=${encodeURIComponent(q)}`),
  saveMeal: (result, meal_type) => req("/api/meals", json("POST", { result, meal_type })),
  meals: () => req("/api/meals"),
  deleteMeal: (id) => req(`/api/meals/${id}`, { method: "DELETE" }),
  daily: () => req("/api/dashboard/daily"),
  trends: (days = 7) => req(`/api/dashboard/trends?days=${days}`),
  setGoals: (kcal, protein_g) => req("/api/goals", json("PUT", { kcal, protein_g })),
};

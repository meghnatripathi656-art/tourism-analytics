"""
Step 4: Recommendation system - popularity baseline, collaborative filtering (item-based),
content-based filtering and a hybrid. Leave-one-out evaluation (RMSE, HitRate@5, MAP@5).
Outputs: models/recommender.pkl, data/recommender_results.json, charts/r_*.png
"""
import pandas as pd, numpy as np, joblib, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid", palette="viridis")
import os
P = os.path.dirname(os.path.abspath(__file__))
for _d in ("data", "charts", "models"): os.makedirs(os.path.join(P, _d), exist_ok=True)
df = pd.read_csv(f"{P}/data/tourism_clean.csv")

items = (df.drop_duplicates("AttractionId")[["AttractionId", "Attraction", "AttractionType", "AttractionCity", "AttractionAddress"]]
           .sort_values("AttractionId").reset_index(drop=True))
iid = {a: k for k, a in enumerate(items.AttractionId)}
n_items = len(items)

# ---- user-item matrix (mean rating when a user rated one attraction more than once) ----
ui = df.groupby(["UserId", "AttractionId"]).Rating.mean().reset_index()
users = np.sort(ui.UserId.unique()); uid = {u: k for k, u in enumerate(users)}
R = np.zeros((len(users), n_items)); M = np.zeros_like(R, dtype=bool)
for u, a, r in zip(ui.UserId, ui.AttractionId, ui.Rating):
    R[uid[u], iid[a]] = r; M[uid[u], iid[a]] = True
print("user-item matrix", R.shape, "density", round(M.mean(), 4))

# ---- content similarity (type + destination one-hot) ----
feat = pd.concat([pd.get_dummies(items.AttractionType), pd.get_dummies(items.AttractionCity)], axis=1).astype(float).values
fn = feat / np.linalg.norm(feat, axis=1, keepdims=True)
S_content = fn @ fn.T

def cosine(A):
    n = np.linalg.norm(A, axis=0); n[n == 0] = 1
    return (A.T @ A) / np.outer(n, n)

def build(Rm, Mm):
    """returns item means, rating-based (mean-centred) item sim, implicit (binary) item sim"""
    cnt = Mm.sum(0); mu = np.where(cnt > 0, Rm.sum(0) / np.maximum(cnt, 1), Rm[Mm].mean())
    Rc = np.where(Mm, Rm - mu, 0.0)
    S_r = cosine(Rc); np.fill_diagonal(S_r, 0)
    S_b = cosine(Mm.astype(float)); np.fill_diagonal(S_b, 0)
    return mu, S_r, S_b

def minmax(x):
    lo, hi = np.nanmin(x), np.nanmax(x)
    return (x - lo) / (hi - lo + 1e-9)

def scores(model, ru, mu, S_r, S_b, pop):
    """ru: rating vector of one user (0 = not rated). returns score per item"""
    seen = ru > 0
    if model == "Popularity":
        return pop.copy()
    if model == "CF (rating-based)":
        # predicted rating = item mean + weighted deviation of the user's other ratings
        dev = np.where(seen, ru - mu, 0.0)
        num = S_r @ dev; den = np.abs(S_r[:, seen]).sum(1) + 1e-9
        return mu + num / den
    if model == "CF (co-visit)":
        return S_b[:, seen].sum(1) / max(seen.sum(), 1)
    if model == "Content-based":
        w = np.where(seen, ru, 0.0)
        return (S_content @ w) / max(w.sum(), 1e-9)
    if model == "Hybrid":
        # co-visit CF (what similar users also visited) + content similarity + popularity/quality prior
        b = scores("CF (co-visit)", ru, mu, S_r, S_b, pop)
        c = scores("Content-based", ru, mu, S_r, S_b, pop)
        return 0.6 * minmax(b) + 0.2 * minmax(c) + 0.2 * minmax(pop)

# ---- leave-one-out split: users with >= 2 distinct attractions ----
rng = np.random.default_rng(42)
elig = np.where(M.sum(1) >= 2)[0]
hold_item = np.array([rng.choice(np.where(M[u])[0]) for u in elig])
Rtr, Mtr = R.copy(), M.copy()
Rtr[elig, hold_item] = 0; Mtr[elig, hold_item] = False
mu, S_r, S_b = build(Rtr, Mtr)
pop = (Mtr.sum(0) / Mtr.sum(0).max()) * 0.5 + minmax(mu) * 0.5   # popularity + quality
print("eligible users for evaluation:", len(elig))

models = ["Popularity", "CF (rating-based)", "CF (co-visit)", "Content-based", "Hybrid"]
rows = []
true_r = R[elig, hold_item]
for mdl in models:
    se, hits, aps, n_rank = [], 0, 0.0, 0
    preds = []
    for u, h, tr in zip(elig, hold_item, true_r):
        s = scores(mdl, Rtr[u], mu, S_r, S_b, pop)
        # rating prediction quality (only for models that output rating-scale scores)
        if mdl in ("CF (rating-based)", "Popularity"):
            p = s[h] if mdl == "CF (rating-based)" else mu[h]
            se.append((np.clip(p, 1, 5) - tr) ** 2)
        if tr >= 4:                                       # held-out item the user liked
            cand = np.where(~Mtr[u])[0]                   # unseen attractions only
            order = cand[np.argsort(-s[cand])]
            rank = int(np.where(order == h)[0][0]) + 1
            n_rank += 1
            if rank <= 5: hits += 1; aps += 1.0 / rank
    rows.append({"Model": mdl, "RMSE": (np.mean(se) ** .5) if se else np.nan,
                 "HitRate@5": hits / n_rank, "MAP@5": aps / n_rank})
res = pd.DataFrame(rows).round(4)
res.loc[res.Model == "Popularity", "Model"] = "Popularity (item-mean rating baseline)"
print(res.to_string(index=False))
best = res.sort_values("MAP@5", ascending=False).iloc[0].Model
print("Best by MAP@5:", best)

fig, ax = plt.subplots(figsize=(8, 4))
res.set_index("Model")[["HitRate@5", "MAP@5"]].plot(kind="bar", ax=ax); ax.set_xlabel(""); ax.set_title("Recommender Comparison (leave-one-out)")
plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.savefig(f"{P}/charts/r1_recommender_comparison.png", dpi=130); plt.close()

# ---- fit on FULL data for deployment ----
mu_f, S_r_f, S_b_f = build(R, M)
pop_f = (M.sum(0) / M.sum(0).max()) * 0.5 + minmax(mu_f) * 0.5
joblib.dump({"items": items, "mu": mu_f, "S_r": S_r_f, "S_b": S_b_f, "S_content": S_content, "pop": pop_f, "counts": M.sum(0)},
            f"{P}/models/recommender.pkl")
res.to_json(f"{P}/data/recommender_results.json", orient="records", indent=2)

# example output for the report
ex_user = elig[0]
s = scores("Hybrid", R[ex_user], mu_f, S_r_f, S_b_f, pop_f); cand = np.where(~M[ex_user])[0]
top = cand[np.argsort(-s[cand])][:5]
print("\nExample - user", users[ex_user], "visited:", list(items.Attraction[M[ex_user]]))
print("Top-5 hybrid recommendations:", list(items.Attraction[top]))

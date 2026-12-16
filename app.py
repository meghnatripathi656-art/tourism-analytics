"""
Tourism Experience Analytics - Streamlit app
Run:  streamlit run app.py
Features: (1) visit-mode prediction + personalised attraction recommendations,
          (2) rating predictor, (3) interactive dashboard, (4) model results.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="Tourism Experience Analytics", page_icon="🧭", layout="wide")


# ----------------------------------------------------------------- loading
@st.cache_data
def load_data():
    return pd.read_csv(BASE / "data" / "tourism_clean.csv")


@st.cache_resource
def load_models():
    return (joblib.load(BASE / "models" / "visit_mode_model.pkl"),
            joblib.load(BASE / "models" / "rating_model.pkl"),
            joblib.load(BASE / "models" / "recommender.pkl"))


df = load_data()
cls, reg, rec = load_models()
items = rec["items"].reset_index(drop=True)
MODES = cls["classes"]
PEAK = [6, 7, 8, 12]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

geo = df.drop_duplicates("Country")[["Continent", "Region", "Country"]].sort_values("Country")
item_stats = df.groupby("AttractionId").Rating.agg(AvgRating="mean", Visits="count").reset_index()
items = items.merge(item_stats, on="AttractionId")
items["Popularity"] = items.Visits


def minmax(x):
    x = np.asarray(x, dtype=float)
    return (x - x.min()) / (x.max() - x.min() + 1e-9)


def predict_mode_probs(country, month, att_type=None):
    """Average predicted visit-mode probabilities over the attractions (weighted by popularity)."""
    g = geo[geo.Country == country].iloc[0]
    pool = items if att_type in (None, "Any") else items[items.AttractionType == att_type]
    X = pd.DataFrame({
        "Continent": g.Continent, "Region": g.Region, "Country": country,
        "AttractionType": pool.AttractionType.values, "Attraction": pool.Attraction.values,
        "AttractionCity": pool.AttractionCity.values, "VisitMonth": month,
        "IsPeakSeason": int(month in PEAK), "IsDomestic": int(country == "Indonesia"),
        "AttractionPopularity": pool.Popularity.values})
    p = cls["pipeline"].predict_proba(X[cls["cat"] + cls["num"]])
    return pd.Series(np.average(p, axis=0, weights=pool.Popularity.values), index=MODES)


def recommend(liked_ids, mode, top_n=5):
    """Hybrid recommender (co-visit CF + content + popularity) re-ranked by fit with the visit mode."""
    idx = {a: k for k, a in enumerate(items.AttractionId)}
    seen = np.zeros(len(items), dtype=bool)
    for a in liked_ids:
        seen[idx[a]] = True
    pop = rec["pop"]
    if seen.any():
        cf = rec["S_b"][:, seen].sum(1) / seen.sum()
        cb = (rec["S_content"] @ seen.astype(float)) / seen.sum()
        base = 0.6 * minmax(cf) + 0.2 * minmax(cb) + 0.2 * minmax(pop)
        mode_txt = "similar users + similar attraction types"
    else:
        base = minmax(pop)
        mode_txt = "overall popularity and ratings"
    # visit-mode fit: how over-represented the mode is at each attraction
    share_all = (df.VisitModeName == mode).mean()
    share_item = df[df.VisitModeName == mode].groupby("AttractionId").size() / df.groupby("AttractionId").size()
    lift = np.array([share_item.get(a, 0) / share_all for a in items.AttractionId])
    score = 0.7 * base + 0.3 * minmax(lift)
    out = items.assign(Score=score, ModeFit=lift)
    out = out[~seen].sort_values("Score", ascending=False).head(top_n)
    out["Why"] = [f"Based on {mode_txt}; {l:.1f}x more popular with {mode} travellers than average" for l in out.ModeFit]
    return out[["Attraction", "AttractionType", "AttractionCity", "AvgRating", "Visits", "Why"]].rename(
        columns={"AttractionType": "Type", "AttractionCity": "Destination", "AvgRating": "Avg rating"})


# ----------------------------------------------------------------- UI
st.title("🧭 Tourism Experience Analytics")
st.caption("Visit-mode prediction, rating prediction and personalised attraction recommendations "
           "for Bali, Malang and Yogyakarta (Indonesia)")

tab1, tab2, tab3, tab4 = st.tabs(["🎯 Predict & Recommend", "⭐ Rating Predictor", "📊 Dashboard", "🧪 Model Results"])

# ---------------- tab 1
with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Your details")
        continent = st.selectbox("Continent", sorted(geo.Continent.unique()), index=sorted(geo.Continent.unique()).index("Asia"))
        country = st.selectbox("Country", geo[geo.Continent == continent].Country.tolist())
        month = st.selectbox("Month of travel", range(1, 13), format_func=lambda m: MONTHS[m - 1], index=6)
        att_type = st.selectbox("Preferred attraction type", ["Any"] + sorted(items.AttractionType.unique()))
        pref_mode = st.selectbox("Preferred visit mode (optional)", ["Let the model decide"] + MODES)
        liked = st.multiselect("Attractions you have already visited / liked", items.Attraction.tolist())
        go = st.button("Get my predictions", type="primary")

    with c2:
        if go:
            probs = predict_mode_probs(country, month, att_type)
            top_mode = probs.idxmax()
            st.subheader(f"Predicted visit mode: **{top_mode}**")
            fig = px.bar(probs.mul(100).round(1).rename("Probability (%)").reset_index().rename(columns={"index": "Visit mode"}),
                         x="Probability (%)", y="Visit mode", orientation="h", color="Visit mode", text="Probability (%)")
            fig.update_layout(showlegend=False, height=280, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig)
            mode_used = top_mode if pref_mode == "Let the model decide" else pref_mode
            liked_ids = items[items.Attraction.isin(liked)].AttractionId.tolist()
            st.subheader(f"Recommended attractions for a **{mode_used}** trip")
            recs = recommend(liked_ids, mode_used)
            recs["Avg rating"] = recs["Avg rating"].round(2)
            st.dataframe(recs, hide_index=True)
            st.caption("Note: the model is trained on how visitors from your country/continent travel; "
                       "Business and Solo are rare classes, so their probabilities are naturally low.")
        else:
            st.info("Fill in your details on the left and press **Get my predictions**.")

# ---------------- tab 2
with tab2:
    st.subheader("Predict the rating a visitor is likely to give")
    c1, c2, c3 = st.columns(3)
    r_cont = c1.selectbox("Visitor continent", sorted(geo.Continent.unique()), key="rc", index=sorted(geo.Continent.unique()).index("Asia"))
    r_country = c1.selectbox("Visitor country", geo[geo.Continent == r_cont].Country.tolist(), key="rco")
    r_att = c2.selectbox("Attraction", items.Attraction.tolist())
    r_mode = c2.selectbox("Visit mode", MODES, key="rm", index=1)
    r_month = c3.selectbox("Month", range(1, 13), format_func=lambda m: MONTHS[m - 1], key="rmo", index=6)
    r_year = c3.slider("Year", 2013, 2025, 2019)
    if st.button("Predict rating", type="primary"):
        it = items[items.Attraction == r_att].iloc[0]
        g = geo[geo.Country == r_country].iloc[0]
        X = pd.DataFrame([{
            "Continent": g.Continent, "Region": g.Region, "Country": r_country, "VisitModeName": r_mode,
            "AttractionType": it.AttractionType, "AttractionCity": it.AttractionCity, "Attraction": r_att,
            "VisitYear": r_year, "VisitMonth": r_month, "IsPeakSeason": int(r_month in PEAK),
            "IsDomestic": int(r_country == "Indonesia"), "AttractionPopularity": it.Popularity,
            "AttractionAvgRating": reg["att_mean"].get(it.AttractionId, reg["glob_mean"])}])
        pred = float(np.clip(reg["pipeline"].predict(X[reg["cat"] + reg["num"]])[0], 1, 5))
        st.metric("Predicted rating (1-5)", f"{pred:.2f}", delta=f"{pred - it.AvgRating:+.2f} vs attraction average ({it.AvgRating:.2f})")
        if pred < 3.8:
            st.warning("Below-average expected satisfaction for this combination: consider improving services or setting expectations.")

# ---------------- tab 3
with tab3:
    st.subheader("Tourism dashboard")
    f1, f2 = st.columns(2)
    sel_cont = f1.multiselect("Filter by user continent", sorted(df.Continent.unique()), default=sorted(df.Continent.unique()))
    sel_year = f2.slider("Visit years", int(df.VisitYear.min()), int(df.VisitYear.max()), (2013, 2022))
    d = df[df.Continent.isin(sel_cont) & df.VisitYear.between(*sel_year)]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Visits", f"{len(d):,}"); k2.metric("Unique users", f"{d.UserId.nunique():,}")
    k3.metric("Avg rating", f"{d.Rating.mean():.2f}"); k4.metric("Top attraction", d.Attraction.value_counts().idxmax() if len(d) else "-")

    a, b = st.columns(2)
    top = d.groupby("Attraction").Rating.agg(Visits="count", Avg="mean").sort_values("Visits").tail(10).reset_index()
    a.plotly_chart(px.bar(top, x="Visits", y="Attraction", orientation="h", color="Avg", title="Top 10 attractions (colour = avg rating)",
                          color_continuous_scale="viridis"))
    ctry = d.drop_duplicates("UserId").Country.value_counts().head(10).sort_values().reset_index()
    ctry.columns = ["Country", "Users"]
    b.plotly_chart(px.bar(ctry, x="Users", y="Country", orientation="h", title="Top 10 visitor countries"))

    a, b = st.columns(2)
    seg = pd.crosstab(d.Continent, d.VisitModeName, normalize="index").mul(100).round(1).reset_index().melt("Continent", var_name="Visit mode", value_name="Share %")
    a.plotly_chart(px.bar(seg, x="Continent", y="Share %", color="Visit mode", title="User segments: visit mode by continent"))
    mth = d.groupby("VisitMonth").size().reset_index(name="Visits")
    mth["Month"] = mth.VisitMonth.map(lambda m: MONTHS[m - 1])
    b.plotly_chart(px.line(mth, x="Month", y="Visits", markers=True, title="Seasonality: visits by month"))

    a, b = st.columns(2)
    typ = d.groupby("AttractionType").Rating.agg(Visits="count", Avg="mean").reset_index()
    a.plotly_chart(px.scatter(typ, x="Visits", y="Avg", size="Visits", text="AttractionType", title="Attraction types: popularity vs rating"),
                   )
    dest = d.groupby(["AttractionCity", "VisitModeName"]).size().reset_index(name="Visits")
    b.plotly_chart(px.bar(dest, x="AttractionCity", y="Visits", color="VisitModeName", title="Destinations by visit mode"))

# ---------------- tab 4
with tab4:
    st.subheader("Model comparison (test set, users never seen in training)")
    res = json.load(open(BASE / "data" / "model_results.json"))
    st.markdown("**Classification: visit mode**")
    st.dataframe(pd.DataFrame(res["classification"]).round(3), hide_index=True)
    st.markdown("**Regression: rating**")
    st.dataframe(pd.DataFrame(res["regression"]).round(3), hide_index=True)
    st.markdown("**Recommendation (leave-one-out)**")
    st.dataframe(pd.DataFrame(json.load(open(BASE / "data" / "recommender_results.json"))).round(3), hide_index=True)

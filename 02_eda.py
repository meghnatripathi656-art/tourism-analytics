"""Step 2: Exploratory Data Analysis - saves charts to charts/ and key stats to data/eda_summary.txt"""
import os, pandas as pd, numpy as np, matplotlib
BASE = os.path.dirname(os.path.abspath(__file__))
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import chi2_contingency

sns.set_theme(style="whitegrid", palette="viridis")
df = pd.read_csv(os.path.join(BASE, "data", "tourism_clean.csv"))
CH = os.path.join(BASE, "charts"); os.makedirs(CH, exist_ok=True)
out = []

def save(name):
    plt.tight_layout(); plt.savefig(f"{CH}/{name}.png", dpi=130); plt.close()

# 1 users by continent
u = df.drop_duplicates("UserId")
fig, ax = plt.subplots(figsize=(7, 4))
order = u.Continent.value_counts().index
sns.countplot(data=u, y="Continent", order=order, ax=ax)
ax.set_title("Unique Users by Continent"); ax.set_xlabel("Users")
save("01_users_by_continent")

# 2 top 10 countries
fig, ax = plt.subplots(figsize=(7, 4.5))
top = u.Country.value_counts().head(10)
sns.barplot(x=top.values, y=top.index, ax=ax)
ax.set_title("Top 10 Visitor Countries"); ax.set_xlabel("Users")
save("02_top_countries")

# 3 rating distribution
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df, x="Rating", ax=ax)
ax.set_title("Rating Distribution")
save("03_rating_distribution")

# 4 visit mode
fig, ax = plt.subplots(figsize=(6.5, 4))
order = df.VisitModeName.value_counts().index
sns.countplot(data=df, x="VisitModeName", order=order, ax=ax)
ax.set_title("Visits by Visit Mode"); ax.set_xlabel("")
save("04_visit_mode")

# 5 attraction types: popularity + avg rating
g = df.groupby("AttractionType").Rating.agg(["count", "mean"]).sort_values("count", ascending=False)
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(x=g["count"], y=g.index, ax=ax)
for i, (c, m) in enumerate(zip(g["count"], g["mean"])):
    ax.text(c, i, f"  avg {m:.2f}", va="center", fontsize=8)
ax.set_title("Attraction Types: Visits and Average Rating"); ax.set_xlabel("Visits")
save("05_attraction_type_popularity")

# 6 top 10 attractions
g2 = df.groupby("Attraction").Rating.agg(["count", "mean"]).sort_values("count", ascending=False).head(10)
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(x=g2["count"], y=g2.index, ax=ax)
ax.set_title("Top 10 Most Visited Attractions"); ax.set_xlabel("Visits")
save("06_top_attractions")

# 7 lowest / highest rated (>=100 visits)
g3 = df.groupby("Attraction").Rating.agg(["count", "mean"]); g3 = g3[g3["count"] >= 100].sort_values("mean")
fig, ax = plt.subplots(figsize=(8, 6))
sns.barplot(x=g3["mean"], y=g3.index, ax=ax); ax.set_xlim(3, 5)
ax.set_title("Average Rating by Attraction (100+ visits)"); ax.set_xlabel("Avg rating")
save("07_attraction_avg_rating")

# 8 visits by year and month
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df.groupby("VisitYear").size().plot(kind="bar", ax=axes[0]); axes[0].set_title("Visits per Year")
df.groupby("VisitMonth").size().plot(kind="bar", ax=axes[1]); axes[1].set_title("Visits per Month (seasonality)")
save("08_trend_year_month")

# 9 visit mode by continent (row %)
ct = pd.crosstab(df.Continent, df.VisitModeName, normalize="index") * 100
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.heatmap(ct, annot=True, fmt=".0f", cmap="viridis", ax=ax)
ax.set_title("Visit Mode Share (%) by User Continent")
save("09_mode_by_continent")

# 10 rating by visit mode
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(data=df, x="VisitModeName", y="Rating", errorbar=None, ax=ax); ax.set_ylim(3.5, 4.6)
ax.set_title("Average Rating by Visit Mode"); ax.set_xlabel("")
save("10_rating_by_mode")

# 11 attraction type x visit mode
ct2 = pd.crosstab(df.AttractionType, df.VisitModeName, normalize="index") * 100
fig, ax = plt.subplots(figsize=(9, 6))
sns.heatmap(ct2, annot=True, fmt=".0f", cmap="viridis", ax=ax)
ax.set_title("Visit Mode Share (%) by Attraction Type")
save("11_mode_by_attraction_type")

# 12 avg rating by month / continent
piv = df.pivot_table(index="Continent", columns="VisitMonth", values="Rating", aggfunc="mean")
fig, ax = plt.subplots(figsize=(10, 3.8))
sns.heatmap(piv, annot=True, fmt=".2f", cmap="viridis", ax=ax)
ax.set_title("Average Rating: User Continent x Month")
save("12_rating_continent_month")

# 13 attraction city
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df, x="AttractionCity", order=df.AttractionCity.value_counts().index, ax=ax)
ax.set_title("Visits by Destination"); ax.set_xlabel("")
save("13_destination")

# --- statistics ---
chi, p, dof, _ = chi2_contingency(pd.crosstab(df.Continent, df.VisitModeName))
out.append(f"Chi-square Continent vs VisitMode: chi2={chi:.1f}, dof={dof}, p={p:.3g}")
chi, p, dof, _ = chi2_contingency(pd.crosstab(df.AttractionType, df.VisitModeName))
out.append(f"Chi-square AttractionType vs VisitMode: chi2={chi:.1f}, dof={dof}, p={p:.3g}")
out.append(f"Mean rating {df.Rating.mean():.2f}; share of 4-5 star ratings {(df.Rating>=4).mean()*100:.1f}%; share of 1-2 star {(df.Rating<=2).mean()*100:.1f}%")
out.append("Visit mode share %:\n" + (df.VisitModeName.value_counts(normalize=True)*100).round(1).to_string())
out.append("Top continents (users %):\n" + (u.Continent.value_counts(normalize=True)*100).round(1).to_string())
out.append("Top 5 countries:\n" + u.Country.value_counts().head(5).to_string())
out.append("Highest-rated attractions (100+ visits):\n" + g3.sort_values("mean", ascending=False).head(5).round(2).to_string())
out.append("Lowest-rated attractions (100+ visits):\n" + g3.head(5).round(2).to_string())
out.append("Peak months:\n" + df.groupby("VisitMonth").size().sort_values(ascending=False).head(3).to_string())
out.append("Visits by year:\n" + df.groupby("VisitYear").size().to_string())
out.append("Mode share by attraction type (%):\n" + ct2.round(0).to_string())
out.append("Mode share by continent (%):\n" + ct.round(0).to_string())
open(os.path.join(BASE, "data", "eda_summary.txt"), "w").write("\n\n".join(out))
print("\n\n".join(out))

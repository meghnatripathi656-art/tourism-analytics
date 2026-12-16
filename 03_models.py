"""
Step 3: Model building - Regression (rating) and Classification (visit mode)
Group split by UserId so the same user never appears in both train and test (no leakage).
Outputs: models/*.pkl, data/model_results.json, charts/m_*.png
"""
import pandas as pd, numpy as np, json, joblib, warnings, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error, accuracy_score,
                             precision_recall_fscore_support, f1_score, confusion_matrix, classification_report)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="viridis")

import os
P = os.path.dirname(os.path.abspath(__file__))
for _d in ("data", "charts", "models"): os.makedirs(os.path.join(P, _d), exist_ok=True)
df = pd.read_csv(f"{P}/data/tourism_clean.csv")
res = {}

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(gss.split(df, groups=df.UserId))
train, test = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
print("train", train.shape, "test", test.shape)

def ordinal(cats):
    return ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats)

# ======================= REGRESSION =======================
# attraction average rating computed on TRAIN only (avoids target leakage)
att_mean = train.groupby("AttractionId").Rating.mean()
glob_mean = train.Rating.mean()
for d in (train, test):
    d["AttractionAvgRating"] = d.AttractionId.map(att_mean).fillna(glob_mean)

reg_cat = ["Continent", "Region", "Country", "VisitModeName", "AttractionType", "AttractionCity", "Attraction"]
reg_num = ["VisitYear", "VisitMonth", "IsPeakSeason", "IsDomestic", "AttractionPopularity", "AttractionAvgRating"]
Xtr, Xte = train[reg_cat + reg_num], test[reg_cat + reg_num]
ytr, yte = train.Rating, test.Rating

def reg_pre(kind):
    if kind == "linear":
        return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), reg_cat), ("num", StandardScaler(), reg_num)])
    return ColumnTransformer([ordinal(reg_cat), ("num", "passthrough", reg_num)])

reg_models = {
    "Ridge Regression":   (Ridge(alpha=1.0), "linear"),
    "Random Forest":      (RandomForestRegressor(n_estimators=200, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=42), "tree"),
    "XGBoost":            (XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1), "tree"),
    "LightGBM":           (LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1), "tree"),
}
base_pred = np.full(len(yte), ytr.mean())
reg_rows = [{"Model": "Baseline (mean rating)", "R2": r2_score(yte, base_pred), "MSE": mean_squared_error(yte, base_pred),
             "RMSE": mean_squared_error(yte, base_pred) ** .5, "MAE": mean_absolute_error(yte, base_pred)}]
fitted_reg = {}
for name, (m, kind) in reg_models.items():
    pipe = Pipeline([("pre", reg_pre(kind)), ("m", m)]).fit(Xtr, ytr)
    p = np.clip(pipe.predict(Xte), 1, 5)
    reg_rows.append({"Model": name, "R2": r2_score(yte, p), "MSE": mean_squared_error(yte, p),
                     "RMSE": mean_squared_error(yte, p) ** .5, "MAE": mean_absolute_error(yte, p)})
    fitted_reg[name] = pipe
reg_df = pd.DataFrame(reg_rows).round(4)
print("\nREGRESSION\n", reg_df.to_string(index=False))
best_reg_name = reg_df[reg_df.Model != "Baseline (mean rating)"].sort_values("R2", ascending=False).iloc[0].Model
print("Best regressor:", best_reg_name)
res["regression"] = reg_df.to_dict("records"); res["best_regressor"] = best_reg_name

# ======================= CLASSIFICATION =======================
cls_cat = ["Continent", "Region", "Country", "AttractionType", "Attraction", "AttractionCity"]
cls_num = ["VisitMonth", "IsPeakSeason", "IsDomestic", "AttractionPopularity"]
classes = ["Business", "Couples", "Family", "Friends", "Solo"]
cmap = {c: i for i, c in enumerate(classes)}
ytr_c, yte_c = train.VisitModeName.map(cmap), test.VisitModeName.map(cmap)
Xtr_c, Xte_c = train[cls_cat + cls_num], test[cls_cat + cls_num]
sw = compute_sample_weight("balanced", ytr_c)

def cls_pre(kind):
    if kind == "linear":
        return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cls_cat), ("num", StandardScaler(), cls_num)])
    return ColumnTransformer([ordinal(cls_cat), ("num", "passthrough", cls_num)])

cls_models = {
    # standard (trained on natural class distribution)
    "Logistic Regression":        (LogisticRegression(max_iter=500), "linear", False),
    "Random Forest":              (RandomForestClassifier(n_estimators=300, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=42), "tree", False),
    "XGBoost":                    (XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, eval_metric="mlogloss"), "tree", False),
    "LightGBM":                   (LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1), "tree", False),
    # class-weighted variants (help minority classes such as Business / Solo)
    "Random Forest (balanced)":   (RandomForestClassifier(n_estimators=300, max_depth=16, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=42), "tree", False),
    "XGBoost (balanced)":         (XGBClassifier(n_estimators=300, learning_rate=0.08, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, eval_metric="mlogloss"), "tree", True),
    "LightGBM (balanced)":        (LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, colsample_bytree=0.8, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1), "tree", False),
}
maj = np.full(len(yte_c), ytr_c.value_counts().idxmax())
def metrics(name, y, p):
    pr, rc, f, _ = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)
    return {"Model": name, "Accuracy": accuracy_score(y, p), "Precision (weighted)": pr, "Recall (weighted)": rc,
            "F1 (weighted)": f, "F1 (macro)": f1_score(y, p, average="macro")}
cls_rows = [metrics("Baseline (majority class)", yte_c, maj)]
fitted_cls = {}
for name, (m, kind, use_sw) in cls_models.items():
    pipe = Pipeline([("pre", cls_pre(kind)), ("m", m)])
    if use_sw: pipe.fit(Xtr_c, ytr_c, m__sample_weight=sw)
    else:      pipe.fit(Xtr_c, ytr_c)
    cls_rows.append(metrics(name, yte_c, pipe.predict(Xte_c)))
    fitted_cls[name] = pipe
cls_df = pd.DataFrame(cls_rows).round(4)
print("\nCLASSIFICATION\n", cls_df.to_string(index=False))
best_cls_name = cls_df[~cls_df.Model.str.startswith("Baseline")].sort_values("F1 (weighted)", ascending=False).iloc[0].Model
print("Best classifier:", best_cls_name)
res["classification"] = cls_df.to_dict("records"); res["best_classifier"] = best_cls_name

# per-class report + confusion matrix of the best classifier
best_cls = fitted_cls[best_cls_name]
pc = best_cls.predict(Xte_c)
rep = classification_report(yte_c, pc, target_names=classes, output_dict=True, zero_division=0)
res["classification_report_best"] = {k: v for k, v in rep.items() if k in classes}
print(classification_report(yte_c, pc, target_names=classes, zero_division=0))

# ---- charts ----
fig, ax = plt.subplots(figsize=(6.5, 5))
cm = confusion_matrix(yte_c, pc, normalize="true") * 100
sns.heatmap(cm, annot=True, fmt=".0f", cmap="viridis", xticklabels=classes, yticklabels=classes, ax=ax)
ax.set_title(f"Confusion Matrix (% of actual) - {best_cls_name}"); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); plt.savefig(f"{P}/charts/m1_confusion_matrix.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(10, 4.5))
c2 = cls_df.set_index("Model")[["Accuracy", "F1 (weighted)", "F1 (macro)"]]
c2.plot(kind="bar", ax=ax); ax.set_title("Classification Model Comparison"); ax.set_xlabel(""); plt.xticks(rotation=30, ha="right")
plt.tight_layout(); plt.savefig(f"{P}/charts/m2_classifier_comparison.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(8, 4))
r2 = reg_df.set_index("Model")[["R2"]]
r2.plot(kind="bar", ax=ax, legend=False); ax.set_title("Regression Model Comparison (R2 on test set)"); ax.set_xlabel(""); plt.xticks(rotation=20, ha="right")
plt.tight_layout(); plt.savefig(f"{P}/charts/m3_regressor_comparison.png", dpi=130); plt.close()

# feature importance (regressor + classifier, tree models)
def importances(pipe, cols):
    m = pipe.named_steps["m"]
    return pd.Series(m.feature_importances_, index=cols).sort_values()
for tag, pipe, cols, title in [("m4_reg_importance", fitted_reg[best_reg_name], reg_cat + reg_num, f"Feature Importance - Rating model ({best_reg_name})"),
                               ("m5_cls_importance", best_cls, cls_cat + cls_num, f"Feature Importance - Visit mode model ({best_cls_name})")]:
    try:
        s = importances(pipe, cols)
        fig, ax = plt.subplots(figsize=(7, 4.5)); s.plot(kind="barh", ax=ax); ax.set_title(title)
        plt.tight_layout(); plt.savefig(f"{P}/charts/{tag}.png", dpi=130); plt.close()
    except Exception as e:
        print("importance skipped", tag, e)

# ---- persist ----
joblib.dump({"pipeline": fitted_reg[best_reg_name], "cat": reg_cat, "num": reg_num, "att_mean": att_mean.to_dict(), "glob_mean": glob_mean},
            f"{P}/models/rating_model.pkl")
joblib.dump({"pipeline": best_cls, "cat": cls_cat, "num": cls_num, "classes": classes}, f"{P}/models/visit_mode_model.pkl")
json.dump(res, open(f"{P}/data/model_results.json", "w"), indent=2, default=float)
print("saved")

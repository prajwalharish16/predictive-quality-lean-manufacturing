"""Predictive quality on the SECOM semiconductor dataset (practice project).

Practice project on a public dataset. Not part of the university work.

Question: if a model ranks units by predicted failure risk, how many of the
failing units can a targeted inspection catch, compared with inspecting the
same number of units at random?

Data: SECOM, UCI Machine Learning Repository, CC BY 4.0,
https://doi.org/10.24432/C54305 (McCann & Johnston, 2008).
Put secom.data and secom_labels.data into data/raw/ before running.

Run:  python demo/predictive_quality_secom.py
Needs: Python 3.10+, numpy, pandas, scikit-learn, matplotlib.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "demo" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

FOREST, LIME, MOSS, LINE = "#2E7A3C", "#5A7A10", "#5E6A52", "#7B7F86"
plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
SEED = 42

# 1. Load ------------------------------------------------------------------
X = pd.read_csv(RAW / "secom.data", sep=r"\s+", header=None)
lab = pd.read_csv(RAW / "secom_labels.data", sep=r"\s+", header=None, names=["y", "ts"])
lab["ts"] = pd.to_datetime(lab["ts"].str.strip('"'), format="%d/%m/%Y %H:%M:%S")
y = (lab["y"] == 1).astype(int)          # 1 = fail, 0 = pass (dataset uses 1 / -1)

# 2. Time-ordered split: train on the first 70 % of production, test on the rest
order = lab["ts"].sort_values(kind="stable").index
cut = int(len(order) * 0.7)
tr, te = order[:cut], order[cut:]

# 3. Clean using the training part only (no peeking at the test period)
keep = X.loc[tr].columns[(X.loc[tr].isna().mean() <= 0.5) & (X.loc[tr].std() > 0)]
Xtr, Xte, ytr, yte = X.loc[tr, keep], X.loc[te, keep], y.loc[tr], y.loc[te]

models = {
    "Logistic regression (interpretable baseline)": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000)),
    "Random forest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                               class_weight="balanced_subsample",
                               random_state=SEED, n_jobs=-1)),
}

def capture_at(scores, y_true, share):
    """Share of all fails found when inspecting the top `share` of units by risk."""
    k = int(np.ceil(share * len(scores)))
    top = np.argsort(-scores, kind="stable")[:k]
    return y_true.iloc[top].sum() / y_true.sum()

results, curves = {}, {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    s = m.predict_proba(Xte)[:, 1]
    shares = np.linspace(0, 1, 101)
    curves[name] = [capture_at(s, yte, q) for q in shares]
    results[name] = {
        "roc_auc": round(roc_auc_score(yte, s), 3),
        "average_precision": round(average_precision_score(yte, s), 3),
        "fails_caught_inspecting_top_20pct": round(capture_at(s, yte, 0.20), 3),
        "fails_caught_inspecting_top_30pct": round(capture_at(s, yte, 0.30), 3),
    }

summary = {
    "data": {
        "units_total": int(len(y)), "fails_total": int(y.sum()),
        "features_raw": int(X.shape[1]), "features_after_cleaning": int(len(keep)),
        "train_units": int(len(tr)), "train_fails": int(ytr.sum()),
        "test_units": int(len(te)), "test_fails": int(yte.sum()),
        "train_period": [str(lab.loc[tr, "ts"].min()), str(lab.loc[tr, "ts"].max())],
        "test_period": [str(lab.loc[te, "ts"].min()), str(lab.loc[te, "ts"].max())],
        "test_fail_rate": round(float(yte.mean()), 3),
    },
    "random_inspection_baseline": "inspecting x % of units at random finds about x % of fails",
    "models": results,
}
(OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

# 4. Figure: targeted vs random inspection -----------------------------------
best = max(results, key=lambda k: results[k]["average_precision"])
x = np.linspace(0, 100, 101)
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
ax.plot(x, x, color=LINE, lw=2, ls="--", label="Random inspection")
ax.plot(x, np.array(curves[best]) * 100, color=FOREST, lw=2.8, label=f"Ranked by model ({best.split(' (')[0].lower()})")
other = [k for k in curves if k != best][0]
ax.plot(x, np.array(curves[other]) * 100, color=LIME, lw=1.8, label=f"Ranked by model ({other.split(' (')[0].lower()})")
q = results[best]["fails_caught_inspecting_top_20pct"] * 100
ax.scatter([20], [q], color=FOREST, zorder=5, s=40)
ax.annotate(f"Inspect 20 % of units:\n{q:.0f} % of fails found", (20, q), (30, 6),
            fontsize=9, color="#1F2A1F", arrowprops=dict(arrowstyle="-", color=MOSS))
ax.set_xlabel("Units inspected (% of test period, highest risk first)")
ax.set_ylabel("Fails found (% of all fails)")
ax.set_xlim(0, 100); ax.set_ylim(0, 100)
ax.grid(alpha=0.25)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("SECOM test period: targeted vs random inspection", fontsize=11, loc="left")
fig.tight_layout()
fig.savefig(OUT / "targeted-vs-random-inspection.png", facecolor="white")
print("saved", OUT / "targeted-vs-random-inspection.png")

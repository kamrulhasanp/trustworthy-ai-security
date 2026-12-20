"""Baseline comparison for Tool 1 on CSE-CIC-IDS2018 (second dataset).

Same four options as baseline_compare.py, same frozen settings as pipeline_2018.py:
  1. Never update
  2. Retrain every day on the labeled slice, no alarms
  3. Drift alarm only (label-free check, switch right away)
  4. Two-alarm pipeline (drift check OR health check, shadow test before switching)

Run from the project folder:
    python tool1_drift/baseline_compare_2018.py          (20% labeled)
    python tool1_drift/baseline_compare_2018.py 0.2 0.02 (more than one slice)

Needs models/model2018_v1.joblib (made by pipeline_2018.py). Prints counts and scores only.
"""
import glob
import os
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

SLICES = [float(a) for a in sys.argv[1:]] or [0.2]

DATA = "data2018"
INIT_SAMPLE = 100000
SAMPLE = 300000
DRIFT_SAMPLE = 20000
SHIFT = 0.1
ALERT = 0.20
MIN_GAIN = 0.02
MIN_RECALL = 0.8
DAYS = [
    ("Thursday-15-02", "Thu 15-02"),
    ("Friday-16-02", "Fri 16-02"),
    ("Wednesday-21-02", "Wed 21-02"),
    ("Thursday-22-02", "Thu 22-02"),
    ("Friday-02-03", "Fri 02-03"),
]
DROP = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Timestamp"]
STRATEGIES = ["Never update", "Retrain daily", "Drift alarm only", "Two-alarm pipeline"]
REF_COLS = None


def load(prefix, sample):
    global REF_COLS
    files = sorted(glob.glob(f"{DATA}/{prefix}*.csv"))
    if not files:
        sys.exit(f"No file starting with '{prefix}' found in {DATA}/")
    df = pd.read_csv(files[0], low_memory=False)
    df.columns = df.columns.str.strip()
    df = df[df["Label"] != "Label"]
    labels = df["Label"]
    X = df.drop(columns=[c for c in DROP + ["Label"] if c in df.columns])
    del df
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    ok = X.notna().all(axis=1)
    X, labels = X[ok], labels[ok]
    if REF_COLS is None:
        REF_COLS = list(X.columns)
    else:
        X = X.reindex(columns=REF_COLS, fill_value=0)
    if len(X) > sample:
        X = X.sample(sample, random_state=42)
        labels = labels.loc[X.index]
    y = (labels != "Benign").astype(int)
    return X, y


def drift_score(ref, new):
    changed = 0
    for col in ref.columns:
        stat, _ = ks_2samp(ref[col], new[col])
        if stat > SHIFT:
            changed += 1
    return changed / len(ref.columns)


def fit(X, y):
    m = XGBClassifier(n_estimators=200, max_depth=6, n_jobs=-1)
    m.fit(X, y)
    return m


def score(model, X, y):
    pred = model.predict(X)
    return {
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "false_alarms": int(((pred == 1) & (y == 0)).sum()),
    }


# First day and first model (the same one pipeline_2018.py saved)
X0, y0 = load("Wednesday-14-02", INIT_SAMPLE)
static_model = joblib.load("models/model2018_v1.joblib")
ref0 = X0.sample(DRIFT_SAMPLE, random_state=1)

# One state per (slice, strategy); each day is loaded once and used by all of them
state = {}
for sl in SLICES:
    for st in STRATEGIES:
        state[(sl, st)] = {"active": static_model, "X": X0, "y": y0, "ref": ref0, "rows": []}

for prefix, label in DAYS:
    print(f"day: {label}", flush=True)
    X, y = load(prefix, SAMPLE)
    for sl in SLICES:
        X_rest, X_new, y_rest, y_new = train_test_split(
            X, y, test_size=sl, random_state=42, stratify=y)
        X_val, X_test, y_val, y_test = train_test_split(
            X_rest, y_rest, test_size=0.75, random_state=42, stratify=y_rest)
        for st in STRATEGIES:
            s = state[(sl, st)]
            drift_alert = False
            perf_alert = False
            if st in ("Drift alarm only", "Two-alarm pipeline"):
                d = drift_score(s["ref"], X.sample(min(len(X), DRIFT_SAMPLE), random_state=1))
                drift_alert = d > ALERT
            if st == "Two-alarm pipeline":
                health = score(s["active"], X_new, y_new)["recall"] if y_new.sum() > 0 else 1.0
                perf_alert = health < MIN_RECALL

            if st == "Never update":
                train = False
            elif st == "Retrain daily":
                train = True
            elif st == "Drift alarm only":
                train = drift_alert
            else:
                train = drift_alert or perf_alert

            switched = False
            if train:
                s["X"] = pd.concat([s["X"], X_new])
                s["y"] = pd.concat([s["y"], y_new])
                challenger = fit(s["X"], s["y"])
                if st == "Two-alarm pipeline":
                    champ = score(s["active"], X_val, y_val)["f1"]
                    chall = score(challenger, X_val, y_val)["f1"]
                    switched = chall > champ + MIN_GAIN
                else:
                    switched = True
                if switched:
                    s["active"] = challenger
                    s["ref"] = s["X"].sample(DRIFT_SAMPLE, random_state=1)

            r = score(s["active"], X_test, y_test)
            s["rows"].append({
                "slice": sl, "strategy": st, "day": label,
                "recall": round(r["recall"], 3),
                "false_alarms": r["false_alarms"],
                "retrained": int(train), "switched": int(switched),
                "labeled_rows_used": len(X_new) if train else 0,
                "attacks_in_test": int(y_test.sum()),
                "attacks_in_labeled_slice": int(y_new.sum()),
            })
    del X, y

days = [lab for _, lab in DAYS]
all_rows = []
for sl in SLICES:
    res = pd.DataFrame([r for st in STRATEGIES for r in state[(sl, st)]["rows"]])
    all_rows.append(res)
    wide = res.pivot(index="strategy", columns="day", values="recall")[days].loc[STRATEGIES]
    cost = res.groupby("strategy").agg(
        retrains=("retrained", "sum"), switches=("switched", "sum"),
        labeled_rows=("labeled_rows_used", "sum"), false_alarms=("false_alarms", "sum"),
    ).loc[STRATEGIES]
    sw = res[res.strategy == "Two-alarm pipeline"].set_index("day")["switched"].loc[days]
    print(f"\n===== Labeled slice per day: {sl:.0%} =====")
    print("Share of attacks caught (recall):")
    print(wide.to_string())
    print("\nCost and false alarms (summed over the 5 days):")
    print(cost.to_string())
    print("\nDays where the pipeline switched models:",
          ", ".join(d for d in days if sw[d]) or "none")

    tag = "" if sl == 0.2 else f"_slice{int(round(sl * 100))}"
    old = f"docs/pipeline2018_results{tag}.csv"
    if os.path.exists(old):
        o = pd.read_csv(old).set_index("day")["recall_pipeline"].round(3)
        n = wide.loc["Two-alarm pipeline"]
        diff = max(abs(o[dd] - n[dd]) for dd in days)
        print(f"Check vs earlier pipeline_2018.py results: biggest difference {diff:.3f}",
              "(OK)" if diff <= 0.005 else "(DIFFERENT - tell Claude)")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    w = 0.2
    colors = ["#e63946", "#f4a261", "#8d99ae", "#2a9d8f"]
    for k, st in enumerate(STRATEGIES):
        vals = [wide.loc[st, dd] for dd in days]
        xs = [i + (k - 1.5) * w for i in range(len(days))]
        bars = ax.bar(xs, vals, w, label=st, color=colors[k])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=6)
    ax.set_xticks(range(len(days)))
    ax.set_xticklabels(days)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Recall (share of attacks caught)")
    ax.set_title(f"CSE-CIC-IDS2018: four options compared ({sl:.0%} labeled per day)")
    ax.legend(loc="upper center", ncol=4, fontsize=7)
    plt.tight_layout()
    plt.savefig(f"docs/baseline2018_chart{tag}.png", dpi=150)
    plt.close()

pd.concat(all_rows).to_csv("docs/baseline2018_results.csv", index=False)
print("\nSaved docs/baseline2018_results.csv and docs/baseline2018_chart*.png")

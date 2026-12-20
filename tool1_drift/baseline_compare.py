"""Baseline comparison for Tool 1 (CIC-IDS2017).

Four ways to handle new attack types, on exactly the same data and splits:
  1. Never update
  2. Retrain every day on the labeled slice, no alarms
  3. Drift-only: retrain when the label-free drift check fires, switch right away
  4. Two-alarm pipeline: drift check OR health check, shadow test before switching

Run from the project folder:
    python tool1_drift/baseline_compare.py            (20%, 5% and 2% labeled)
    python tool1_drift/baseline_compare.py 0.2        (one slice only)

Prints counts and scores only.
"""
import os
import sys

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, recall_score
from train import load

# Same settings as pipeline.py (frozen, nothing tuned for this test)
SAMPLE = 50000
DRIFT_SAMPLE = 20000
SHIFT = 0.1
ALERT = 0.20
MIN_GAIN = 0.02
MIN_RECALL = 0.8
DAYS = ["Wednesday", "Thursday", "Friday"]
STRATEGIES = ["Never update", "Retrain daily", "Drift alarm only", "Two-alarm pipeline"]

SLICES = [float(a) for a in sys.argv[1:]] or [0.2, 0.05, 0.02]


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


# ---- load everything once ----
X1, y1 = load("data/*Monday*.csv", sample=SAMPLE)
X2, y2 = load("data/*Tuesday*.csv", sample=SAMPLE)
X_start = pd.concat([X1, X2])
y_start = pd.concat([y1, y2])
ref_start = X_start.sample(DRIFT_SAMPLE, random_state=1)
static_model = joblib.load("models/model_v1.joblib")
day_data = {d: load(f"data/*{d}*.csv", sample=SAMPLE) for d in DAYS}


def split_day(X, y, slice_):
    # identical to pipeline.py
    X_rest, X_new, y_rest, y_new = train_test_split(
        X, y, test_size=slice_, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.75, random_state=42, stratify=y_rest)
    return X_new, y_new, X_val, y_val, X_test, y_test


def run(strategy, splits):
    active = static_model
    X_hist, y_hist = X_start, y_start
    ref = ref_start
    rows = []
    for day in DAYS:
        X, _ = day_data[day]
        X_new, y_new, X_val, y_val, X_test, y_test = splits[day]

        drift_alert = False
        perf_alert = False
        if strategy in ("Drift alarm only", "Two-alarm pipeline"):
            d = drift_score(ref, X.sample(min(len(X), DRIFT_SAMPLE), random_state=1))
            drift_alert = d > ALERT
        if strategy == "Two-alarm pipeline":
            health = score(active, X_new, y_new)["recall"] if y_new.sum() > 0 else 1.0
            perf_alert = health < MIN_RECALL

        if strategy == "Never update":
            train = False
        elif strategy == "Retrain daily":
            train = True
        elif strategy == "Drift alarm only":
            train = drift_alert
        else:
            train = drift_alert or perf_alert

        switched = False
        if train:
            X_hist = pd.concat([X_hist, X_new])
            y_hist = pd.concat([y_hist, y_new])
            challenger = fit(X_hist, y_hist)
            if strategy == "Two-alarm pipeline":
                champ = score(active, X_val, y_val)["f1"]
                chall = score(challenger, X_val, y_val)["f1"]
                switched = chall > champ + MIN_GAIN
            else:
                switched = True          # no shadow test: always switch
            if switched:
                active = challenger
                ref = X_hist.sample(DRIFT_SAMPLE, random_state=1)

        s = score(active, X_test, y_test)
        rows.append({
            "strategy": strategy, "day": day,
            "recall": round(s["recall"], 3),
            "false_alarms": s["false_alarms"],
            "retrained": int(train), "switched": int(switched),
            "labeled_rows_used": len(X_new) if train else 0,
            "attacks_in_test": int(y_test.sum()),
        })
    return rows


all_rows = []
for sl in SLICES:
    print(f"\n===== Labeled slice per day: {sl:.0%} =====")
    splits = {d: split_day(*day_data[d], sl) for d in DAYS}
    rows = []
    for st in STRATEGIES:
        print(f"running: {st} ...", flush=True)
        rows += run(st, splits)
    res = pd.DataFrame(rows)
    res.insert(0, "slice", sl)
    all_rows.append(res)

    wide = res.pivot(index="strategy", columns="day", values="recall")[DAYS].loc[STRATEGIES]
    cost = res.groupby("strategy").agg(
        retrains=("retrained", "sum"),
        switches=("switched", "sum"),
        labeled_rows=("labeled_rows_used", "sum"),
        false_alarms=("false_alarms", "sum"),
    ).loc[STRATEGIES]
    print("\nShare of attacks caught (recall):")
    print(wide.to_string())
    print("\nCost and false alarms (summed over the 3 days):")
    print(cost.to_string())

    # sanity check: does our pipeline copy match the earlier pipeline.py run?
    tag = "" if sl == 0.2 else f"_slice{int(round(sl * 100))}"
    old = f"docs/pipeline_results{tag}.csv"
    if os.path.exists(old):
        o = pd.read_csv(old).set_index("day")["recall_pipeline"].round(3)
        n = wide.loc["Two-alarm pipeline"]
        diff = max(abs(o[d] - n[d]) for d in DAYS)
        print(f"\nCheck vs earlier pipeline.py results: biggest difference {diff:.3f}",
              "(OK)" if diff <= 0.005 else "(DIFFERENT - tell Claude)")

    # chart
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.2
    colors = ["#e63946", "#f4a261", "#8d99ae", "#2a9d8f"]
    for k, st in enumerate(STRATEGIES):
        vals = [wide.loc[st, d] for d in DAYS]
        xs = [i + (k - 1.5) * w for i in range(len(DAYS))]
        bars = ax.bar(xs, vals, w, label=st, color=colors[k])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", fontsize=7)
    ax.set_xticks(range(len(DAYS)))
    ax.set_xticklabels(DAYS)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Recall (share of attacks caught)")
    ax.set_title(f"Four options compared ({sl:.0%} labeled per day)")
    ax.legend(loc="upper center", ncol=4, fontsize=7)
    plt.tight_layout()
    plt.savefig(f"docs/baseline_chart{tag}.png", dpi=150)
    plt.close()

out = pd.concat(all_rows)
out.to_csv("docs/baseline_results.csv", index=False)
print("\nSaved docs/baseline_results.csv and docs/baseline_chart*.png")

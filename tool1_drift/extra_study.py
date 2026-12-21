"""Extra study for Tool 1 (CIC-IDS2017), for the journal paper.

Three questions a reviewer will ask:
  A. Are the results stable? Repeat everything with different random seeds.
  B. What happens on calm days (no new attack types)? Do the alarms save retraining?
  C. Do two published-style drift checks do better than my own drift check?

Six update options, all on the same data and splits for each seed:
  Never update        keep the first model
  Retrain daily       always retrain on old + labeled slice and switch (no alarms)
  Drift alarm (KS)    my own label-free check (share of features that shifted), then retrain and switch
  Drift alarm (BBSD)  KS test on the model's own attack scores (black box shift detection,
                      Rabanser et al. 2019), alarm if p < 0.001, then retrain and switch
  Drift alarm (domain) a classifier tries to tell old from new traffic; alarm if its AUC > 0.60,
                      then retrain and switch
  Two-alarm pipeline  KS drift alarm OR health alarm (recall < 0.8 on labeled slice),
                      then shadow test (validation F1 gain >= 0.02) before switching

Reference traffic for the three drift checks (KS, BBSD, domain) and the pipeline's drift alarm:
  REF_MODE=history     (default) compare today with all data the model was trained on
  REF_MODE=yesterday   compare today with the previous day's traffic (no labels needed)
Run the study once with each, because the calm-day test depends on this choice.

Experiment 1 (new attacks): Wednesday, Thursday, Friday, one seed after another.
Experiment 2 (calm days):  Wednesday (new attacks), then two more days of Wednesday traffic
                           (fresh rows from the same day: nothing new in them).

All settings are fixed before you run it. Nothing is tuned afterwards.

Run from the project folder (same place you run the other tool1 scripts):
    python tool1_drift/extra_study.py            (3 seeds, slices 0.2 and 0.02)
    python tool1_drift/extra_study.py 5          (5 seeds)
    python tool1_drift/extra_study.py 5 0.2 0.05 0.02
    REF_MODE=yesterday python tool1_drift/extra_study.py 5

Optional: set DATA_DIR=somewhere to read the CSV files from another folder.
Prints counts and scores only. Saves docs/extra_study_results_<mode>.csv and docs/extra_study_summary_<mode>.txt.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split
from xgboost import XGBClassifier

# ---- frozen settings (same as pipeline.py, plus the two new detectors) ----
SAMPLE = int(os.environ.get("SAMPLE", 50000))
DRIFT_SAMPLE = min(20000, SAMPLE)
SHIFT = 0.1
ALERT = 0.20
MIN_GAIN = 0.02
MIN_RECALL = 0.8
BBSD_P = 0.001       # fixed before running
DOMAIN_AUC = 0.60    # fixed before running
STRATEGIES = ["Never update", "Retrain daily", "Drift alarm (KS)", "Drift alarm (BBSD)",
              "Drift alarm (domain)", "Two-alarm pipeline"]

REF_MODE = os.environ.get("REF_MODE", "history")
assert REF_MODE in ("history", "yesterday")
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
SLICES = [float(a) for a in sys.argv[2:]] or [0.2, 0.02]
DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT_DIR = os.environ.get("OUT_DIR", "docs")


def read_clean(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df


def draws(day, seeds, n_calm):
    """For one day: for each seed, a main sample and n_calm further samples that do not overlap it."""
    files = glob.glob(f"{DATA_DIR}/*{day}*.csv")
    if not files:
        sys.exit(f"No CSV file for {day} in {DATA_DIR}/")
    df = pd.concat([read_clean(f) for f in files], ignore_index=True)
    y_all = (df["Label"] != "BENIGN").astype(int).values
    X_all = df.drop(columns=["Label"]).astype("float32")
    del df
    out = {}
    for s in seeds:
        perm = np.random.RandomState(1000 + s).permutation(len(X_all))
        for k in range(1 + n_calm):
            idx = perm[k * SAMPLE:(k + 1) * SAMPLE]
            if len(idx) < SAMPLE // 2:
                sys.exit(f"{day}: not enough rows for {n_calm} calm samples")
            out[(s, k)] = (X_all.iloc[idx].reset_index(drop=True), pd.Series(y_all[idx]))
    del X_all
    return out


def fit(X, y, seed):
    m = XGBClassifier(n_estimators=200, max_depth=6, n_jobs=-1, random_state=seed)
    m.fit(X, y)
    return m


def score(model, X, y):
    pred = model.predict(X)
    return {"recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "false_alarms": int(((pred == 1) & (y == 0)).sum())}


def ks_shift(ref, new):
    changed = sum(ks_2samp(ref[c], new[c])[0] > SHIFT for c in ref.columns)
    return changed / len(ref.columns)


def bbsd_p(model, ref, new):
    return ks_2samp(model.predict_proba(ref)[:, 1], model.predict_proba(new)[:, 1])[1]


def domain_auc(ref, new, seed):
    n = min(len(ref), len(new), 10000)
    A = pd.concat([ref.sample(n, random_state=1), new.sample(n, random_state=1)])
    z = np.r_[np.zeros(n), np.ones(n)]
    clf = XGBClassifier(n_estimators=50, max_depth=4, n_jobs=-1, random_state=seed)
    p = cross_val_predict(clf, A, z, cv=3, method="predict_proba")[:, 1]
    return roc_auc_score(z, p)


def split_day(X, y, slice_, seed):
    X_rest, X_new, y_rest, y_new = train_test_split(X, y, test_size=slice_, random_state=seed, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.75, random_state=seed, stratify=y_rest)
    return X_new, y_new, X_val, y_val, X_test, y_test


def run(strategy, steps, first, seed, slice_):
    """steps: list of (name, X, y). first: (X_start, y_start)."""
    X_start, y_start = first
    X_hist, y_hist = X_start, y_start
    active = fit(X_hist, y_hist, seed)
    ref = X_hist.sample(DRIFT_SAMPLE, random_state=1)
    prev = ref
    rows = []
    for name, X, y in steps:
        X_new, y_new, X_val, y_val, X_test, y_test = split_day(X, y, slice_, seed)
        newsample = X.sample(min(len(X), DRIFT_SAMPLE), random_state=1)
        drift = bbsd = dom = health = False
        det_ref = prev if REF_MODE == "yesterday" else ref
        if strategy in ("Drift alarm (KS)", "Two-alarm pipeline"):
            drift = ks_shift(det_ref, newsample) > ALERT
        if strategy == "Drift alarm (BBSD)":
            bbsd = bbsd_p(active, det_ref, newsample) < BBSD_P
        if strategy == "Drift alarm (domain)":
            dom = domain_auc(det_ref, newsample, seed) > DOMAIN_AUC
        if strategy == "Two-alarm pipeline":
            health = (score(active, X_new, y_new)["recall"] if y_new.sum() > 0 else 1.0) < MIN_RECALL
        train = {"Never update": False, "Retrain daily": True, "Drift alarm (KS)": drift,
                 "Drift alarm (BBSD)": bbsd, "Drift alarm (domain)": dom,
                 "Two-alarm pipeline": drift or health}[strategy]
        switched = False
        if train:
            X_hist = pd.concat([X_hist, X_new]); y_hist = pd.concat([y_hist, y_new])
            challenger = fit(X_hist, y_hist, seed)
            if strategy == "Two-alarm pipeline":
                switched = score(challenger, X_val, y_val)["f1"] > score(active, X_val, y_val)["f1"] + MIN_GAIN
            else:
                switched = True
            if switched:
                active = challenger
                ref = X_hist.sample(DRIFT_SAMPLE, random_state=1)
        prev = newsample
        s = score(active, X_test, y_test)
        rows.append(dict(strategy=strategy, step=name, recall=round(s["recall"], 4),
                         false_alarms=s["false_alarms"], retrained=int(train), switched=int(switched),
                         labeled_rows_used=len(X_new) if train else 0, attacks_in_test=int(y_test.sum())))
    return rows


def main():
    seeds = list(range(1, N_SEEDS + 1))
    print(f"Loading data (seeds {seeds}) ...", flush=True)
    mon = draws("Monday", seeds, 0); tue = draws("Tuesday", seeds, 0)
    wed = draws("Wednesday", seeds, 2); thu = draws("Thursday", seeds, 0); fri = draws("Friday", seeds, 0)
    all_rows = []
    for s in seeds:
        first = (pd.concat([mon[(s, 0)][0], tue[(s, 0)][0]], ignore_index=True),
                 pd.concat([mon[(s, 0)][1], tue[(s, 0)][1]], ignore_index=True))
        new_days = [("Wed", *wed[(s, 0)]), ("Thu", *thu[(s, 0)]), ("Fri", *fri[(s, 0)])]
        calm_days = [("Wed (new attacks)", *wed[(s, 0)]), ("Wed calm 1", *wed[(s, 1)]), ("Wed calm 2", *wed[(s, 2)])]
        for sl in SLICES:
            for exp, steps in (("new_attacks", new_days), ("calm_days", calm_days)):
                for st in STRATEGIES:
                    print(f"seed {s}  slice {sl:.0%}  {exp}  {st}", flush=True)
                    for r in run(st, steps, first, s, sl):
                        r.update(experiment=exp, seed=s, slice=sl); all_rows.append(r)
        pd.DataFrame(all_rows).to_csv(f"{OUT_DIR}/extra_study_results_{REF_MODE}.csv", index=False)  # save as we go
    res = pd.DataFrame(all_rows)
    res.to_csv(f"{OUT_DIR}/extra_study_results_{REF_MODE}.csv", index=False)

    lines = []
    def out(t=""):
        print(t); lines.append(t)
    for exp, title in (("new_attacks", "EXPERIMENT 1: new attack types (Wed, Thu, Fri)"),
                       ("calm_days", "EXPERIMENT 2: calm days (Wednesday traffic again)")):
        for sl in SLICES:
            d = res[(res.experiment == exp) & (res.slice == sl)]
            out(f"\n===== {title}; labeled slice {sl:.0%}; {N_SEEDS} seeds =====")
            g = d.groupby(["strategy", "step"]).recall.agg(["mean", "std", "min"]).round(3)
            out("Recall (mean, std, worst seed):")
            out(g.reindex(STRATEGIES, level=0).to_string())
            c = d.groupby(["strategy", "seed"]).agg(retrains=("retrained", "sum"), switches=("switched", "sum"),
                                                    labeled=("labeled_rows_used", "sum"),
                                                    fa=("false_alarms", "sum")).groupby("strategy").mean().round(2)
            out("\nPer run (mean over seeds): retrains, switches, labeled rows used, false alarms:")
            out(c.reindex(STRATEGIES).to_string())
            ref = d[d.strategy == "Retrain daily"].set_index(["seed", "step"]).recall
            out("\nRecall difference to 'Retrain daily' (mean over seeds and steps; worst single case):")
            for st in STRATEGIES:
                if st == "Retrain daily": continue
                x = d[d.strategy == st].set_index(["seed", "step"]).recall - ref
                out(f"  {st:22s} mean {x.mean():+.4f}   worst {x.min():+.4f}")
    with open(f"{OUT_DIR}/extra_study_summary_{REF_MODE}.txt", "w") as f:
        f.write("\n".join(lines))
    print(f"\nSaved {OUT_DIR}/extra_study_results_{REF_MODE}.csv and extra_study_summary_{REF_MODE}.txt")


if __name__ == "__main__":
    main()

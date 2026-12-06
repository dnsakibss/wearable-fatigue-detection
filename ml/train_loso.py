#!/usr/bin/env python3
"""
Multi-subject training and evaluation for the v2 firmware data.

What it does (each step answers a reviewer point):
  1. Loads every session in data/<subject>/<session>/ written by logger.py and
     reports ECG sampling QC per session (effective Hz, missing samples).  (e)
  2. Labels each second of the TASK phase from the subject's Borg CR10
     ratings (default: fatigued = CR10 >= 5). Baseline/recovery rows are
     NOT used as "not fatigued", so the model cannot win by telling rest
     from activity.                                                        (d)
     --label late uses an alternative label: first third of the task = 0,
     last third = 1 (sensitivity analysis).
  3. Leave-one-subject-out (LOSO) evaluation with nested, subject-grouped
     hyper-parameter tuning. The model is never chosen on test data.      (c)
  4. Baselines: majority class and a heart-rate-only threshold.           (d)
  5. Ablation: HR only / HRV only / motion only / HR+HRV / all.            (d)
  6. Per-subject metrics with mean and 95 % bootstrap CI across subjects,
     plus Spearman correlation between predicted probability and CR10.
  7. Fits the final logistic regression on all subjects and writes
     firmware/wearable_fatigue_detection_v2/model_params.h so the ESP32
     runs exactly this model on-device.                                    (b)

Usage:
    python train_loso.py --data data
    python train_loso.py --data data --rpe-cut 4          # sensitivity
    python train_loso.py --data data --label late
"""

import argparse
import glob
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# Order MUST match the f[] array in the firmware
FEATURES = ["f_hr_rel", "f_ln_rmssd", "f_ln_sdnn", "f_act", "f_act_std", "f_gyro", "f_temp_d"]
ABLATIONS = {
    "HR only": ["f_hr_rel"],
    "HRV only": ["f_ln_rmssd", "f_ln_sdnn"],
    "Motion only": ["f_act", "f_act_std", "f_gyro"],
    "HR + HRV": ["f_hr_rel", "f_ln_rmssd", "f_ln_sdnn"],
    "All": FEATURES,
}
PHASE_TASK = 2
RNG = np.random.default_rng(42)


# ============================================================
# LOADING + LABELS
# ============================================================

def ecg_qc(folder):
    path = os.path.join(folder, "ecg.csv")
    if not os.path.exists(path):
        return {}
    e = pd.read_csv(path, usecols=["seq", "t_ms"])
    if len(e) < 2:
        return {}
    expected = e["seq"].iloc[-1] - e["seq"].iloc[0] + 1
    dur = (e["t_ms"].iloc[-1] - e["t_ms"].iloc[0]) / 1000
    return {"ecg_effective_hz": len(e) / dur if dur > 0 else np.nan,
            "ecg_missing_pct": 100 * (expected - len(e)) / expected}


def load_sessions(root, label_mode, rpe_cut, rpe_max_age_s):
    rows, qc = [], []
    for summ_path in sorted(glob.glob(os.path.join(root, "*", "*", "summary.csv"))):
        folder = os.path.dirname(summ_path)
        subject = os.path.basename(os.path.dirname(folder))
        session = os.path.basename(folder)
        s = pd.read_csv(summ_path).sort_values("t_ms")
        ev = pd.read_csv(os.path.join(folder, "events.csv"))

        q = {"subject": subject, "session": session, **ecg_qc(folder)}
        task = s[s["phase"] == PHASE_TASK].copy()
        q["task_minutes"] = len(task) / 60
        q["baseline_ok"] = bool(s["base_ok"].max() == 1) if len(s) else False

        if task.empty:
            qc.append(q)
            continue

        task["task_s"] = np.arange(len(task))
        rpe = ev[ev["type"] == "rpe"][["device_t_ms", "value"]].dropna()
        rpe = rpe.rename(columns={"device_t_ms": "t_ms", "value": "rpe"})
        rpe["t_ms"] = rpe["t_ms"].astype("int64")
        rpe["rpe"] = rpe["rpe"].astype(float)
        task["t_ms"] = task["t_ms"].astype("int64")
        task = pd.merge_asof(task, rpe.sort_values("t_ms"), on="t_ms",
                             direction="backward", tolerance=int(rpe_max_age_s * 1000))

        if label_mode == "rpe":
            task["y"] = np.where(task["rpe"].isna(), np.nan, (task["rpe"] >= rpe_cut).astype(float))
        else:  # early vs late thirds of the task
            third = len(task) / 3
            task["y"] = np.where(task["task_s"] < third, 0.0,
                                 np.where(task["task_s"] >= 2 * third, 1.0, np.nan))

        task["subject"], task["session"] = subject, session
        q["n_rpe"] = len(rpe)
        q["max_rpe"] = rpe["rpe"].max() if len(rpe) else np.nan
        qc.append(q)
        rows.append(task)

    if not rows:
        raise SystemExit(f"No task-phase data found under {root}/<subject>/<session>/")
    return pd.concat(rows, ignore_index=True), pd.DataFrame(qc)


# ============================================================
# MODELS
# ============================================================

class HrThreshold(BaseEstimator, ClassifierMixin):
    """Baseline: 'fatigued' if relative heart rate exceeds a threshold tuned on training data."""

    def fit(self, X, y):
        hr = np.asarray(X)[:, 0]
        best_f1, best_t = -1, np.median(hr)
        for t in np.quantile(hr, np.linspace(0.05, 0.95, 37)):
            f = f1_score(y, hr >= t, zero_division=0)
            if f > best_f1:
                best_f1, best_t = f, t
        self.threshold_ = best_t
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return (np.asarray(X)[:, 0] >= self.threshold_).astype(int)

    def predict_proba(self, X):
        z = np.asarray(X)[:, 0] - self.threshold_
        p = 1 / (1 + np.exp(-20 * z))      # monotone score, for AUROC only
        return np.column_stack([1 - p, p])


def make_model(name, n_train_subjects):
    inner = GroupKFold(n_splits=min(5, n_train_subjects))
    if name == "Majority":
        return DummyClassifier(strategy="prior"), None
    if name == "HR threshold":
        return HrThreshold(), None
    if name == "LogReg":
        pipe = Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(class_weight="balanced", max_iter=2000))])
        return GridSearchCV(pipe, {"clf__C": [0.01, 0.1, 1, 10]}, cv=inner, scoring="f1"), "grouped"
    if name == "RandomForest":
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                    min_samples_leaf=5, random_state=42, n_jobs=-1)
        return GridSearchCV(rf, {"max_depth": [3, 5, 8]}, cv=inner, scoring="f1"), "grouped"
    raise ValueError(name)


def loso(df, features, model_names):
    X = df[features].to_numpy(float)
    y = df["y"].to_numpy(int)
    g = df["subject"].to_numpy()
    preds = []
    per_subject = []
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        subj = g[te][0]
        n_tr_subj = len(np.unique(g[tr]))
        for name in model_names:
            feats_idx = [features.index("f_hr_rel")] if name == "HR threshold" else slice(None)
            model, kind = make_model(name, n_tr_subj)
            Xtr, Xte = X[tr][:, feats_idx], X[te][:, feats_idx]
            if kind == "grouped":
                model.fit(Xtr, y[tr], groups=g[tr])
            else:
                model.fit(Xtr, y[tr])
            p = model.predict_proba(Xte)[:, 1]
            yhat = model.predict(Xte)
            both = len(np.unique(y[te])) == 2
            per_subject.append({
                "model": name, "subject": subj, "n": len(te), "pos_rate": y[te].mean(),
                "f1": f1_score(y[te], yhat, zero_division=0),
                "balanced_acc": balanced_accuracy_score(y[te], yhat) if both else np.nan,
                "auroc": roc_auc_score(y[te], p) if both else np.nan,
            })
            preds.append(pd.DataFrame({"model": name, "subject": subj, "y": y[te], "p": p,
                                       "rpe": df["rpe"].to_numpy()[te] if "rpe" in df else np.nan}))
    return pd.DataFrame(per_subject), pd.concat(preds, ignore_index=True)


def bootstrap_ci(values, n_boot=2000):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    boots = RNG.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return v.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def summarise(per_subject):
    out = []
    for model, d in per_subject.groupby("model", sort=False):
        row = {"model": model, "subjects": d["subject"].nunique()}
        for m in ["f1", "balanced_acc", "auroc"]:
            mean, lo, hi = bootstrap_ci(d[m])
            row[m] = f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"
        out.append(row)
    return pd.DataFrame(out)


# ============================================================
# EXPORT TO FIRMWARE
# ============================================================

def export_header(df, pooled_logreg_preds, path):
    X = df[FEATURES].to_numpy(float)
    y = df["y"].to_numpy(int)
    g = df["subject"].to_numpy()
    gs, _ = make_model("LogReg", len(np.unique(g)))
    gs.fit(X, y, groups=g)
    pipe = gs.best_estimator_
    sc, clf = pipe.named_steps["sc"], pipe.named_steps["clf"]

    # Deployment threshold: best F1 on the pooled LOSO (out-of-subject) probabilities
    best_t, best_f = 0.5, -1
    for t in np.linspace(0.2, 0.9, 71):
        f = f1_score(pooled_logreg_preds["y"], pooled_logreg_preds["p"] >= t, zero_division=0)
        if f > best_f:
            best_t, best_f = t, f

    fmt = lambda a: ", ".join(f"{v:.6f}f" for v in a)
    text = f"""// Generated by ml/train_loso.py - do not edit by hand.
// Trained on {len(np.unique(g))} subjects, {len(df)} labelled task seconds. C = {clf.C}.
// Feature order: {", ".join(FEATURES)}
#pragma once

#define MODEL_READY 1
#define N_FEATURES {len(FEATURES)}

static const float FEAT_MEAN[N_FEATURES]  = {{{fmt(sc.mean_)}}};
static const float FEAT_SCALE[N_FEATURES] = {{{fmt(sc.scale_)}}};
static const float MODEL_COEF[N_FEATURES] = {{{fmt(clf.coef_[0])}}};
static const float MODEL_INTERCEPT = {clf.intercept_[0]:.6f}f;
static const float MODEL_THRESHOLD = {best_t:.3f}f;   // max F1 on pooled LOSO predictions ({best_f:.3f})
"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    coefs = dict(zip(FEATURES, np.round(clf.coef_[0], 3)))
    return best_t, coefs


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--label", choices=["rpe", "late"], default="rpe")
    ap.add_argument("--rpe-cut", type=float, default=5.0, help="CR10 >= this counts as fatigued")
    ap.add_argument("--rpe-max-age", type=float, default=180, help="seconds a rating stays valid")
    ap.add_argument("--stride", type=int, default=10,
                    help="keep one row every N seconds (60 s windows overlap heavily)")
    ap.add_argument("--header", default="../firmware/wearable_fatigue_detection_v2/model_params.h")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, qc = load_sessions(args.data, args.label, args.rpe_cut, args.rpe_max_age)
    print("=== Session QC ===")
    print(qc.round(2).to_string(index=False))
    qc.to_csv(os.path.join(args.out, "session_qc.csv"), index=False)

    df = df.dropna(subset=FEATURES + ["y"])
    df = df[df.groupby(["subject", "session"]).cumcount() % args.stride == 0].reset_index(drop=True)
    df["y"] = df["y"].astype(int)

    per_subj_counts = df.groupby("subject")["y"].agg(["size", "mean"])
    print(f"\n=== Labelled data (label={args.label}, stride={args.stride}s) ===")
    print(per_subj_counts.rename(columns={"size": "rows", "mean": "fatigued_rate"}).round(2).to_string())
    n_subj = df["subject"].nunique()
    if n_subj < 3:
        raise SystemExit(f"Need at least 3 subjects with labelled task data, found {n_subj}.")

    # ---- main comparison ----
    models = ["Majority", "HR threshold", "LogReg", "RandomForest"]
    per_subject, preds = loso(df, FEATURES, models)
    summary = summarise(per_subject)
    print("\n=== LOSO results: mean [95% bootstrap CI across subjects] ===")
    print(summary.to_string(index=False))
    per_subject.to_csv(os.path.join(args.out, "loso_per_subject.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "loso_summary.csv"), index=False)
    preds.to_csv(os.path.join(args.out, "loso_predictions.csv"), index=False)

    # ---- probability vs CR10 ----
    if args.label == "rpe":
        lr = preds[preds["model"] == "LogReg"].dropna(subset=["rpe"])
        rhos = [spearmanr(d["p"], d["rpe"]).statistic for _, d in lr.groupby("subject")
                if d["rpe"].nunique() > 1]
        m, lo, hi = bootstrap_ci(rhos)
        print(f"\nSpearman(p_fatigue, CR10), LogReg, per subject: {m:.3f} [{lo:.3f}, {hi:.3f}]")

    # ---- ablation ----
    abl = []
    for name, feats in ABLATIONS.items():
        ps, _ = loso(df, feats, ["LogReg"])
        s = summarise(ps).iloc[0].to_dict()
        s["model"] = f"LogReg - {name}"
        abl.append(s)
    abl = pd.DataFrame(abl)
    print("\n=== Ablation (LogReg, LOSO) ===")
    print(abl.to_string(index=False))
    abl.to_csv(os.path.join(args.out, "ablation.csv"), index=False)

    # ---- export ----
    t, coefs = export_header(df, preds[preds["model"] == "LogReg"], args.header)
    print(f"\nWrote {args.header} (threshold {t:.3f}). Standardised coefficients: {coefs}")
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump(vars(args) | {"subjects": n_subj, "rows": len(df)}, f, indent=2)


if __name__ == "__main__":
    main()
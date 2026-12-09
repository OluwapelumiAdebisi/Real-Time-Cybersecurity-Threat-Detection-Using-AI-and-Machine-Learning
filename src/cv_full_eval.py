"""
cv_full_eval.py  —  k-fold cross-validated evaluation of all three models,
reported SEPARATELY for seen attacks vs. held-out zero-day attacks, with
confusion matrices. Addresses supervisor feedback #1 and #3.

For each of K stratified folds:
  * Train Isolation Forest, Dense Autoencoder, and LSTM-Autoencoder on that
    fold's training split (the autoencoders on benign-only).
  * Evaluate on (a) the fold's SEEN test split and (b) the held-out ZERO-DAY set.
  * Record precision, recall, F1, AUC, FPR for each model on each split.

Then report, per model and per split, mean +/- std across folds, aggregated
confusion matrices, and a paired t-test comparing LSTM-AE vs each baseline on
zero-day F1 (formal H1 test).

Saves results/cv_full_report.txt and results/cv_full_results.json.

Usage:
  python cv_full_eval.py --folds 5 --epochs 20 --seq-len 3
"""

import os, json, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    yaml = None

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)
from scipy import stats


def find_root():
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        if (p / "config.yaml").exists():
            return p
    return Path.cwd()

ROOT = find_root()


def load_cfg():
    p = ROOT / "config.yaml"
    if yaml and p.exists():
        return yaml.safe_load(open(p))
    return {"seed": 42, "paths": {"processed_dir": "data/processed", "results_dir": "results"}}


class Tee:
    def __init__(self, path): self.f = open(path, "w")
    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s, flush=True); self.f.write(s + "\n")
    def close(self): self.f.close()


def seqs(X, y, L):
    n = (len(X)//L)*L
    if n == 0:
        return np.empty((0, L, X.shape[1]), "float32"), np.empty((0,), int)
    return X[:n].reshape(-1, L, X.shape[1]).astype("float32"), y[:n].reshape(-1, L).max(1).astype(int)


def build_lstm(L, nf, seed):
    import tensorflow as tf
    tf.random.set_seed(seed)
    from tensorflow.keras import layers, Model
    inp = layers.Input(shape=(L, nf))
    e = layers.LSTM(64, activation="tanh", return_sequences=True)(inp)
    e = layers.LSTM(32, activation="tanh", return_sequences=False)(e)
    b = layers.RepeatVector(L)(e)
    d = layers.LSTM(32, activation="tanh", return_sequences=True)(b)
    d = layers.LSTM(64, activation="tanh", return_sequences=True)(d)
    out = layers.TimeDistributed(layers.Dense(nf))(d)
    m = Model(inp, out); m.compile(optimizer="adam", loss="mse"); return m


def build_dense(nf, seed):
    import tensorflow as tf
    tf.random.set_seed(seed)
    from tensorflow.keras import layers, Model
    inp = layers.Input(shape=(nf,))
    e = layers.Dense(64, activation="relu")(inp)
    e = layers.Dense(32, activation="relu")(e)
    z = layers.Dense(16, activation="relu")(e)
    d = layers.Dense(32, activation="relu")(z)
    d = layers.Dense(64, activation="relu")(d)
    out = layers.Dense(nf, activation="linear")(d)
    m = Model(inp, out); m.compile(optimizer="adam", loss="mse"); return m


def metrics(y, yp, score=None):
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    out = {"precision": float(precision_score(y, yp, zero_division=0)),
           "recall": float(recall_score(y, yp, zero_division=0)),
           "f1": float(f1_score(y, yp, zero_division=0)),
           "fpr": float(fp/(fp+tn)) if (fp+tn) else 0.0,
           "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}
    if score is not None and len(np.unique(y)) > 1:
        try: out["auc"] = float(roc_auc_score(y, score))
        except Exception: out["auc"] = None
    return out


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seq-len", type=int, default=3)
    ap.add_argument("--if-contamination", type=float, default=0.30)
    args = ap.parse_args()
    seed = cfg.get("seed", 42); np.random.seed(seed)
    proc = ROOT / cfg["paths"]["processed_dir"]
    res = ROOT / cfg["paths"]["results_dir"]; res.mkdir(parents=True, exist_ok=True)
    log = Tee(res / "cv_full_report.txt")

    log("=" * 68)
    log(f"{args.folds}-FOLD CV: 3 MODELS x (SEEN vs ZERO-DAY), WITH CONFUSION MATRICES")
    log("=" * 68)

    X_tr = pd.read_csv(proc / "X_train.csv").values.astype("float32")
    X_te = pd.read_csv(proc / "X_test.csv").values.astype("float32")
    y_tr = pd.read_csv(proc / "y_train.csv")["binary_label"].values
    y_te = pd.read_csv(proc / "y_test.csv")["binary_label"].values
    Xz = pd.read_csv(proc / "X_zeroday.csv").values.astype("float32")
    yz = pd.read_csv(proc / "y_zeroday.csv")["binary_label"].values
    X = np.vstack([X_tr, X_te]); y = np.concatenate([y_tr, y_te])
    nf, L = X.shape[1], args.seq_len
    log(f"CV pool {X.shape} | zero-day {Xz.shape}")

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=seed)
    # accumulators: results[model][split] = list of metric dicts; conf[model][split]=2x2 sum
    models = ["isolation_forest", "dense_ae", "lstm_ae"]
    splits = ["seen", "zero_day"]
    acc = {m: {s: [] for s in splits} for m in models}
    conf = {m: {s: np.zeros((2, 2), int) for s in splits} for m in models}

    for k, (tr_i, ev_i) in enumerate(skf.split(X, y), 1):
        Xtr, ytr = X[tr_i], y[tr_i]
        Xseen, yseen = X[ev_i], y[ev_i]
        log(f"\n--- Fold {k} ---")

        # ---- Isolation Forest ----
        iso = IsolationForest(n_estimators=200, contamination=args.if_contamination,
                              random_state=seed, n_jobs=-1).fit(Xtr)
        for s, (Xs, ys) in [("seen", (Xseen, yseen)), ("zero_day", (Xz, yz))]:
            yp = (iso.predict(Xs) == -1).astype(int)
            sc = -iso.score_samples(Xs)
            acc["isolation_forest"][s].append(metrics(ys, yp, sc))
            conf["isolation_forest"][s] += confusion_matrix(ys, yp, labels=[0, 1])

        # ---- Dense AE (benign-only) ----
        Xb = Xtr[ytr == 0]
        dae = build_dense(nf, seed + k)
        dae.fit(Xb, Xb, epochs=args.epochs, batch_size=256, validation_split=0.1, verbose=0)
        de = lambda A: np.mean(np.square(A - dae.predict(A, verbose=0)), axis=1)
        dthr = float(np.percentile(de(Xb), 90))
        for s, (Xs, ys) in [("seen", (Xseen, yseen)), ("zero_day", (Xz, yz))]:
            err = de(Xs); yp = (err > dthr).astype(int)
            acc["dense_ae"][s].append(metrics(ys, yp, err))
            conf["dense_ae"][s] += confusion_matrix(ys, yp, labels=[0, 1])

        # ---- LSTM-AE (benign-only) ----
        tr_seq, _ = seqs(Xb, np.zeros(len(Xb)), L)
        lae = build_lstm(L, nf, seed + k)
        lae.fit(tr_seq, tr_seq, epochs=args.epochs, batch_size=128, validation_split=0.1, verbose=0)
        le = lambda S: np.mean(np.square(S - lae.predict(S, verbose=0)), axis=(1, 2))
        lthr = float(np.percentile(le(tr_seq), 90))
        for s, (Xs, ys) in [("seen", (Xseen, yseen)), ("zero_day", (Xz, yz))]:
            Sq, Sl = seqs(Xs, ys, L)
            err = le(Sq); yp = (err > lthr).astype(int)
            acc["lstm_ae"][s].append(metrics(Sl, yp, err))
            conf["lstm_ae"][s] += confusion_matrix(Sl, yp, labels=[0, 1])
        log(f"  fold {k} done")

    # ---- Report mean +/- std ----
    def ms(vals): a = np.array(vals); return a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0
    out = {"folds": args.folds, "per_model": {}, "confusion": {}}
    for m in models:
        out["per_model"][m] = {}
        log("\n" + "=" * 68)
        log(f"MODEL: {m.upper().replace('_',' ')}")
        log("=" * 68)
        for s in splits:
            rows = acc[m][s]
            summary = {}
            log(f"  [{s}]  (mean +/- std over {args.folds} folds)")
            for metric in ["precision", "recall", "f1", "fpr"]:
                mu, sd = ms([r[metric] for r in rows])
                summary[metric] = {"mean": float(mu), "std": float(sd)}
                log(f"      {metric:10s} {mu:.3f} +/- {sd:.3f}")
            aucs = [r["auc"] for r in rows if r.get("auc") is not None]
            if aucs:
                mu, sd = ms(aucs); summary["auc"] = {"mean": float(mu), "std": float(sd)}
                log(f"      {'auc':10s} {mu:.3f} +/- {sd:.3f}")
            cm = conf[m][s]
            log(f"      confusion [[TN {cm[0,0]}, FP {cm[0,1]}], [FN {cm[1,0]}, TP {cm[1,1]}]]")
            out["per_model"][m][s] = summary
            out["confusion"][f"{m}_{s}"] = cm.tolist()

    # ---- H1: paired t-test on ZERO-DAY F1 ----
    log("\n" + "=" * 68); log("HYPOTHESIS H1 (zero-day F1): LSTM-AE vs baselines"); log("=" * 68)
    lstm_zf1 = np.array([r["f1"] for r in acc["lstm_ae"]["zero_day"]])
    for base in ["isolation_forest", "dense_ae"]:
        b_zf1 = np.array([r["f1"] for r in acc[base]["zero_day"]])
        t, p2 = stats.ttest_rel(lstm_zf1, b_zf1)
        p1 = p2/2 if t > 0 else 1 - p2/2
        sig = "SIGNIFICANT" if p1 < 0.05 and (lstm_zf1.mean() > b_zf1.mean()) else "not significant"
        log(f"  LSTM-AE ({lstm_zf1.mean():.3f}) vs {base} ({b_zf1.mean():.3f}): "
            f"t={t:.3f}, p(one-sided)={p1:.5f}  -> {sig}")
        out.setdefault("h1_tests", {})[base] = {"t": float(t), "p_one_sided": float(p1),
                                                "lstm_mean": float(lstm_zf1.mean()),
                                                "base_mean": float(b_zf1.mean()), "significant": bool(sig.startswith("SIG"))}

    json.dump(out, open(res / "cv_full_results.json", "w"), indent=2)
    log(f"\nSaved: results/cv_full_results.json, results/cv_full_report.txt")
    log("=" * 68)
    log.close()


if __name__ == "__main__":
    main()

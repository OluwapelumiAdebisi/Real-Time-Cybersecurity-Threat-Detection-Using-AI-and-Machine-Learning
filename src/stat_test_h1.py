"""
stat_test_h1.py  —  Formal statistical test for Hypothesis H1.

H1: the unsupervised LSTM-Autoencoder achieves a statistically significantly
    higher F1-score on zero-day attack traffic than the Isolation Forest baseline.

Protocol (as specified in the paper skeleton):
  * 5-fold cross-validation. For each fold, train both models on that fold's
    training split (LSTM-AE on benign-only; Isolation Forest on the training data)
    and evaluate F1 on a held-out evaluation set that INCLUDES the zero-day
    (unseen web-attack) flows, so each fold yields one paired (IF_F1, LSTM_F1).
  * Paired t-test AND Wilcoxon signed-rank test on the 5 paired F1 scores.
  * Report mean +/- std F1 per model, the test statistics, p-values, and the
    verdict at alpha = 0.05.

Notes:
  - Zero-day flows are added to EACH fold's evaluation set (never to training),
    preserving the unseen-attack condition while giving every fold attack signal
    to score. This matches the project's zero-day hold-out design.
  - Thresholds are set per fold from the benign training errors (90th percentile),
    consistent with the main experiments — no test leakage.

Saves results/h1_stat_test_report.txt and results/h1_stat_test_results.json.

Usage:
  python stat_test_h1.py --epochs 20 --folds 5 --seq-len 3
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
from sklearn.metrics import f1_score
from scipy import stats


def find_root():
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        if (p / "config.yaml").exists():
            return p
    # fall back: look for data/processed under cwd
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
        s = " ".join(str(x) for x in a); print(s); self.f.write(s + "\n")
    def close(self): self.f.close()


def make_sequences(X, y, L):
    n = (len(X) // L) * L
    if n == 0:
        return np.empty((0, L, X.shape[1]), "float32"), np.empty((0,), int)
    X, y = X[:n], y[:n]
    seqs = X.reshape(-1, L, X.shape[1]).astype("float32")
    labs = y.reshape(-1, L).max(axis=1).astype(int)
    return seqs, labs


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
    m = Model(inp, out); m.compile(optimizer="adam", loss="mse")
    return m


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=3)
    ap.add_argument("--if-contamination", type=float, default=0.30)
    args = ap.parse_args()

    seed = cfg.get("seed", 42)
    np.random.seed(seed)
    proc = ROOT / cfg["paths"]["processed_dir"]
    res = ROOT / cfg["paths"]["results_dir"]; res.mkdir(parents=True, exist_ok=True)
    log = Tee(res / "h1_stat_test_report.txt")

    log("=" * 64)
    log("H1 STATISTICAL TEST — LSTM-AE vs Isolation Forest (zero-day F1)")
    log("=" * 64)
    log(f"{args.folds}-fold CV | LSTM seq_len={args.seq_len} epochs={args.epochs} "
        f"| IF contamination={args.if_contamination}")

    # Load data. Combine train+test into one pool for CV; keep zero-day separate.
    X_tr = pd.read_csv(proc / "X_train.csv").values.astype("float32")
    X_te = pd.read_csv(proc / "X_test.csv").values.astype("float32")
    y_tr = pd.read_csv(proc / "y_train.csv")["binary_label"].values
    y_te = pd.read_csv(proc / "y_test.csv")["binary_label"].values
    Xz = pd.read_csv(proc / "X_zeroday.csv").values.astype("float32")
    yz = pd.read_csv(proc / "y_zeroday.csv")["binary_label"].values  # all 1

    X = np.vstack([X_tr, X_te]); y = np.concatenate([y_tr, y_te])
    nf = X.shape[1]
    log(f"CV pool: {X.shape} | zero-day: {Xz.shape}")

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=seed)
    if_f1s, lstm_f1s = [], []

    for k, (tr_idx, ev_idx) in enumerate(skf.split(X, y), 1):
        Xtr, ytr = X[tr_idx], y[tr_idx]
        Xev, yev = X[ev_idx], y[ev_idx]
        # add zero-day flows into the evaluation split (never into training)
        Xev = np.vstack([Xev, Xz]); yev = np.concatenate([yev, yz])

        # ----- Isolation Forest -----
        iso = IsolationForest(n_estimators=200, contamination=args.if_contamination,
                              random_state=seed, n_jobs=-1).fit(Xtr)
        if_pred = (iso.predict(Xev) == -1).astype(int)
        if_f1 = f1_score(yev, if_pred, zero_division=0)

        # ----- LSTM-AE (benign-only) -----
        Xtr_benign = Xtr[ytr == 0]
        tr_seq, _ = make_sequences(Xtr_benign, np.zeros(len(Xtr_benign)), args.seq_len)
        ev_seq, ev_lab = make_sequences(Xev, yev, args.seq_len)
        model = build_lstm(args.seq_len, nf, seed + k)
        model.fit(tr_seq, tr_seq, epochs=args.epochs, batch_size=128,
                  validation_split=0.1, verbose=0)
        def serr(S):
            return np.mean(np.square(S - model.predict(S, verbose=0)), axis=(1, 2))
        thr = float(np.percentile(serr(tr_seq), 90))
        lstm_pred = (serr(ev_seq) > thr).astype(int)
        lstm_f1 = f1_score(ev_lab, lstm_pred, zero_division=0)

        if_f1s.append(if_f1); lstm_f1s.append(lstm_f1)
        log(f"  fold {k}: IF F1={if_f1:.4f}   LSTM-AE F1={lstm_f1:.4f}")

    if_f1s = np.array(if_f1s); lstm_f1s = np.array(lstm_f1s)
    diff = lstm_f1s - if_f1s

    log("\n" + "-" * 64)
    log(f"  Isolation Forest F1: {if_f1s.mean():.4f} +/- {if_f1s.std(ddof=1):.4f}")
    log(f"  LSTM-AE F1:          {lstm_f1s.mean():.4f} +/- {lstm_f1s.std(ddof=1):.4f}")
    log(f"  Mean paired diff (LSTM - IF): {diff.mean():.4f}")

    # Paired t-test (one-sided: LSTM > IF)
    t_stat, t_p_two = stats.ttest_rel(lstm_f1s, if_f1s)
    t_p_one = t_p_two / 2 if t_stat > 0 else 1 - t_p_two / 2
    # Wilcoxon signed-rank (needs non-zero diffs)
    try:
        w_stat, w_p = stats.wilcoxon(lstm_f1s, if_f1s, alternative="greater")
    except Exception as e:
        w_stat, w_p = float("nan"), float("nan")
        log(f"  (Wilcoxon could not run: {e})")

    log("\n  Paired t-test (H1: LSTM > IF, one-sided):")
    log(f"    t = {t_stat:.4f}, p = {t_p_one:.5f}")
    log(f"  Wilcoxon signed-rank (one-sided, greater):")
    log(f"    W = {w_stat}, p = {w_p:.5f}")

    alpha = 0.05
    sig = (t_p_one < alpha)
    log("\n" + "=" * 64)
    log("H1 VERDICT")
    log("=" * 64)
    if sig and diff.mean() > 0:
        log(f"  H1 SUPPORTED: LSTM-AE F1 is significantly higher than Isolation")
        log(f"  Forest on zero-day traffic (paired t-test p={t_p_one:.5f} < 0.05).")
    else:
        log(f"  H1 NOT significant at alpha=0.05 under these settings "
            f"(p={t_p_one:.5f}). Report observed means and discuss.")

    json.dump({
        "if_f1": if_f1s.tolist(), "lstm_f1": lstm_f1s.tolist(),
        "if_mean": float(if_f1s.mean()), "if_std": float(if_f1s.std(ddof=1)),
        "lstm_mean": float(lstm_f1s.mean()), "lstm_std": float(lstm_f1s.std(ddof=1)),
        "mean_diff": float(diff.mean()),
        "ttest_t": float(t_stat), "ttest_p_one_sided": float(t_p_one),
        "wilcoxon_W": float(w_stat), "wilcoxon_p": float(w_p),
        "alpha": alpha, "h1_supported": bool(sig and diff.mean() > 0),
    }, open(res / "h1_stat_test_results.json", "w"), indent=2)
    log(f"\n  Saved: results/h1_stat_test_results.json")
    log("=" * 64)
    log.close()


if __name__ == "__main__":
    main()

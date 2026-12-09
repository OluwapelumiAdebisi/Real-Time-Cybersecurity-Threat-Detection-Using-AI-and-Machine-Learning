"""
streaming_demo.py  —  Live streaming proof-of-concept (Objective 6 / 2C).

A runnable demonstration that replays network flows one at a time through the
trained LSTM-Autoencoder exactly as Algorithm 1 specifies: flows are buffered
into sliding windows, each window is scored by reconstruction error, and when
the error exceeds the threshold an ALERT is raised with its top contributing
features (reconstruction-error attribution) for analyst triage.

This turns the paper's Algorithm 1 from pseudocode into a working prototype,
satisfying the Level-7 experimental proof-of-concept requirement. It is
deliberately lightweight and CPU-friendly so it runs anywhere.

Inputs (from data/processed, produced by preprocess_data.py):
  X_train / y_train   — to train the AE on benign flows and set the threshold
  X_test  / y_test    — replayed as the "live" stream
  X_zeroday           — unseen web attacks, appended to the stream
  feature_columns.json

Output:
  * A live, timestamped console log of flows processed and alerts raised, each
    alert naming the window, its anomaly score, and its top-3 driving features.
  * results/streaming_demo_log.txt  — the same log, saved.
  * results/streaming_demo_summary.json — counts and detection summary.

Usage:
  python streaming_demo.py --seq-len 3 --epochs 20 --stream 2000
"""

import os, json, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    yaml = None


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


def build_ae(L, nf, seed):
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
    ap.add_argument("--seq-len", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--stream", type=int, default=2000, help="How many test flows to replay.")
    ap.add_argument("--zero-day", type=int, default=200, help="Zero-day flows to append to the stream.")
    args = ap.parse_args()
    seed = cfg.get("seed", 42); np.random.seed(seed)

    proc = ROOT / cfg["paths"]["processed_dir"]
    res = ROOT / cfg["paths"]["results_dir"]; res.mkdir(parents=True, exist_ok=True)
    log = Tee(res / "streaming_demo_log.txt")

    feats = json.load(open(proc / "feature_columns.json")) if (proc / "feature_columns.json").exists() else None
    X_tr = pd.read_csv(proc / "X_train.csv")
    if feats is None: feats = list(X_tr.columns)
    X_tr = X_tr.values.astype("float32")
    y_tr = pd.read_csv(proc / "y_train.csv")["binary_label"].values
    X_te = pd.read_csv(proc / "X_test.csv").values.astype("float32")
    y_te = pd.read_csv(proc / "y_test.csv")["binary_label"].values
    Xz = pd.read_csv(proc / "X_zeroday.csv").values.astype("float32")
    nf, L = X_tr.shape[1], args.seq_len

    log("=" * 64)
    log("LIVE STREAMING INTRUSION-DETECTION PROTOTYPE (Algorithm 1)")
    log("=" * 64)
    log("Training detector on benign traffic...")

    Xb = X_tr[y_tr == 0]
    ae = build_ae(L, nf, seed)
    ae.fit(Xb.reshape(-1, 1, nf).repeat(L, axis=1)[: (len(Xb)//L)*L].reshape(-1, L, nf),
           Xb.reshape(-1, 1, nf).repeat(L, axis=1)[: (len(Xb)//L)*L].reshape(-1, L, nf),
           epochs=1, batch_size=256, verbose=0)  # tiny warm-up to build graph
    # proper training on benign windows
    nben = (len(Xb)//L)*L
    tr_seq = Xb[:nben].reshape(-1, L, nf)
    ae.fit(tr_seq, tr_seq, epochs=args.epochs, batch_size=128, validation_split=0.1, verbose=0)

    def werr(W):  # per-window mean sq error, W shape (L,nf)
        wr = ae.predict(W[None, ...], verbose=0)[0]
        return float(np.mean((W - wr) ** 2)), np.mean((W - wr) ** 2, axis=0)  # scalar, per-feature

    # threshold from benign training windows (90th pct)
    tr_err = np.mean(np.square(tr_seq - ae.predict(tr_seq, verbose=0)), axis=(1, 2))
    thr = float(np.percentile(tr_err, 90))
    log(f"Detector ready. Anomaly threshold τ = {thr:.5f}")
    log(f"Replaying live flow stream (test flows + appended zero-day attacks)...\n")

    # Build the live stream: test flows, then zero-day flows appended at the end.
    stream_X = np.vstack([X_te[:args.stream], Xz[:args.zero_day]])
    stream_y = np.concatenate([y_te[:args.stream], np.ones(min(args.zero_day, len(Xz)), dtype=int)])

    buffer = []
    alerts = 0; windows = 0; tp = 0; fp = 0
    t0 = time.time()
    for i, (x, lab) in enumerate(zip(stream_X, stream_y)):
        buffer.append(x)
        if len(buffer) == L:
            W = np.stack(buffer).astype("float32")
            score, per_feat = werr(W)
            windows += 1
            win_is_attack = int(stream_y[i-L+1:i+1].max())  # any-attack labelling
            if score > thr:
                alerts += 1
                top = np.argsort(per_feat)[::-1][:3]
                tag = "ZERO-DAY" if i >= args.stream else "attack"
                verdict = "TRUE-POS" if win_is_attack else "false-pos"
                if win_is_attack: tp += 1
                else: fp += 1
                log(f"[flow {i:5d}] ⚠ ALERT  score={score:.4f}  ({verdict})  "
                    f"top features: {feats[top[0]]}, {feats[top[1]]}, {feats[top[2]]}")
            buffer = buffer[1:]  # slide by one (streaming)
    elapsed = time.time() - t0

    log(f"\n{'='*64}")
    log("STREAM COMPLETE")
    log(f"{'='*64}")
    log(f"  flows replayed : {len(stream_X):,}")
    log(f"  windows scored : {windows:,}")
    log(f"  alerts raised  : {alerts:,}  (true-pos {tp}, false-pos {fp})")
    log(f"  wall-clock     : {elapsed:.2f}s  ({1000*elapsed/max(windows,1):.3f} ms/window)")
    log(f"  demonstrates   : live buffering, windowing, reconstruction-error")
    log(f"                   detection, and per-alert feature attribution per Algorithm 1.")
    log("="*64)

    json.dump({"flows": int(len(stream_X)), "windows": windows, "alerts": alerts,
               "true_pos": tp, "false_pos": fp, "threshold": thr,
               "ms_per_window": 1000*elapsed/max(windows,1)},
              open(res / "streaming_demo_summary.json", "w"), indent=2)
    log.close()


if __name__ == "__main__":
    main()

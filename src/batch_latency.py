"""
batch_latency.py  —  Per-sample inference latency across batch sizes (Figure 2).

Measures LSTM-Autoencoder per-sample inference latency at batch sizes
{1, 16, 64, 256}. If a GPU is present, it measures BOTH GPU and CPU; otherwise
CPU only (and says so). Produces the data and figure for the paper's Figure 2.

Protocol:
  * Train the LSTM-AE once on benign sequences.
  * For each (device, batch_size): warm up, then time many predict() calls over
    the test sequences in that batch size; report mean per-sample latency (ms)
    and its standard deviation across repeats.

Saves results/batch_latency_report.txt, results/batch_latency_results.json,
results/batch_latency.png.

Usage:
  python batch_latency.py --epochs 20 --seq-len 3 --repeats 5
"""

import os, json, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    yaml = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
        s = " ".join(str(x) for x in a); print(s); self.f.write(s + "\n")
    def close(self): self.f.close()


def make_sequences(X, L):
    n = (len(X) // L) * L
    return X[:n].reshape(-1, L, X.shape[1]).astype("float32")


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


def measure(model, seqs, batch, repeats):
    """Mean & std per-sample latency (ms) for a given batch size."""
    _ = model.predict(seqs[:batch], batch_size=batch, verbose=0)  # warm-up
    per_sample = []
    for _ in range(repeats):
        t0 = time.time()
        _ = model.predict(seqs, batch_size=batch, verbose=0)
        dt = time.time() - t0
        per_sample.append(1000.0 * dt / len(seqs))
    return float(np.mean(per_sample)), float(np.std(per_sample))


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seq-len", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 16, 64, 256])
    args = ap.parse_args()
    seed = cfg.get("seed", 42)
    np.random.seed(seed)

    proc = ROOT / cfg["paths"]["processed_dir"]
    res = ROOT / cfg["paths"]["results_dir"]; res.mkdir(parents=True, exist_ok=True)
    log = Tee(res / "batch_latency_report.txt")
    log("=" * 60); log("BATCH-SIZE LATENCY PROFILING (Figure 2)"); log("=" * 60)

    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    log(f"GPUs visible: {len(gpus)}  ({'GPU+CPU measured' if gpus else 'CPU only'})")

    X_tr = pd.read_csv(proc / "X_train.csv").values.astype("float32")
    X_te = pd.read_csv(proc / "X_test.csv").values.astype("float32")
    y_tr = pd.read_csv(proc / "y_train.csv")["binary_label"].values
    nf = X_tr.shape[1]; L = args.seq_len

    tr_seq = make_sequences(X_tr[y_tr == 0], L)
    te_seq = make_sequences(X_te, L)
    log(f"train {tr_seq.shape} | test {te_seq.shape}")

    model = build_lstm(L, nf, seed)
    t0 = time.time()
    model.fit(tr_seq, tr_seq, epochs=args.epochs, batch_size=128,
              validation_split=0.1, verbose=0)
    log(f"trained in {time.time()-t0:.1f}s")

    # devices to measure
    devices = []
    if gpus:
        devices.append(("GPU", "/GPU:0"))
    devices.append(("CPU", "/CPU:0"))

    results = {}
    log(f"\n  {'device':>6s} {'batch':>6s} {'ms/sample':>11s} {'std':>8s}")
    for dname, dpath in devices:
        results[dname] = {}
        for bs in args.batch_sizes:
            with tf.device(dpath):
                mean_ms, std_ms = measure(model, te_seq, bs, args.repeats)
            results[dname][bs] = {"mean_ms": mean_ms, "std_ms": std_ms}
            log(f"  {dname:>6s} {bs:>6d} {mean_ms:>11.4f} {std_ms:>8.4f}")

    # figure
    plt.figure(figsize=(7, 4))
    for dname in results:
        bss = sorted(results[dname])
        means = [results[dname][b]["mean_ms"] for b in bss]
        plt.plot(bss, means, "o-", label=dname)
    plt.axhline(1.0, color="red", ls=":", alpha=.6, label="1 ms target")
    plt.xlabel("batch size"); plt.ylabel("per-sample latency (ms)")
    plt.xscale("log", base=2); plt.yscale("log")
    plt.title("LSTM-AE per-sample inference latency")
    plt.legend(); plt.grid(alpha=.3, which="both"); plt.tight_layout()
    plt.savefig(res / "batch_latency.png", dpi=140); plt.close()

    log("\n" + "=" * 60)
    sub_ms = all(results[d][b]["mean_ms"] < 1.0
                 for d in results for b in results[d])
    log(f"  All configurations sub-millisecond? {sub_ms}")
    json.dump({"has_gpu": bool(gpus), "results": results},
              open(res / "batch_latency_results.json", "w"), indent=2)
    log(f"  Saved: results/batch_latency_results.json, results/batch_latency.png")
    log("=" * 60)
    log.close()


if __name__ == "__main__":
    main()

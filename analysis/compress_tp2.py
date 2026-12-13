#!/usr/bin/env python3
"""Les conclusions du TP2 tiennent-elles sur des données quantifiées ?

Quantifie les snapshots float32 d'origine sur N bits (même formule que
insitu_compress.h), refait trois analyses du TP2 sur les données reconstruites et
les compare à l'original :
    statistiques par snapshot : variance et énergie (écart relatif), moyenne
        (écart rapporté à l'écart-type : la moyenne d'une onde est ~ 0)
    POD : nombre de modes pour 99 % de l'énergie
    vitesse de l'onde estimée sur les snapshots
Seuil = plus petit N testé dont tous les écarts restent sous --tol.

    python3 analysis/compress_tp2.py --snap-dir snapshots --bits 4 8 12 16
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adhoc_io as io  # noqa: E402
from adhoc_ml import pod, velocity_from_snapshots  # noqa: E402


def quantize(X, bits):
    """Quantification par snapshot puis reconstruction (bornes = min/max du snapshot)."""
    qmax = np.float32((1 << bits) - 1)
    Y = np.empty_like(X)
    for k, x in enumerate(X):
        lo, hi = x.min(), x.max()
        if hi > lo:
            q = np.floor(np.clip((x - lo) * (qmax / (hi - lo)), 0, qmax) + np.float32(0.5))
            Y[k] = lo + q * ((hi - lo) / qmax)
        else:
            Y[k] = lo
    return Y


def analyse(X, iters, dt, xyz, src):
    v = velocity_from_snapshots(X, iters, dt, xyz, src)
    X64 = X.astype(np.float64)
    return {"mean": X64.mean(1), "var": X64.var(1), "energy": (X64 ** 2).sum(1),
            "k99": pod(X)[0]["k99"], "c": v["c_estimated"] if v else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snap-dir", default="snapshots")
    ap.add_argument("--bits", type=int, nargs="+", default=[4, 8, 12, 16])
    ap.add_argument("--src", type=float, nargs=3, default=[1010.0, 1010.0, 1010.0])
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--out", default="compress_tp2")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    probe = io.Probe("compress_tp2")
    snaps = io.list_snapshots(args.snap_dir)
    xyz = io.read_nodes(args.snap_dir, probe)
    X = np.stack([io.read_snapshot(p, probe, n_nodes=xyz.shape[0]) for _, p in snaps])
    iters = np.array([it for it, _ in snaps])
    dt = io.snapshot_dt(args.snap_dir, None)
    ref = analyse(X, iters, dt, xyz, args.src)
    std = np.sqrt(ref["var"].max())

    print(f"{'bits':>4s} {'moyenne':>9s} {'variance':>9s} {'énergie':>9s} {'k99':>4s} {'vitesse':>9s}")
    results, threshold = {}, None
    for bits in sorted(args.bits):
        got = analyse(quantize(X, bits), iters, dt, xyz, args.src)
        d = {"mean": float(np.abs(got["mean"] - ref["mean"]).max() / std),
             "var": float(np.abs(got["var"] - ref["var"]).max() / ref["var"].max()),
             "energy": float(np.abs(got["energy"] - ref["energy"]).max() / ref["energy"].max()),
             "k99_diff": int(got["k99"] - ref["k99"]),
             "velocity": abs(got["c"] - ref["c"]) / ref["c"] if (got["c"] and ref["c"]) else None}
        d["ok"] = max(d["mean"], d["var"], d["energy"]) <= args.tol and d["k99_diff"] == 0 and \
            (d["velocity"] is None or d["velocity"] <= args.tol)
        results[bits] = d
        vel = f"{d['velocity']:9.2e}" if d["velocity"] is not None else "        -"
        print(f"{bits:4d} {d['mean']:9.2e} {d['var']:9.2e} {d['energy']:9.2e} {d['k99_diff']:+4d} {vel}"
              + ("" if d["ok"] else "   <- conclusions changent"))
        if d["ok"] and threshold is None:
            threshold = bits

    print(f"Seuil : {threshold} bits (tolérance {args.tol:.0%})" if threshold else "Aucun N testé ne suffit")
    with open(os.path.join(args.out, "compress_tp2.json"), "w") as f:
        json.dump({"tol": args.tol, "threshold_bits": threshold, "k99_ref": ref["k99"], "c_ref": ref["c"],
                   "cases": results}, f, indent=2)


if __name__ == "__main__":
    main()

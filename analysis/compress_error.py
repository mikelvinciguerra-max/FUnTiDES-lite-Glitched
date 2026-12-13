#!/usr/bin/env python3
"""Erreur de la compression avec perte.

Compare chaque snapshot compressé (--compress) au snapshot float32 d'origine
(--snapshots, même intervalle) :
    NRMSE      = sqrt(moyenne (p - p')^2) / max|p|
    erreur max = max|p - p'| / max|p|
max|p| est pris sur le snapshot d'origine. Pas d'erreur relative point par point :
là où p ~ 0, |p - p'| / |p| n'a pas de sens.

    python3 analysis/compress_error.py --snap-dir snapshots --compressed c_f16 c_q8 c_q16
Sorties (--out) : compress_error.csv (une ligne par snapshot et par dossier),
                  compress_error.json (résumé par dossier), fig_compress_error.png
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compress_io as cio  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snap-dir", default="snapshots")
    ap.add_argument("--compressed", nargs="+", required=True)
    ap.add_argument("--out", default="compress_error")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, summary = [], {}
    for folder in args.compressed:
        meta, info = cio.read_folder(folder)
        per = []
        for it, y in cio.iter_snapshots(folder):
            x = np.fromfile(os.path.join(args.snap_dir, f"snapshot_{it:05d}.bin"), dtype=np.float32)
            max_abs = float(np.abs(x).max())
            if max_abs == 0.0:
                continue
            e = x.astype(np.float64) - y
            per.append({"folder": folder, "iteration": it, "time_s": float(info[it]["time_s"]),
                        "nrmse": float(np.sqrt((e ** 2).mean()) / max_abs),
                        "max_err_rel": float(np.abs(e).max() / max_abs)})
        nr = np.array([p["nrmse"] for p in per])
        summary[folder] = {"mode": meta["mode"], "bounds": meta["bounds"],
                           "nrmse_mean": float(nr.mean()), "nrmse_max": float(nr.max()),
                           "max_err_rel_max": float(max(p["max_err_rel"] for p in per))}
        rows += per
        s = summary[folder]
        print(f"{folder:16s} {meta['mode']:4s} {meta['bounds']:8s} NRMSE moyen {s['nrmse_mean']:.2e}, "
              f"max {s['nrmse_max']:.2e} ; erreur max {s['max_err_rel_max']:.2e}")

    with open(os.path.join(args.out, "compress_error.csv"), "w") as f:
        f.write("folder,iteration,time_s,nrmse,max_err_rel\n")
        for r in rows:
            f.write(f"{r['folder']},{r['iteration']},{r['time_s']},{r['nrmse']},{r['max_err_rel']}\n")
    with open(os.path.join(args.out, "compress_error.json"), "w") as f:
        json.dump(summary, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for folder, s in summary.items():
        per = [r for r in rows if r["folder"] == folder]
        ax.semilogy([r["time_s"] for r in per], [r["nrmse"] for r in per], label=f"{s['mode']} {s['bounds']}")
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("NRMSE = RMSE / max|p|")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_compress_error.png"), dpi=130)
    print(f"-> {args.out}/")


if __name__ == "__main__":
    main()

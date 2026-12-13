#!/usr/bin/env python3
"""Taux de compression du RLE snapshot par snapshot au cours du temps.

Taux = taille float32 / taille écrite (compress_snapshots.csv). En regard, la part
des nœuds atteints par l'onde : ceux dont le code diffère du code le plus fréquent
du snapshot (celui de p ~ 0). Le RLE ne gagne que sur les longues suites de codes
égaux : le taux chute à mesure que le front d'onde occupe le domaine.

    python3 analysis/compress_ratio.py c_q8_rle c_q16_rle --out compress_ratio
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compress_io as cio  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default="compress_ratio")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax2 = ax.twinx()
    with open(os.path.join(args.out, "compress_ratio.csv"), "w") as f:
        f.write("folder,time_s,ratio,active_fraction\n")
        for k, folder in enumerate(args.folders):
            meta, rows = cio.read_folder(folder)
            n = int(meta["n_nodes"])
            t, ratio, active = [], [], []
            for it, p in cio.iter_snapshots(folder):
                codes = p  # valeurs reconstruites : mêmes répétitions que les codes
                t.append(float(rows[it]["time_s"]))
                ratio.append(4.0 * n / int(rows[it]["stored_bytes"]))
                active.append(1.0 - np.unique(codes, return_counts=True)[1].max() / n)
                f.write(f"{folder},{t[-1]},{ratio[-1]},{active[-1]}\n")
            label = f"{meta['mode']} + RLE" + (" + diff. temps" if meta.get("delta") == "time" else "")
            ax.semilogy(t, ratio, label=label)
            if k == 0:
                ax2.plot(t, 100 * np.array(active), "k--", lw=1, label="nœuds atteints par l'onde")
            print(f"{folder:16s} taux : début {ratio[0]:7.1f}, fin {ratio[-1]:5.2f} ; "
                  f"nœuds atteints à la fin {active[-1]:.0%}")
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("taux de compression (float32 / écrit)")
    ax2.set_ylabel("nœuds atteints (%)")
    ax2.set_ylim(0, 100)
    ax.grid(alpha=0.3, which="both")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_compress_ratio.png"), dpi=130)
    print(f"-> {args.out}/")


if __name__ == "__main__":
    main()

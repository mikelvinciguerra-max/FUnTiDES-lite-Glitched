#!/usr/bin/env python3
"""Tableau des combinaisons de compression.

Lit les métriques JSON (--metrics-file) des runs --compress et, si le dossier
contient compress_error.json (analysis/compress_error.py), l'erreur de chaque
dossier. Une ligne par combinaison : taille écrite, taux, NRMSE, temps ajouté à
la simulation, temps d'écriture économisé, bilan (économisé - ajouté).

    python3 analysis/compress_table.py runs/*.json --error error/compress_error.json
Sorties : compress_table.csv et compress_table.md (dans --out)
"""

import argparse
import json
import os

COLS = ["cas", "quantif.", "RLE", "diff.", "Mo écrits", "taux", "NRMSE moyen",
        "ajouté (s)", "économisé (s)", "bilan (s)"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metrics", nargs="+")
    ap.add_argument("--error", default=None, help="compress_error.json, clés = dossiers c_<cas>")
    ap.add_argument("--out", default="compress_table")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    err = json.load(open(args.error)) if args.error else {}

    rows = []
    for path in args.metrics:
        m = json.load(open(path))
        if m.get("compress", "none") == "none":
            continue
        case = m.get("label") or os.path.splitext(os.path.basename(path))[0]
        e = err.get(f"c_{case}", {})
        added, saved = m.get("t_compress_added_s", 0.0), m.get("t_compress_write_saved_s", 0.0)
        rows.append([case, m["compress"], "oui" if m.get("t_compress_rle_s", 0) > 0 else "non",
                     "temps" if "delta" in case else "non", m["compress_stored_bytes"] / 1e6,
                     m["compress_ratio"], e.get("nrmse_mean", ""), added, saved, saved - added])
    rows.sort(key=lambda r: -r[5])

    def fmt(v):
        return f"{v:.3g}" if isinstance(v, float) else str(v)

    with open(os.path.join(args.out, "compress_table.csv"), "w") as f:
        f.write(",".join(COLS) + "\n")
        f.writelines(",".join(str(v) for v in r) + "\n" for r in rows)
    lines = ["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    with open(os.path.join(args.out, "compress_table.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Lecture et décompression des snapshots écrits par --compress (insitu_compress.h).

Inverse de la quantification :
    RLE     : runs (code, longueur) -> codes, si --compress-rle
    f16     : demi-précision IEEE 754 -> float32 (exact)
    q8, q16 : x' = lo + q * (hi - lo) / (2^bits - 1), avec lo, hi du snapshot
              (colonnes lo, hi de compress_snapshots.csv)

Comme module :
    import compress_io as cio
    for it, p in cio.iter_snapshots("compressed"):
        ...                                   # p : float32, une valeur par nœud

En ligne de commande : décompresse un dossier en snapshots float32 au format de
--snapshots, pour relancer les scripts du TP2 sur les données reconstruites.
    python3 analysis/compress_io.py compressed --out reconstructed --nodes snapshots
"""

import argparse
import csv
import json
import os
import shutil

import numpy as np


def read_folder(folder):
    """(meta, {itération: ligne du CSV}) d'un dossier --compress-folder."""
    with open(os.path.join(folder, "compress_meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(folder, "compress_snapshots.csv")) as f:
        rows = {int(r["iteration"]): r for r in csv.DictReader(f)}
    return meta, rows


def decode(raw, mode, n, lo, hi):
    """Octets d'un snapshot -> float32 (n valeurs)."""
    raw = np.frombuffer(raw, dtype=np.uint8)
    if mode == "f16":
        return raw[: 2 * n].view("<f2").astype(np.float32)
    if mode == "q8":
        q, qmax = raw[:n], 255
    else:
        q, qmax = raw[: 2 * n].view("<u2"), 65535
    step = np.float32((hi - lo) / qmax) if hi > lo else np.float32(0)
    return np.float32(lo) + q.astype(np.float32) * step


def rle_decode(raw, n, width):
    """Runs (code sur `width` octets, longueur sur 2 octets) -> codes empaquetés."""
    runs = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width + 2)
    codes = runs[:, 0].astype(np.uint32)
    if width == 2:
        codes |= runs[:, 1].astype(np.uint32) << 8
    lengths = runs[:, width].astype(np.int64) | (runs[:, width + 1].astype(np.int64) << 8)
    full = np.repeat(codes, lengths)[:n]
    return full.astype(np.uint8 if width == 1 else "<u2").tobytes()


def read_raw(folder, it, meta):
    """Octets empaquetés du snapshot `it` (après décodage RLE si --compress-rle)."""
    rle = meta.get("rle", False)
    with open(os.path.join(folder, f"snapshot_{it:05d}.{meta['mode']}" + (".rle" if rle else "")), "rb") as f:
        raw = f.read()
    if rle:
        raw = rle_decode(raw, int(meta["n_nodes"]), 1 if meta["mode"] == "q8" else 2)
    return raw


def iter_snapshots(folder):
    meta, rows = read_folder(folder)
    for it in sorted(rows):
        r = rows[it]
        yield it, decode(read_raw(folder, it, meta), meta["mode"], int(meta["n_nodes"]),
                         float(r["lo"]), float(r["hi"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="dossier --compress-folder")
    ap.add_argument("--out", required=True, help="dossier des snapshots float32 reconstruits")
    ap.add_argument("--nodes", default=None, help="dossier --snap-folder : copie nodes.bin et snapshots_meta.json")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    count = 0
    for it, p in iter_snapshots(args.folder):
        p.tofile(os.path.join(args.out, f"snapshot_{it:05d}.bin"))
        count += 1
    if args.nodes:
        for name in ("nodes.bin", "snapshots_meta.json"):
            if os.path.exists(os.path.join(args.nodes, name)):
                shutil.copy(os.path.join(args.nodes, name), os.path.join(args.out, name))
    print(f"{count} snapshots décompressés dans {args.out}")


if __name__ == "__main__":
    main()

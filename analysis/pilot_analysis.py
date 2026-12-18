#!/usr/bin/env python3
"""Analysis of the pilot outputs (--pilot-*), TP3 part 3.

  python3 analysis/pilot_analysis.py pilot/ [--snapshots snapshots/] [--out pilot_report]

Without --snapshots: written volume over time, events, stop.
With --snapshots (same run, --snapshots with the same interval): each ROI is
rebuilt as a full field (zeros outside the region) and compared with the full
snapshot: share of the energy kept, max |p| error, NRMSE.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_roi(path, n):
    with open(path, "rb") as f:
        count = int(np.fromfile(f, np.int64, 1)[0])
        if count < 0:
            return np.fromfile(f, np.float32, n), n
        idx = np.fromfile(f, np.int32, count)
        val = np.fromfile(f, np.float32, count)
    field = np.zeros(n, np.float32)
    field[idx] = val
    return field, count


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--snapshots", type=Path)
    ap.add_argument("--out", type=Path, default=Path("pilot_report"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((a.folder / "pilot_meta.json").read_text())
    n = meta["n_nodes"]
    steps = read_csv(a.folder / "pilot_steps.csv")
    events = read_csv(a.folder / "pilot_events.csv")
    it = np.array([int(s["iteration"]) for s in steps])
    t = np.array([float(s["time_s"]) for s in steps])
    roi_b = np.array([int(s["roi_bytes"]) for s in steps])
    full_b = np.array([int(s["full_bytes"]) for s in steps])
    active = np.array([int(s["active_nodes"]) for s in steps])
    energy = np.array([float(s["energy"]) for s in steps])

    print(f"pilot steps      : {len(steps)} (interval {meta['interval']})")
    if meta["roi"]:
        print(f"ROI volume       : {roi_b.sum()} / {full_b.sum()} bytes "
              f"(ratio {full_b.sum() / max(roi_b.sum(), 1):.2f}), "
              f"{meta.get('dense_steps', 0)} dense steps")
    print(f"event snapshots  : {meta['event_snapshots']}  arrivals {meta['arrivals']}")
    if meta["stop_iteration"] >= 0:
        print(f"early stop       : iteration {meta['stop_iteration']} "
              f"({meta['stop']})")

    rows = []
    if meta["roi"] and a.snapshots:
        for i in it:
            ref_p = a.snapshots / f"snapshot_{i:05d}.bin"
            roi_p = a.folder / f"roi_{i:05d}.bin"
            if not ref_p.exists() or not roi_p.exists():
                continue
            ref = np.fromfile(ref_p, np.float32, n).astype(np.float64)
            rec, _ = read_roi(roi_p, n)
            rec = rec.astype(np.float64)
            e_ref = float((ref ** 2).sum())
            span = ref.max() - ref.min()
            rows.append({
                "iteration": int(i),
                "energy_kept": float((rec ** 2).sum()) / e_ref if e_ref > 0 else 1.0,
                "max_abs_err": float(np.abs(rec - ref).max()),
                "nrmse": float(np.sqrt(((rec - ref) ** 2).mean()) / span) if span > 0 else 0.0,
            })
        with open(a.out / "roi_error.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["iteration", "energy_kept", "max_abs_err", "nrmse"])
            w.writeheader()
            w.writerows(rows)
        if rows:
            ek = np.array([r["energy_kept"] for r in rows])
            print(f"ROI vs snapshots : {len(rows)} compared, energy kept min {ek.min():.6f}, "
                  f"max NRMSE {max(r['nrmse'] for r in rows):.2e}")

    nplots = 2 + bool(rows)
    fig, ax = plt.subplots(nplots, 1, figsize=(8, 3 * nplots), sharex=True)
    if meta["roi"]:
        ax[0].plot(t, 100 * roi_b / full_b, lw=2, color="#2a78d6", label="ROI / full field")
        ax[0].plot(t, 100 * active / n, lw=2, color="#e0761b", ls="--", label="active nodes")
        ax[0].set_ylabel("% of the field")
        ax[0].legend(frameon=False)
    ax[0].set_title("Written volume (ROI)")
    ax[1].plot(t, energy, lw=2, color="#2a78d6")
    ax[1].set_ylabel("energy  sum p²")
    ax[1].set_title("Energy and events")
    colors = {"arrival": "#e0761b", "max_jump": "#7f7f7f", "stop": "#c0392b"}
    seen = set()
    for e in events:
        k = e["kind"]
        ax[1].axvline(float(e["time_s"]), color=colors.get(k, "k"), lw=1, ls=":",
                      label=None if k in seen else k)
        seen.add(k)
    if seen:
        ax[1].legend(frameon=False)
    if rows:
        tr = np.array([r["iteration"] for r in rows]) * meta["dt"]
        ax[2].plot(tr, [100 * (1 - r["energy_kept"]) for r in rows], lw=2, color="#2a78d6")
        ax[2].set_ylabel("% energy lost")
        ax[2].set_title("ROI rebuilt vs full snapshots")
    ax[-1].set_xlabel("time (s)")
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.out / "pilot.png", dpi=120)
    print(f"-> {a.out}/pilot.png")


if __name__ == "__main__":
    main()

"""runs added after the main matrix: python scripts/run_extra.py seeds|sweep|repro|nb1 [n_workers]

seeds  seeds 3 and 4 for every row of the main table, appended to results/summary.csv and curves.npz
sweep  nb3 +reset at page-hinkley thresholds 25, 100, 200, 400 on every stream, seeds 0-2,
       written to results/sweep.csv (threshold 50 is the +reset row of the main table)
repro  neuralbandit2 on every stream, seeds 0-4, appended to results/summary.csv and curves.npz
nb1    neuralbandit1 once per committee member (15 settings), stationary stream, seeds 0-2,
       written to results/nb1.csv

all of them skip runs that are already in their csv, so an interrupted batch can be restarted.
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from run_matrix import NB1, REPRO, ROOT, STREAMS, SWEEP, VARIANTS, data, one

EXTRA_SEEDS = [3, 4]


def main(mode, workers):
    data()
    if mode == "seeds":
        csv, npz = ROOT / "results/summary.csv", ROOT / "results/curves.npz"
        jobs = [(v, s, seed) for s in STREAMS for v in VARIANTS for seed in EXTRA_SEEDS
                if v != "nb3 literal 1/P update" or s == "stationary"]
    elif mode == "repro":
        csv, npz = ROOT / "results/summary.csv", ROOT / "results/curves.npz"
        jobs = [(v, s, seed) for s in STREAMS for v in REPRO for seed in range(5)]
    elif mode == "nb1":
        csv, npz = ROOT / "results/nb1.csv", ROOT / "results/nb1_curves.npz"
        jobs = [(v, "stationary", seed) for v in NB1 for seed in [0, 1, 2]]
    else:
        csv, npz = ROOT / "results/sweep.csv", ROOT / "results/sweep_curves.npz"
        jobs = [(v, s, seed) for s in STREAMS for v in SWEEP for seed in [0, 1, 2]]
    rows, curves = [], {}
    if csv.exists():
        rows = pd.read_csv(csv).to_dict("records")
        with np.load(npz) as z:
            curves = {k: z[k] for k in z.files}
    have = {(r["variant"], r["stream"], r["seed"]) for r in rows}
    jobs = [j for j in jobs if j not in have]
    done = 0
    with Pool(workers) as pool:
        for row, curve in pool.imap_unordered(one, jobs):
            rows.append(row)
            curves[f"{row['variant']}|{row['stream']}|{row['seed']}"] = curve
            done += 1
            print(f"[{done}/{len(jobs)}] {row['stream']:10s} {row['variant']:28s} seed {row['seed']} "
                  f"acc {row['acc_last_100k']:.3f} area {row['post_drift_regret_area']:.0f} alarms {row['alarms']}", flush=True)
            pd.DataFrame(rows).sort_values(["stream", "variant", "seed"]).to_csv(csv, index=False)
            np.savez_compressed(npz, **curves)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)

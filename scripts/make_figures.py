"""turn results/ into the paper's table and figures: python scripts/make_figures.py

reads results/summary.csv + results/curves.npz, writes paper/figures/*.pdf, results/table.md
and paper/figures/table_results.tex. every number in the paper comes from here.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper/figures"
EVERY = 2000
PERIOD = {"r0": 500_000, "r3": 300_000}
ORDER = ["linucb", "nb3", "nb3 +discount .9999", "nb3 +discount .999", "nb3 +reset",
         "nb3 +discount .999 +reset", "nb3 literal 1/P update"]
COLOR = dict(zip(ORDER, ["#888888", "#1f77b4", "#9ecae1", "#2ca02c", "#ff7f0e", "#d62728", "#000000"]))


def ms(g, col, scale=1.0, nd=1):
    v = g[col].dropna() * scale
    return "--" if v.empty else f"{v.mean():.{nd}f} ± {v.std(ddof=0):.{nd}f}"


def table(df):
    rows = []
    for v in ORDER:
        r = {"variant": v}
        g = df[(df.variant == v) & (df.stream == "stationary")]
        r["stationary acc % (last 100k)"] = ms(g, "acc_last_100k", 100)
        r["stationary false alarms"] = ms(g, "alarms", 1, 1)
        for s in ("r0", "r3"):
            g = df[(df.variant == v) & (df.stream == s)]
            r[f"{s} post-drift regret area (k)"] = ms(g, "post_drift_regret_area", 1e-3)
            r[f"{s} adaptation time (k rounds)"] = ms(g, "adaptation_time", 1e-3)
            r[f"{s} acc % overall"] = ms(g, "acc_overall", 100)
        g = df[df.variant == v]
        r["us/round"] = ms(g, "us_per_round", 1, 0)
        r["n seeds"] = int(df[df.variant == v].groupby("stream").seed.nunique().min()) if len(g) else 0
        rows.append(r)
    t = pd.DataFrame(rows).set_index("variant")
    (ROOT / "results/table.md").write_text(t.to_markdown() + "\n")
    # the paper's table: fewer columns than table.md so it fits a two-column page
    cols = [("stationary", "acc_last_100k", 100), ("r0", "post_drift_regret_area", 1e-3), ("r0", "adaptation_time", 1e-3),
            ("r0", "acc_overall", 100), ("r3", "post_drift_regret_area", 1e-3), ("r3", "adaptation_time", 1e-3),
            ("r3", "acc_overall", 100)]
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & stationary & \multicolumn{3}{c}{R0: all classes shift} & \multicolumn{3}{c}{R3: two classes swap} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"policy & acc.\ \% & regret area & adapt.\ time & acc.\ \% & regret area & adapt.\ time & acc.\ \% \\",
             r"\midrule"]
    for v in ORDER:
        cells = [ms(df[(df.variant == v) & (df.stream == s)], c, k).replace("±", r"$\pm$") for s, c, k in cols]
        lines.append(" & ".join([v.replace("nb3", "NB3").replace("linucb", "LinUCB")] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (FIG / "table_results.tex").write_text("\n".join(lines) + "\n")
    return t


def curves(df, npz, stream, variants, name, xlim=None):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for v in variants:
        runs = [npz[k] for k in npz.files if k.split("|")[0] == v and k.split("|")[1] == stream]
        if not runs:
            continue
        a = np.stack(runs)
        x = (np.arange(a.shape[1]) + 1) * EVERY / 1000
        m, s = a.mean(0), a.std(0)
        ax.plot(x, m, color=COLOR[v], lw=1.3, label=v)
        ax.fill_between(x, m - s, m + s, color=COLOR[v], alpha=0.18, lw=0)
    if stream in PERIOD:
        for td in range(PERIOD[stream], int(x[-1] * 1000), PERIOD[stream]):
            ax.axvline(td / 1000, color="k", ls=":", lw=0.8)
    ax.set(xlabel="round (thousands)", ylabel="accuracy, trailing 10k rounds", ylim=(0, 0.85))
    if xlim:
        ax.set_xlim(*xlim)
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=160)
    plt.close(fig)


def main():
    df = pd.read_csv(ROOT / "results/summary.csv")
    npz = np.load(ROOT / "results/curves.npz")
    print(table(df).to_string())
    curves(df, npz, "stationary", ["linucb", "nb3", "nb3 +reset", "nb3 literal 1/P update"], "fig_stationary")
    for s in ("r0", "r3"):
        curves(df, npz, s, ORDER[:6], f"fig_{s}")
        curves(df, npz, s, ORDER[:6], f"fig_{s}_zoom", xlim=(PERIOD[s] / 1000 - 20, PERIOD[s] / 1000 + 200))


if __name__ == "__main__":
    main()

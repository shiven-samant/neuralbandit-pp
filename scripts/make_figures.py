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
PERIOD = {"r0": 500_000, "r1": 500_000, "r2": 500_000, "r3": 300_000}
ORDER = ["linucb", "nb2", "nb3", "nb3 +discount .9999", "nb3 +discount .999", "nb3 +reset",
         "nb3 +discount .999 +reset", "nb3 literal 1/P update"]
COLOR = dict(zip(ORDER, ["#888888", "#9467bd", "#1f77b4", "#9ecae1", "#2ca02c", "#ff7f0e", "#d62728", "#000000"]))
DRIFT_ROWS = ORDER[:-1]  # every row that was run on the drifting streams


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
        for s in ("r0", "r3", "r1", "r2"):
            g = df[(df.variant == v) & (df.stream == s)]
            r[f"{s} post-drift regret area (k)"] = ms(g, "post_drift_regret_area", 1e-3)
            r[f"{s} adaptation time (k rounds)"] = ms(g, "adaptation_time", 1e-3)
            r[f"{s} acc % overall"] = ms(g, "acc_overall", 100)
        g = df[df.variant == v]
        ## timing from seeds 0-2 only: the seed 3-4 batch shared the machine and ran several times slower
        r["us/round (seeds 0-2)"] = ms(g[g.seed < 3], "us_per_round", 1, 0)
        r["n seeds"] = int(df[df.variant == v].groupby("stream").seed.nunique().min()) if len(g) else 0
        rows.append(r)
    t = pd.DataFrame(rows).set_index("variant")
    (ROOT / "results/table.md").write_text(t.to_markdown() + "\n")
    tex_table(df, "table_results", ("r0", "R0: all classes shift"), ("r3", "R3: two classes swap"), stationary=True)
    tex_table(df, "table_results_hard", ("r1", "R1: R0 with 10\\% reward noise"), ("r2", "R2: R0 phased in over 100k rounds"))
    return t


def tex_table(df, name, left, right, stationary=False):
    """the paper's tables: two streams side by side, fewer columns than table.md."""
    cols = [(st, c, k) for st, _ in (left, right)
            for c, k in (("post_drift_regret_area", 1e-3), ("adaptation_time", 1e-3), ("acc_overall", 100))]
    if stationary:
        cols = [("stationary", "acc_last_100k", 100)] + cols
    n0 = 2 + stationary
    head = (" & stationary" if stationary else "") + f" & \\multicolumn{{3}}{{c}}{{{left[1]}}} & \\multicolumn{{3}}{{c}}{{{right[1]}}} \\\\"
    sub = "policy" + (" & acc.\\ \\%" if stationary else "") + " & regret area & adapt.\\ time & acc.\\ \\%" * 2 + " \\\\"
    lines = [f"\\begin{{tabular}}{{l{'r' * len(cols)}}}", "\\toprule", head,
             f"\\cmidrule(lr){{{n0}-{n0 + 2}}}\\cmidrule(lr){{{n0 + 3}-{n0 + 5}}}", sub, "\\midrule"]
    for v in ORDER:
        if not stationary and v == "nb3 literal 1/P update":
            continue
        cells = [ms(df[(df.variant == v) & (df.stream == st)], c, k).replace("±", "$\\pm$") for st, c, k in cols]
        lines.append(" & ".join([v.replace("nb3", "NB3").replace("nb2", "NB2").replace("linucb", "LinUCB")] + cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (FIG / f"{name}.tex").write_text("\n".join(lines) + "\n")


def sweep_table(df):
    """detector sensitivity: the reset row at each page-hinkley threshold, seeds 0-2 for every row."""
    path = ROOT / "results/sweep.csv"
    if not path.exists():
        return
    sw = pd.read_csv(path)
    base = df[df.seed < 3]
    rows = [("no reset", base[base.variant == "nb3"])]
    for h in (25, 50, 100, 200, 400):
        g = base[base.variant == "nb3 +reset"] if h == 50 else sw[sw.variant == f"nb3 +reset thr {h}"]
        rows.append((f"$\\lambda = {h}$" + (" (default)" if h == 50 else ""), g))
    lines = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
             " & \\multicolumn{4}{c}{regret area} & \\multicolumn{2}{c}{alarms per run} & stationary \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}",
             "threshold & R0 & R3 & R1 & R2 & R2 & false, R1 & acc.\\ \\% \\\\", "\\midrule"]
    md = ["| threshold | r0 area (k) | r3 area (k) | r1 area (k) | r2 area (k) | r2 alarms/run | r1 false alarms/run | stationary acc % |", "|---|---|---|---|---|---|---|---|"]
    for label, g in rows:
        st = lambda s: g[g.stream == s]
        cells = [ms(st(s), "post_drift_regret_area", 1e-3) for s in ("r0", "r3", "r1", "r2")]
        cells += [f"{st('r2').alarms.mean():.1f}", f"{st('r1').false_alarms.mean():.1f}", ms(st("stationary"), "acc_last_100k", 100)]
        lines.append(" & ".join([label] + [c.replace("±", "$\\pm$") for c in cells]) + " \\\\")
        md.append("| " + " | ".join([label.replace("$", "").replace("\\lambda = ", "")] + cells) + " |")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (FIG / "table_sweep.tex").write_text("\n".join(lines) + "\n")
    (ROOT / "results/table_sweep.md").write_text("\n".join(md) + "\n")


def nb1_table():
    """neuralbandit1 alone, one run per committee member: stationary accuracy by hidden size and learning rate."""
    path = ROOT / "results/nb1.csv"
    if not path.exists():
        return
    nb1 = pd.read_csv(path)
    nb1["hidden"] = nb1.variant.str.extract(r"h(\d+)").astype(int)
    nb1["lr"] = nb1.variant.str.extract(r"lr([\d.]+)").astype(float)
    lrs, hs = sorted(nb1.lr.unique()), sorted(nb1.hidden.unique())
    cell = lambda h, l: ms(nb1[(nb1.hidden == h) & (nb1.lr == l)], "acc_last_100k", 100)
    lines = ["\\begin{tabular}{r" + "r" * len(lrs) + "}", "\\toprule",
             "hidden units & " + " & ".join(f"$\\eta = {l:g}$" for l in lrs) + " \\\\", "\\midrule"]
    md = ["| hidden units | " + " | ".join(f"lr {l:g}" for l in lrs) + " |", "|---|" + "---|" * len(lrs)]
    for h in hs:
        cells = [cell(h, l) for l in lrs]
        lines.append(" & ".join([str(h)] + [c.replace("±", "$\\pm$") for c in cells]) + " \\\\")
        md.append("| " + " | ".join([str(h)] + cells) + " |")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (FIG / "table_nb1.tex").write_text("\n".join(lines) + "\n")
    (ROOT / "results/table_nb1.md").write_text("\n".join(md) + "\n")


def curves(df, npz, stream, variants, name, xlim=None):
    fig, ax = plt.subplots(figsize=(7, 3.6) if xlim is None and stream != "stationary" else (4.6, 3.4))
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
    sweep_table(df)
    nb1_table()
    curves(df, npz, "stationary", ["linucb", "nb2", "nb3", "nb3 +reset", "nb3 literal 1/P update"], "fig_stationary")
    for s in ("r0", "r3", "r1", "r2"):
        if not (df.stream == s).any():
            continue
        curves(df, npz, s, DRIFT_ROWS, f"fig_{s}")
        curves(df, npz, s, DRIFT_ROWS, f"fig_{s}_zoom", xlim=(PERIOD[s] / 1000 - 20, PERIOD[s] / 1000 + 200))


if __name__ == "__main__":
    main()

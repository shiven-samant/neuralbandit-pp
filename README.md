# neuralbandit-pp

Drift-aware forgetting for a committee of neural contextual bandits. Final project for
COMS 4726 (Deep Learning for Data Science, Columbia, fall 2026), extending
NeuralBandit (Allesiardo, Féraud and Bouneffouf, 2014, [arXiv:1409.8191](https://arxiv.org/abs/1409.8191)).

**Thesis.** After a concept drift the original committee needs 75,000 to 350,000 rounds to
recover, because neither the EXP3 weights nor the networks forget. This project adds
forgetting on purpose in two forms, discounted EXP3 weights and a change-point reset
(Page-Hinkley), and measures on four drift regimes when each one helps and what it costs
when nothing drifts.

The hypotheses, results and limitations are in the paper ([paper/main.tex](paper/main.tex)); notes on the original paper are in [docs/paper-notes.md](docs/paper-notes.md).

Closest prior work: EXP3.R (Allesiardo and Féraud, DSAA 2015) restarts EXP3 when a drift
detector fires. The reset here is that idea on the model-selection layer of a neural
committee, with a Page-Hinkley test and an optional re-initialization of the worst networks.

## Status

| piece | state |
|---|---|
| policy interface, run loop | done |
| streams r0 (paper), r1 (noisy), r2 (gradual), r3 (partial) | done, tested on synthetic data |
| metrics (post-drift regret area, adaptation time, cumulative regret) | done |
| nb3 reproduction (stationary 77.6%, paper 73%) | done |
| nb2 reproduction (stationary 78.3%, paper 76%), all 5 streams, 5 seeds | done, 25 runs, `scripts/run_extra.py repro` |
| nb1, one run per committee setting (stationary 69.2% to 79.4%) | done, 45 runs, `results/nb1.csv` |
| best single network (nb1, 100 hidden, lr 1) on all 5 streams, 5 seeds | done, 25 runs, `scripts/run_extra.py single` |
| linucb baseline (72.0%, paper 72%) | done |
| forgetting: discounted exp3, page-hinkley reset | done |
| results matrix: 6 variants x 5 streams + the literal update on 1, 3 seeds (93 runs) | done, `scripts/run_matrix.py` |
| seeds 3 and 4 for every row (5 seeds total) | done, 62 more runs, `scripts/run_extra.py seeds` |
| page-hinkley threshold sweep (25 to 400) | done, 60 runs, `results/sweep.csv` |
| reset ablation (weights only, re-init only, discount .9999 + reset) on r0 and r3, 5 seeds | done, 30 runs, `results/ablation.csv` |
| paper | `paper/main.tex`, 8 pages max in acm sigconf |
| cts, banditron | not done (cut) |
| replay, ensemble exploration, single modern network, embedding contexts | not done (cut) |

## Results

Mean over 5 seeds; full table in [results/table.md](results/table.md). Regret area is the
number of lost rewards in the 100,000 rounds after a drift.

| policy | stationary acc % | r0 regret area (k) | r0 adaptation (k rounds) | r3 regret area (k) | r3 adaptation (k rounds) |
|---|---|---|---|---|---|
| linucb | 72.0 | 85.9 | 428.3 | 58.7 | 177.2 |
| nb1, best single network | 79.2 | 51.4 | 493.1 | 28.7 | 80.1 |
| nb2 | 78.3 | 45.8 | 257.1 | 30.0 | 60.5 |
| nb3 | 77.6 | 39.3 | 241.5 | 28.4 | 85.1 |
| nb3 + discount .9999 | 75.0 | 34.3 | 151.4 | 28.8 | 42.5 |
| nb3 + reset | 77.6 | 32.8 | 173.1 | 27.6 | 47.8 |
| nb3 + reset, exp3 weights only | 77.6 | 33.0 | 182.9 | 27.1 | 47.7 |
| nb3 + reset, re-initialization only | 77.6 | 36.3 | 219.1 | 28.2 | 79.5 |
| nb3 + discount .999 + reset | 73.7 | 35.8 | 188.5 | 32.5 | 72.9 |

(The two ablation rows raise no alarm on the stationary stream, so their stationary runs are
the nb3 runs.)

What the runs show:

- **The reset helps on abrupt, noise-free drift only.** On r1 (10% reward noise) it makes no
  difference (regret area 34.0k vs 34.2k). On r2 (drift phased in over 100k rounds) it fires
  6.6 times per run for 2 drifts and is slightly worse (46.3k vs 44.9k, in all 5 seeds).
- **The gain comes from the EXP3 weights** ([results/table_ablation.md](results/table_ablation.md)).
  Resetting the weights alone gives 96% of the gain on r0 and beats the full reset on r3;
  re-initializing networks alone gives less than half on r0 and nothing on r3.
- **Discounting costs more than it gives.** It lowers the loss caused by a drift but raises
  the error rate in every round ([results/table_excess.md](results/table_excess.md)); with
  rho = .999 the model-selection weights are close to uniform.
- **The committee is what survives a drift.** The best single network beats both committees
  by 1 to 2 points on the stationary stream ([results/table_nb1.md](results/table_nb1.md)),
  and does not recover from 9 of 10 full relabellings on r0 (61.6% overall vs 71.5% for nb3).
- **NeuralBandit2 against NeuralBandit3:** the paper's two orderings reproduce with smaller
  gaps. nb2 is ahead on the stationary stream (78.3% vs 77.6%, all 5 seeds; paper 76% vs 73%)
  and nb3 is more robust to drift (r0 regret area 39.3k vs 45.8k, 4 of 5 seeds).
- **Threshold sweep** ([results/table_sweep.md](results/table_sweep.md), 3 seeds): with the
  Page-Hinkley threshold at 25, 50, 100, 200 and 400 the r0 gain is the same (32.8k to 33.3k
  vs 38.4k) and the r2 loss stays (45.9k to 47.0k vs 44.8k), so neither is a tuning accident.
  At 25 the detector raises false alarms; at 400 it starts to miss partial drifts.

## Reproduction notes

- The paper divides each network step by the played action's probability. Implemented
  literally this reaches 55.5% after 1M stationary rounds; without the division, 77.6%.
  The large exploration steps saturate the networks ([results/saturation.md](results/saturation.md)).
  The unweighted update is the default (`importance_weighted=False`).
  The first author's 2020 PyTorch reimplementation (github.com/TheAmazingElys/NeuralBandit,
  base algorithm only) also uses a plain squared-error update with no division.
- Each action's EXP3 credits its drawn model with the played reward (`credit="all"`).
- Bin edges are quantiles of the full dataset; every unit has a bias.
- R3 swaps classes 1 and 2 (0-indexed), 55% of rows, every 300k rounds.
- Page-Hinkley slack 0.02, threshold 50, chosen before any run; the sweep came after. LinUCB alpha 1, not tuned.
- Standard deviations are sample standard deviations (n - 1) across seeds.

## Layout

```
nbpp/
  algorithms/     policies behind one act/update interface
  models/         batched committee of one-hidden-layer networks
  nonstationary/  exp3, discounted exp3, page-hinkley
  evaluation/     streams, run loop, metrics
configs/          one yaml per run
scripts/          run.py (one config), run_matrix.py, run_extra.py, make_figures.py, saturation.py
results/          one csv row per run, sampled accuracy curves, the tables as markdown
tests/            harness tests, no download needed
paper/            acm sigconf source
docs/             notes on the original paper
```

## Run

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -q
.venv/bin/python scripts/run.py configs/smoke.yaml        # seconds, synthetic data
.venv/bin/python scripts/run.py configs/r0_uniform.yaml   # downloads covertype to data/
.venv/bin/python scripts/make_figures.py                 # tables + figures from the tracked results/, seconds
```

To redo the runs from scratch (340 runs of 1 to 1.5 million rounds, several hours on 8
cores), in this order:

```bash
.venv/bin/python scripts/run_matrix.py 8                 # the base matrix, seeds 0-2 (rewrites results/summary.csv)
.venv/bin/python scripts/run_extra.py seeds 8            # seeds 3 and 4 for every row
.venv/bin/python scripts/run_extra.py repro 8            # neuralbandit2 on every stream
.venv/bin/python scripts/run_extra.py single 8           # the best single network on every stream
.venv/bin/python scripts/run_extra.py nb1 8              # neuralbandit1, one run per setting
.venv/bin/python scripts/run_extra.py sweep 8            # detector threshold sweep
.venv/bin/python scripts/run_extra.py ablate 8           # the two halves of the reset, one at a time
.venv/bin/python scripts/saturation.py                   # why the literal 1/P update fails
.venv/bin/python scripts/make_figures.py
```

`run_extra.py` skips runs that are already in its csv, so delete the csv (or its rows) to
redo them.

Every stream is seeded on its own, so two policies run with the same regime and seed see
the same contexts, drift times and reward noise.

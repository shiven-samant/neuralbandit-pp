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

## Status

| piece | state |
|---|---|
| policy interface, run loop | done |
| streams r0 (paper), r1 (noisy), r2 (gradual), r3 (partial) | done, tested on synthetic data |
| metrics (post-drift regret area, adaptation time, cumulative regret) | done |
| nb3 reproduction (stationary 77.6%, paper 73%) | done |
| linucb baseline (72.0%, paper 72%) | done |
| forgetting: discounted exp3, page-hinkley reset | done |
| results matrix: 7 variants x 3 streams x 3 seeds (57 runs) | done, `results/summary.csv` |
| paper | first full draft, `paper/main.tex` |
| nb2 reproduction (stationary 78.3%, paper 76%), all 5 streams, 5 seeds | done, 25 runs, `scripts/run_extra.py repro` |
| nb1, one run per committee setting (stationary 69.2% to 79.4%) | done, 45 runs, `results/nb1.csv` |
| cts, banditron | not done (cut) |
| replay, ensemble exploration, single modern network, embedding contexts | not done (cut) |
| regimes r1 (noisy) and r2 (gradual) | done, 36 more runs (93 total) |
| seeds 3 and 4 for every row (5 seeds total) | done, 62 more runs, `scripts/run_extra.py seeds` |
| page-hinkley threshold sweep (25 to 400) | done, 60 runs, `results/sweep.csv` |

## Results

Mean over 5 seeds; full table in [results/table.md](results/table.md).

| policy | stationary acc % | r0 regret area (k) | r0 adaptation (k rounds) | r3 regret area (k) | r3 adaptation (k rounds) |
|---|---|---|---|---|---|
| linucb | 72.0 | 85.9 | 428.3 | 58.7 | 177.2 |
| nb2 | 78.3 | 45.8 | 257.1 | 30.0 | 60.5 |
| nb3 | 77.6 | 39.3 | 241.5 | 28.4 | 85.1 |
| nb3 + discount .9999 | 75.0 | 34.3 | 151.4 | 28.8 | 42.5 |
| nb3 + reset | 77.6 | 32.8 | 173.1 | 27.6 | 47.8 |
| nb3 + discount .999 + reset | 73.7 | 35.8 | 188.5 | 32.5 | 72.9 |

On r1 (10% reward noise) the reset makes no difference (regret area 34.0k vs 34.2k). On r2
(drift phased in over 100k rounds) it fires 6.6 times per run for 2 drifts and is slightly
worse (46.3k vs 44.9k, in all 5 seeds). Forgetting helps only when the drift is abrupt and
rewards are noise-free.

NeuralBandit2 against NeuralBandit3: the paper's two orderings reproduce with smaller gaps.
nb2 is ahead on the stationary stream (78.3% vs 77.6%, all 5 seeds; paper 76% vs 73%) and
nb3 is more robust to drift (r0 regret area 39.3k vs 45.8k, 4 of 5 seeds). NeuralBandit1
alone ([results/table_nb1.md](results/table_nb1.md), 3 seeds) ranges from 69.2% to 79.4%
across the 15 settings; the best single network beats both committees by 1 to 2 points.

Threshold sweep ([results/table_sweep.md](results/table_sweep.md), 3 seeds): with the
Page-Hinkley threshold at 25, 50, 100, 200 and 400 the r0 gain is the same (32.8k to 33.3k
vs 38.4k) and the r2 loss stays (45.9k to 47.0k vs 44.8k), so neither is a tuning accident.
At 25 the detector raises false alarms; at 400 it starts to miss partial drifts.

## Reproduction notes

- The paper divides each network step by the played action's probability. Implemented
  literally this reaches 55.5% after 1M stationary rounds; without the division, 77.6%.
  The unweighted update is the default (`importance_weighted=False`).
  The first author's 2020 PyTorch reimplementation (github.com/rallesiardo/NeuralBandit,
  base algorithm only) also uses a plain squared-error update with no division.
- Each action's EXP3 credits its drawn model with the played reward (`credit="all"`).
- Bin edges are quantiles of the full dataset; every unit has a bias.
- R3 swaps classes 1 and 2 (0-indexed), 55% of rows, every 300k rounds.
- Page-Hinkley slack 0.02, threshold 50, chosen before any run; the sweep came after. LinUCB alpha 1, not tuned.

## Layout

```
nbpp/
  algorithms/     policies behind one act/update interface
  models/         batched committee of one-hidden-layer networks
  exploration/    empty (ensemble exploration was cut)
  nonstationary/  exp3, discounted exp3, page-hinkley
  llm/            empty (embedding contexts were cut)
  evaluation/     streams, run loop, metrics
configs/          one yaml per run / table row
scripts/          run.py (one config), run_matrix.py, run_extra.py, make_figures.py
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
.venv/bin/python scripts/run_matrix.py 8                 # the 57-run matrix, about 40 min on 8 cores
.venv/bin/python scripts/run_extra.py seeds 8            # seeds 3 and 4 for every row
.venv/bin/python scripts/run_extra.py sweep 8            # detector threshold sweep
.venv/bin/python scripts/run_extra.py repro 8            # neuralbandit2 on every stream
.venv/bin/python scripts/run_extra.py nb1 8              # neuralbandit1, one run per setting
.venv/bin/python scripts/make_figures.py                 # tables + figures from results/
```

Every stream is seeded on its own, so two policies run with the same regime and seed see
the same contexts, drift times and reward noise.

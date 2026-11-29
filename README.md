# neuralbandit-pp

Drift-aware forgetting for a committee of neural contextual bandits. Final project for
COMS 4726 (Deep Learning for Data Science, Columbia, fall 2026), extending
NeuralBandit (Allesiardo, Féraud and Bouneffouf, 2014, [arXiv:1409.8191](https://arxiv.org/abs/1409.8191)).

**Thesis.** After a concept drift the original committee needs 75,000 to 350,000 rounds to
recover, because neither the EXP3 weights nor the networks forget. This project adds
forgetting on purpose (discounted EXP3, change-point resets, short replay) and measures,
at equal compute, how much of the recovery comes from forgetting and how much from
uncertainty-driven exploration.

The hypotheses, results and limitations are in the paper ([paper/main.tex](paper/main.tex)); notes on the original paper are in [docs/paper-notes.md](docs/paper-notes.md).

## Status

| piece | state |
|---|---|
| policy interface, run loop | done |
| streams r0 (paper), r1 (noisy), r2 (gradual), r3 (partial) | done, tested on synthetic data |
| metrics (post-drift regret area, adaptation time, cumulative regret) | done |
| nb3 reproduction (stationary 77.7%, paper 73%) | done |
| linucb baseline (72.0%, paper 72%) | done |
| forgetting: discounted exp3, page-hinkley reset | done |
| results matrix: 7 variants x 3 streams x 3 seeds (57 runs) | done, `results/summary.csv` |
| paper | first full draft, `paper/main.tex` |
| nb1 / nb2, cts, banditron | not done (cut) |
| replay, ensemble exploration, single modern network, embedding contexts | not done (cut) |
| regimes r1 (noisy) and r2 (gradual) | done, 36 more runs (93 total) |

## Results

Mean over 3 seeds; full table in [results/table.md](results/table.md).

| policy | stationary acc % | r0 regret area (k) | r0 adaptation (k rounds) | r3 regret area (k) | r3 adaptation (k rounds) |
|---|---|---|---|---|---|
| linucb | 72.0 | 86.2 | 419.6 | 58.2 | 170.0 |
| nb3 | 77.7 | 38.4 | 263.7 | 28.2 | 87.0 |
| nb3 + discount .9999 | 74.8 | 34.3 | 149.3 | 29.0 | 43.2 |
| nb3 + reset | 77.7 | 32.8 | 178.7 | 27.5 | 46.0 |
| nb3 + discount .999 + reset | 73.8 | 35.8 | 183.6 | 32.6 | 72.1 |

On r1 (10% reward noise) the reset makes no difference (regret area 33.8k vs 33.9k). On r2
(drift phased in over 100k rounds) it fires 6.7 times per run for 2 drifts and is slightly
worse (46.2k vs 44.8k). Forgetting helps only when the drift is abrupt and rewards are noise-free.

## Reproduction notes

- The paper divides each network step by the played action's probability. Implemented
  literally this reaches 58.1% after 1M stationary rounds; without the division, 77.7%.
  The unweighted update is the default (`importance_weighted=False`).
  The first author's 2020 PyTorch reimplementation (github.com/rallesiardo/NeuralBandit,
  base algorithm only) also uses a plain squared-error update with no division.
- Each action's EXP3 credits its drawn model with the played reward (`credit="all"`).
- Bin edges are quantiles of the full dataset; every unit has a bias.
- R3 swaps classes 1 and 2 (0-indexed), 55% of rows, every 300k rounds.
- Page-Hinkley slack 0.02, threshold 50, not tuned. LinUCB alpha 1, not tuned.

## Layout

```
nbpp/
  algorithms/     policies behind one act/update interface
  models/         network bodies (mlp, batched committee)
  exploration/    epsilon-greedy, ensemble thompson
  nonstationary/  exp3, discounted exp3, page-hinkley, replay
  llm/            row-to-sentence serialization, cached embeddings
  evaluation/     streams, run loop, metrics, plots
configs/          one yaml per run / table row
scripts/          run.py (one config), later run_matrix and make_figures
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
.venv/bin/python scripts/make_figures.py                 # table + figures from results/
```

Every stream is seeded on its own, so two policies run with the same regime and seed see
the same contexts, drift times and reward noise.

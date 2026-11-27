# neuralbandit-pp

Drift-aware forgetting for a committee of neural contextual bandits. Final project for
COMS 4726 (Deep Learning for Data Science, Columbia, fall 2026), extending
NeuralBandit (Allesiardo, Féraud and Bouneffouf, 2014, [arXiv:1409.8191](https://arxiv.org/abs/1409.8191)).

**Thesis.** After a concept drift the original committee needs 75,000 to 350,000 rounds to
recover, because neither the EXP3 weights nor the networks forget. This project adds
forgetting on purpose (discounted EXP3, change-point resets, short replay) and measures,
at equal compute, how much of the recovery comes from forgetting and how much from
uncertainty-driven exploration.

The full plan, hypotheses and ablation table are in [docs/brief.md](docs/brief.md).

## Status

| piece | state |
|---|---|
| policy interface, run loop | done |
| streams r0 (paper), r1 (noisy), r2 (gradual), r3 (partial) | done, tested on synthetic data |
| metrics (post-drift regret area, adaptation time, cumulative regret) | done |
| nb1 / nb2 / nb3 reproduction | not started |
| linucb, cts, banditron baselines | not started |
| forgetting switches (discount, reset, replay) | not started |
| ensemble exploration, single modern network | not started |
| embedding contexts | not started |
| paper | skeleton only |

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
docs/             project brief and notes on the original paper
```

## Run

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -q
.venv/bin/python scripts/run.py configs/smoke.yaml        # seconds, synthetic data
.venv/bin/python scripts/run.py configs/r0_uniform.yaml   # downloads covertype to data/
```

Every stream is seeded on its own, so two policies run with the same regime and seed see
the same contexts, drift times and reward noise.

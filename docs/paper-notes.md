# notes on the original neuralbandit paper

notes on allesiardo, féraud, bouneffouf, "a neural networks committee for the contextual bandit problem", iconip 2014 (arxiv 1409.8191), the paper this project reproduces and extends.

this file: (1) the paper in plain english, with context; (2) the paper in technical detail, for the reproduction; (3) the gaps.

---

## 1. the paper in plain english

### the problem it solves

imagine you run the ad slot on a web page. every time someone loads the page you learn a little about them (where they are, what they clicked before, what device they use). you have to pick one ad out of several to show. you then find out one thing only: whether they clicked the ad you showed. you never learn whether they would have clicked a different one.

that is a **contextual bandit** problem. the three words:

- **bandit**: a slot-machine metaphor. several arms (actions), each paying out at an unknown rate; you pull one at a time and want the most money over the long run. the trap is that you only learn about arms you pull, so you have to spend some pulls *exploring* arms that look worse in case they are actually better, and the rest *exploiting* the arm you currently believe is best.
- **contextual**: before each pull you see side information (the "context": the user profile). the best arm may depend on it. a sports ad is right for one visitor, wrong for another.
- **online**: you learn while serving. there is no training set collected in advance; the data arrives one visitor at a time and you must act on each one.

the score that matters is **regret**: how much reward you lost compared with a hypothetical oracle that always picked the best action for each visitor. lower is better; the goal is regret that grows as slowly as possible as visitors keep arriving.

### what people did before, and why it wasn't enough

by 2014 the standard contextual bandit methods (linucb, contextual thompson sampling) assumed that reward is a **linear** function of the context: each action gets a weight vector, and predicted reward is a dot product. that is simple, fast, and comes with mathematical guarantees on regret. two problems. first, the real world is not linear: whether someone clicks depends on interactions between features that a line can't capture. second, those guarantees assume the world is **stationary**: the relationship between who the visitor is and what they click never changes. in advertising it changes constantly (a new ad changes everyone's behaviour; a page's content changes; fashions move). methods built on the stationary assumption keep trusting a model of a world that no longer exists.

### what the paper does

three ideas, stacked.

**idea 1: replace the line with a small neural network (neuralbandit1).** one small network per action. each takes the context and predicts how likely a reward is for that action. the algorithm picks the action with the highest prediction most of the time, and a random action a small fraction γ of the time (that is the exploration). when the reward comes back, only the chosen action's network is updated, by ordinary gradient descent on the error. because the network keeps learning forever at a constant rate, it can track a changing world: if the landscape shifts, gradient descent just keeps walking toward the new low point. there is one subtle fix: because you update only the action you chose, and you choose some actions more than others, the naive update would be biased toward popular actions. the paper divides each update by the probability of having chosen that action, which makes the expected update identical to what you'd get with full information (their theorem 1, a two-line proof).

**idea 2: don't guess the network's settings; let a second bandit choose them (neuralbandit2).** a neural network has knobs: how many hidden neurons, how big a learning step, the random initial weights. offline you'd tune these on a validation set. online there is no validation set, so the paper runs many copies of neuralbandit1 with different settings in parallel ("a committee" of models) and treats *choosing which copy to trust this round* as another bandit problem, solved with exp3, an algorithm designed for adversarial, changing environments. models that have been giving good rewards get picked more; if the world changes and a different setting becomes better, the weights shift.

**idea 3: let each action have its own favourite settings (neuralbandit3).** neuralbandit2 assumes one setting is best for all actions. neuralbandit3 runs one exp3 per action, so action 1 might be scored by a big network and action 2 by a small one. more flexible, slower to settle, but more robust: if one network gets stuck in a bad place, only that action suffers.

### how they tested it

they took a public dataset of 581,000 forest plots, each described by 54 measurements and labelled with one of 7 tree types (uci "forest cover type"). they turned it into a bandit game: the context is the plot's description (recoded into 94 yes/no features), the 7 tree types are the 7 actions, and the reward is 1 if the chosen action equals the true type, else 0. the stream loops through the data forever. to simulate a changing world, every 500,000 rounds they relabel: type 1 becomes 2, 2 becomes 3, …, 7 becomes 1, so a model that had learned the old mapping is suddenly wrong about everything.

the committee contained 15 models: hidden-layer sizes {1, 5, 25, 50, 100} × learning rates {0.01, 0.1, 1}. exploration γ = 0.005, model-exploration γ_model = 0.1. ten runs averaged, each from a random starting point in the data.

### what they found

on the stationary stream (no relabelling), measured by accuracy over the last 100,000 rounds: banditron (the older perceptron-per-action method) 57%; linucb 72%; contextual thompson sampling 73%; neuralbandit3 73%; neuralbandit2 76%, the best, and fastest to converge. an offline classifier that sees all the labels reaches 93%, which is the reference for computing regret.

on the non-stationary stream, the linear methods win until the first relabelling and then fall apart because they can't unlearn. banditron recovers almost instantly (it is a crude model that forgets fast). the neuralbandit committees recover too, taking between 75,000 and 350,000 rounds to settle after each drift in the worst case, and end up with lower regret than everything else. neuralbandit3 is more robust to drift than neuralbandit2, for the reason above: a single stuck network can't poison the whole committee.

### the honest caveats, in the authors' own words

the price of leaving linearity behind is the **loss of the regret bound**: "they are freed from the constraint of linearity at the expense of the bound on the regret, the cost function being not convex." there is also only one dataset, one drift pattern, and one figure.

### why this paper, now

the instructor's framing (s01 slides 47, 52): 2014 networks were one hidden layer of sigmoids trained by plain sgd. since then: adam, normalization, dropout, residual nets, attention, transformers, self-supervised representations, llm embeddings, parameter-efficient fine-tuning, and a whole literature on neural bandits (neuralucb 2020, neural thompson sampling 2021) that gives deep models back their regret guarantees. the project is to take any of that and show, with experiments, that it makes neuralbandit better on some axis the course cares about: regret, adaptation speed after drift, sample efficiency, cost.

---

## 2. the paper in technical detail (for the reproduction)

### setting (definitions 1–2)

round t: context x_t ∈ X revealed; player picks arm k_t ∈ [K]; reward y_{t,k_t} ∈ {0,1} revealed, nothing else. contexts and rewards may be stochastic or adversarial (no stationarity assumption). cumulated regret R(A) = Σ_t [ y_{t,h*_t(x_t)} − y_{t,h_t(x_t)} ], oracle h*_t = argmax over hypotheses at round t. in the experiments the "oracle" is an offline classifier at 93%.

### neuralbandit1 (algorithm 1)

- one mlp per action, one hidden layer of C sigmoid units, sigmoid output, quadratic loss, backprop. N = dim(X)·C + C weights per network; all K networks stacked in W_t (K × N).
- exploration: P_t(k) = (1 − γ)·1[k = k̂_t] + γ/K, with k̂_t = argmax_k N^k_t(x_t). γ ∈ [0, 0.5], constant.
- importance-weighted update: Δ̃^{n,k}_t = λ·x̂^{n,k}_t·δ^{n,k}_t·1[k̃_t = k] / P_t(k); W_{t+1} = W_t + Δ̃_t. theorem 1: E[Δ̃] = Δ (the full-information update). init W_1 ∈ (−0.5, 0.5).
- note: in the algorithm box the indicator reads 1[k_t = k] with k_t the *played* arm k̃_t; only the played arm's network moves.

### model selection (section 4)

- a "model" = one hyperparameter setting (hidden size, λ, init seed). train all M in parallel; pick with exp3.
- exp3 (eq. 2–3): P_model_t(m) = (1 − γ_model)·w^m_t / Σ_i w^i_t + γ_model/M; w^i_{t+1} = w^i_t · exp( γ_model · 1[i = m] · y_{t,m} / (P_model_t(i) · M) ). weights start at 1.
- **neuralbandit2 (algorithm 2):** M neuralbandit1 instances; each round draw model m_t from exp3, let it choose the action, reveal the reward, update *every model's* network for the played action (eq. 1), update exp3 weights.
- **neuralbandit3 (algorithm 3):** K exp3 instances, one per action. each round, for each action k draw a model m^k_t, score s^k_t = N^{m^k_t, k}_t(x_t), pick k̂_t = argmax, explore with γ as in nb1, update all networks for the played action, update all K exp3 weight vectors.
- nb2 should find a globally best model faster (one exp3); nb3 can mix models per action and is robust to a single network stuck in a bad local minimum.

### experiments (section 5)

- data: uci forest cover type, 581,012 rows, shuffled, played in a loop. continuous features recoded into 5 equal-frequency binary bins each; categoricals one-hot; **94 binary context features**; **7 actions** = the classes; reward = 1[correct class].
- committee: hidden sizes {1, 5, 25, 50, 100} × λ ∈ {0.01, 0.1, 1} = 15 models. γ = 0.005, γ_model = 0.1. 10 runs, random start offsets, curves averaged.
- non-stationarity: circular class permutation (1→2, …, 7→1) every 500,000 rounds.
- baselines: banditron, linucb, cts; offline reference 93%.
- results (last 100k rounds, stationary): banditron 57%, linucb 72%, cts 73%, nb3 73%, nb2 76% (fastest convergence, lowest regret). non-stationary: linucb/cts collapse after the first drift; banditron re-converges "near instantly"; nb2/nb3 need 75k–350k rounds per drift but reach the lowest regret; nb3 more robust than nb2.
- figure 1 is the only result artifact; no tables of numbers beyond those above.

### things the paper leaves unspecified (decide them, document them)

bias handling in the mlp, the exact recoding bins, the offline classifier used for the 93% reference, whether exp3 rewards are the raw 0/1, random-seed handling per model, how "stabilize" was measured for adaptation time, wall-clock cost. the reproduction should pin each of these and report sensitivity.

---

## 3. gaps (what i'd flag as a reviewer)

1. **exploration is blind.** ε-greedy with a fixed γ = 0.005 explores uniformly, ignoring how uncertain each network is. the modern neural-bandit literature (neuralucb, neural thompson sampling, bootstrapped/ensemble posteriors, mc dropout) explores where uncertainty is high. this is the most direct, best-studied gap.
2. **adaptation is slow.** 75k–350k rounds to recover from a drift is a lot; banditron recovers "near instantly". the committee's exp3 weights carry long memory, and the networks themselves keep stale knowledge. sliding windows, discounting, change-point detection, or an explicit reset/forget mechanism are untested.
3. **the committee is a hyperparameter grid, not an ensemble.** all 15 × 7 = 105 networks are updated every round and only one is trusted at a time. the same compute could buy an ensemble that averages (lower variance) and whose disagreement measures uncertainty (gap 1). nb3's "one network stuck in a bad local minimum" problem is a symptom.
4. **2014 optimization.** one sigmoid hidden layer, quadratic loss on a 0/1 target, plain sgd, no normalization, no momentum/adam, hand-picked λ grid. the course's week 3 (adam, schedules, batchnorm, dropout, weight decay) is exactly the toolbox the paper predates. cheap to test; the risk is that it is "only" engineering.
5. **one dataset, one drift.** covertype-as-bandit with a circular label swap is a single, abrupt, total drift. gradual drift, partial drift (one action changes), and real reward data (e.g. yahoo r6 news, or an llm-tool-routing log) are untested.
6. **no regret bound.** explicitly conceded. a project can't fix this fully, but it can inherit a bound by adopting neuralucb/nts-style exploration, or at least report empirical regret rates.
7. **context is hand-binarized.** 94 one-hot bins from 54 raw features throws away the continuous structure; learned or pretrained representations (autoencoder, contrastive, or an llm embedding for text contexts) are the course's tracks 3 and 6.
8. **evaluation is a classification proxy.** reward = correct label hides the real bandit difficulty (rewards are deterministic given context). adding reward noise, or using a dataset where rewards are genuinely stochastic, makes the comparison honest.
9. **reproducibility.** one averaged curve, no error bars, no code. a careful reproduction with seeds, confidence bands, and the unspecified choices documented is itself a contribution the instructor asked for.

---

## sources
- allesiardo, féraud, bouneffouf, "a neural networks committee for the contextual bandit problem", iconip 2014, pp. 374–381; arxiv 1409.8191 (text extracted 2026-10-05).
- referenced follow-ups, not yet read in full: zhou, li, gu 2020 "neural contextual bandits with ucb-based exploration" (neuralucb); zhang et al. 2021 "neural thompson sampling"; riquelme, tucker, snoek 2018 "deep bayesian bandits showdown"; osband et al. 2016 "deep exploration via bootstrapped dqn"; besbes, gur, zeevi 2014 (non-stationary bandits); page-hinkley / adwin change detection.

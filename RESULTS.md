# SL2D Experiments: Full Report

*Theory, methods, experiments, results, and interpretations. This document is the authoritative write-up — everything you need to understand what was tested, how, and what we found. Read [README.md](README.md) first if you only need a quick intro and setup instructions, or [CODEBASE.md](CODEBASE.md) if you want a dev-level tour of the source tree.*

---

## 1. What This Repo Validates

The paper *Sequential Learning to Defer* (SL2D) extends classical Learning-to-Defer (L2D) from one-step classification to sequential decision-making. Its core claims are:

1. **Myopic suboptimality (Proposition 4.1).** A deferral policy that optimizes each step locally can be Ω(H)-suboptimal relative to the sequential optimum, where H is the horizon.
2. **Deferral advantage (§4.2).** The correct object to threshold at each state is `A_defer(s) = V_defer(s) − V(s)`, where `V_defer` is a "forced-deferral" value function satisfying a Bellman recursion.
3. **AC-DVH algorithm (§6).** A learned deferral critic `V_defer_ψ`, trained by temporal difference, can recover the Bayes-optimal deferral policy.

We verify these claims in a fully controlled tabular setting where the ground truth is computable by dynamic programming. **We do not use LLMs, GPUs, or any RL benchmark.** Everything is NumPy over small MDPs.

**Headline finding.** On 43 gridworld environments and on the paper's Appendix A chain MDP:

- Our tabular AC-DVH (policy-iteration variant) **captures 86% of the true finite-horizon optimum** and strictly outperforms analytical single-step L2D (myopic deferral) on **43/43** gridworlds. Myopic deferral is worse than never deferring on all 43.
- The paper's simultaneous-update variant **does not reliably converge**; our policy-iteration variant strictly outperforms it on 35/43 environments (Exp 4) and on **28/28** held-out test environments with independently tuned hyperparameters (Exp 7, Wilcoxon p < 10⁻⁸).
- The empirical myopic-vs-optimal gap grows *exactly* linearly in H on the chain MDP: slope 0.4 for c=0.2, R² = 1.0 (Exp 3), matching the (1−c)/2 prediction of Proposition 4.1.

We do not claim the paper's LLM-scale results are or aren't reproducible — that remains future work. Our scope is the paper's Appendix A construction and a controlled stochastic gridworld distribution, with tabular value functions.

---

## 2. Background and Theory

### 2.1 Classical Learning-to-Defer (Single-Step)

In standard L2D, a classifier receives input `x`, picks a label `ŷ`, and optionally defers to a human expert at cost `c`. Let `l_ag(x)` be the classifier's expected loss on `x` and `l_hum(x)` the expert's. The **Bayes-optimal single-step deferral rule** is:

> Defer at `x` iff `E[l_ag(x)] > E[l_hum(x)] + c`.

Trained L2D surrogates (e.g., Mozannar–Sontag) converge to this rule as sample size grows, because per-input expected losses are finite-dimensional quantities learnable at rate O(1/n). Throughout this repo we use the analytical version of this rule as the **myopic baseline**; it represents the asymptotic performance of trained single-step L2D in tabular settings.

### 2.2 The Sequential Setting

An SL2D problem lives on an MDP augmented with a deferral option. At each time step `t` and state `s`:

1. A deferral policy `π_defer(s) ∈ {0, 1}` decides whether to act (0) or hand off to the expert (1).
2. If acting, a fixed task policy `π_task(s)` selects an action `a_task`, the environment transitions via `P(· | s, a_task)`, and the agent pays per-step loss `l_ag(s, a_task, t)`.
3. If deferring, a fixed expert policy `π_exp(s)` selects `a_exp`, the environment transitions via `P(· | s, a_exp)`, the agent pays `l_hum(s, a_exp, t) + c` (interruption cost `c` is added on every deferral).
4. The episode continues until a terminal state or horizon `H`.

The **system loss** is the expected total cost under this mixed policy:

```
J(π_task, π_defer, π_exp) = E[ Σ_t cost_t ]
```

where `cost_t` is whichever branch fired at step t. All the experiments below fix `π_task` and `π_exp` and only learn `π_defer`.

### 2.3 Value Functions and the Deferral Advantage

For a fixed joint policy, define:

```
V(s)       = expected total cost from s under (π_task, π_defer, π_exp)
V_defer(s) = expected total cost if forced to defer at s, then joint policy from s' on
```

The Bellman equation for V mixes the two branches according to `π_defer(s)`:

```
V(s) = (1 − π_defer(s)) · [l_ag(s, a_task) + E_{s'}[V(s')]]
     +      π_defer(s)  · [l_hum(s, a_exp) + c + E_{s'|a_exp}[V(s')]]
```

V_defer forces the defer branch at `s` but then lets the joint policy continue from the resulting state:

```
V_defer(s) = l_hum(s, a_exp) + c + E_{s' ~ P(· | s, a_exp)}[V(s')]
```

Note the **pure V bootstrap**: after the forced deferral, the expert acts and we land in `s'`; from there the joint (π_task, π_defer) policy is followed, which is already captured by `V(s')`. There is no recursive `V_defer(s')` on the RHS. The paper's Equation (7) as printed suggests a mixture bootstrap `(1 − π_defer(s')) V(s') + π_defer(s') V_defer(s')`, which double-counts the defer branch at `s'`; correcting this is one of the three implementation fixes listed in §4.

The **deferral advantage** is:

```
A_defer(s) = V_defer(s) − V(s)
```

and the policy improvement step is simply:

> `π_defer(s) = 1`  iff  `A_defer(s) < 0`   (i.e., forced deferral is cheaper than continuing under the current policy)

### 2.4 Why Myopic Fails: Proposition 4.1

The myopic rule is:

```
π_myopic(s) = 1  iff  E[l_ag(s, a_task)] > E[l_hum(s, a_exp)] + c
```

It compares *per-step* losses, ignoring future state value. The paper's Appendix A constructs a chain MDP where this fails catastrophically:

- States: a linear sequence of `K = ⌊H/2⌋` two-step "traps", each with a step 0 and a step 1, then a terminal.
- Per-step loss `l_ag(s, a) = 0` everywhere. The expert also has `l_hum = 0`.
- **Transition-level catastrophe:** acting at step 1 of a trap incurs a transition cost of 1.0 (not visible to the per-state myopic rule).
- Deferring at any state costs `c` and avoids the catastrophe.

Because `l_ag = 0` per state, the myopic rule never defers, and the agent pays `K · 1 = ⌊H/2⌋` in catastrophes. The optimal stationary policy defers at step 0 (or step 1) of each trap, paying `K · c` total. The gap is exactly:

```
J_myopic − J_optimal = ⌊H/2⌋ · (1 − c)
```

which is Ω(H). Proposition 4.1 generalizes this: any MDP with a "delayed catastrophe" structure can be Ω(H)-suboptimal under myopic deferral.

### 2.5 AC-DVH: Actor-Critic with a Deferral Value Head

The paper trains both `V` and `V_defer` by temporal difference, using a hard greedy `π_defer = 1[A_defer < 0]` (or a soft sigmoid with temperature annealing). We implement **two variants**:

**Policy iteration with inner-loop TD (our primary variant).**

```
initialize π_defer ← 0  (never defer)
for outer in 1..N_outer:
    V, V_defer ← TD evaluation of (π_task, π_defer, π_exp) with pi_defer FROZEN
    π_defer_new ← 1[V_defer < V]
    if π_defer_new == π_defer: stop
    π_defer ← π_defer_new
```

Inside the inner loop, `V` updates on every visited step using one-step TD on the actually-taken action, and `V_defer` updates at every visited state using expected-SARSA with the expert's action (not the taken action), with the pure-V bootstrap. Exploring starts and ε-random deferral ensure coverage.

**Simultaneous-update (paper's Algorithm 1).** Every step: compute `π_defer(s) = σ(−A_defer(s)/τ)` from the current estimates, sample a deferral decision, execute, update V and V_defer. Anneal τ from 1.0 to 0.05 linearly. No outer loop — V, V_defer, and the policy all drift together.

The simultaneous variant is the paper's but we found it converges unreliably on a distribution of environments (see Exp 4). Our policy-iteration variant is the recommended implementation.

---

## 3. Environments

Both environments implement a shared `DeferredActionMDP` interface (`sl2d/envs/__init__.py`): states, actions, `transition(s, a)`, `agent_loss(s, a, t)`, `human_loss(s, a, t)`, `is_terminal(s)`, `reset(rng)`. The DP solver and AC-DVH loop work for any subclass.

### 3.1 ChainMDP (Appendix A construction)

Implemented in `sl2d/envs/chain_mdp.py`. Parameters: `horizon H`, interruption cost `c`. States: `⌊H/2⌋` two-step traps plus a terminal. Transitions: deterministic, each state → state+1. The agent pays 1.0 when *transitioning away from* a step-1 state (catastrophe), zero otherwise. The myopic rule sees `l_ag = 0` at every state and never defers. The optimal stationary defer rule defers at step 1 of each trap. Closed-form gap: `⌊H/2⌋ · (1 − c)`.

Used in Experiments 1 and 3. This is the paper's own construction.

### 3.2 GridWorld (ours)

Implemented in `sl2d/envs/gridworld.py`. An 8×8 grid with a start at `(0,0)`, goal at `(7,7)`, and `n_lava` lava cells placed on the greedy diagonal. Actions: N, S, E, W. With probability `slip_prob = 0.1`, the executed action is replaced by a uniformly random perpendicular action (slip). Per-step penalty: `0.02`. Stepping into lava terminates with cost 1.0. Reaching goal terminates with cost 0. Horizon H = 20.

- **Task policy (fixed).** `GreedyTaskPolicy`: move toward the goal by Manhattan distance, ignoring lava. This is a dangerous policy — it walks straight through lava if given the chance.
- **Expert policy (fixed).** `ShortestPathExpert`: BFS shortest path on the lava-free subgraph. This is a safe policy — it routes around lava.
- **Sequential structure.** Lava is placed so the greedy task policy steps *into* lava within 2–3 moves for several start-adjacent states. The expert takes a longer safe route. An effective deferral policy needs to defer several steps ahead of contact with lava.

Gridworld layouts are generated with an `env_seed` parameter; each experiment sweeps over multiple seeds to build a distribution of environments.

Used in Experiments 2, 4, 6–9.

---

## 4. Implementation Choices and Corrections to the Paper

### 4.1 V_defer bootstrap is pure V, not mixture

Equation (7) in the paper suggests:

```
V_defer(s) = l_hum(s) + c + E_{s'}[(1 − π_defer(s')) V(s') + π_defer(s') V_defer(s')]
```

This mixture form double-counts the defer branch at `s'`: after the forced deferral at `s`, the joint (π_task, π_defer) policy takes over from `s'`, and `V(s')` already captures all future deferral decisions. The correct form is:

```
V_defer(s) = l_hum(s) + c + E_{s'|π_exp}[V(s')]
```

With pure-V bootstrap, `solve_V_defer` becomes a single pass (no recursion) given `V`. See `sl2d/dp.py`.

### 4.2 AC-DVH as policy iteration, not simultaneous update

Algorithm 1 in the paper updates `V`, `V_defer`, and `π_defer` every step. We found this converges unreliably on the gridworld distribution (see Exp 4: 0/43 wins vs PI, mean gap +0.24 of loss). Switching to an **outer loop over `π_defer` with inner TD evaluation** (the policy-iteration structure in §2.5) fixes this: the inner TD targets are consistent because `π_defer` is frozen while `V` and `V_defer` are learned.

### 4.3 Sign in Equation 8 (surrogate loss)

The correct form for the policy surrogate is `softplus(A_defer(s) · (2 d_t − 1))`, where `d_t` is the sampled deferral decision. Flagged for future policy-gradient extensions; not directly used in our tabular implementation.

### 4.4 Perfect-expert assumption in GridWorld

`human_loss(s, a, t)` in `GridWorld` returns 0 unconditionally, including the 5%/action chance that the expert slips into lava under the stochastic dynamics. This is a **modeling choice**, not a bug: the expert is treated as immune to its own slip outcomes, representing an "ideal human oracle". The choice is internally consistent — learner and oracle both use the same cost model, so PI vs SIM, SL2D vs myopic, and all other relative comparisons are valid. The absolute values of `J_star` on gridworld are slightly optimistic relative to a realistic "imperfect expert" model; differences are ~0.005 per environment. For the ChainMDP there is no slip and this concern does not apply.

### 4.5 Horizon semantics (minor)

The gridworld has a finite horizon H = 20, but `solve_V` (used by `evaluate_J_exact`) runs infinite-horizon value iteration on the absorbing MDP. Because the absorbing MDP terminates quickly under reasonable policies, the two differ by < 0.005 on all 43 test environments (mean 0.002). The non-stationary DP oracle (Exp 8) correctly uses finite-horizon backward induction. The `fraction_captured_nonstat` metric therefore mixes infinite-horizon `J_learned` with finite-horizon `J_star_nonstat`; the empirical impact is ~0.001 on the fraction, well below the ~0.1 differences we discuss. All qualitative conclusions are robust.

---

## 5. Experiments and Results

Results are ordered narratively: theory verification → single-environment sanity → distribution-level analysis → baseline comparison → oracle variants → ablation → held-out tuning.

### 5.1 Experiment 1 — Closed-Form Gap Verification

**Claim tested.** Proposition 4.1: myopic deferral is Ω(H)-suboptimal on the Appendix A chain.

**Method.** Exact DP on the chain MDP. Sweep `H ∈ {2, 4, 8, 16, 32, 64}` and `c ∈ {0.05, 0.2, 0.5}`. For each `(H, c)`, compute `J_optimal` (solve_optimal_deferral) and `J_myopic` (solve_V under the myopic rule). Assert the empirical gap matches `⌊H/2⌋ · (1 − c)` to 1e-9.

**Result.** Match to numerical precision for every `(H, c)`. Gap → 0 as `c → 1`. Gap is exactly 0 when `catastrophe_loss = 0`.

**Status: Pass.** Clean, exact reproduction of the paper's theoretical bound.

**Interpretation.** The chain MDP isolates the *delayed-catastrophe* structure that defeats myopic deferral. This experiment establishes the baseline: the gap is real, analytically computable, and scales with H as predicted.

**Outputs:** `results/exp1/gap_data.json`, `results/exp1/gap_vs_horizon.png`.

---

### 5.2 Experiment 2 — AC-DVH on a Single Gridworld

**Claim tested.** Learned AC-DVH (policy-iteration variant) can recover the DP-optimal deferral policy on a small stochastic MDP.

**Method.** 8×8 gridworld with `c = 0.1`, 8 lava cells, `slip_prob = 0.1`, `H = 20`, layout `env_seed = 8`. Policy iteration with inner-loop TD, 15 outer iterations × 50,000 inner episodes. Exploring starts, ε-random deferral `= 0.2`, `lr = 0.005`. 5 runs with different seeds.

**Result.**

| Metric | Value |
|--------|-------|
| J_learned | 0.5966 |
| J_star (stationary DP oracle) | 0.5969 |
| Gap | 0.05% |
| Policy agreement | 91.9% |
| A_defer R² | 0.81 |
| J_never_defer | 1.2416 |

All 5 seeds converge to the same policy (seed variance ≈ 10⁻⁵ in J_learned).

**Status: Pass.**

**Interpretation.** On a single environment with clean sequential structure, TD-trained AC-DVH essentially matches the DP oracle. The A_defer scatter plot (`results/exp2/advantage_scatter.png`) is the key diagnostic: it visibly tightens toward `y = x` during training.

**Outputs:** `results/exp2/metrics.json`, `results/exp2/learning_curves.png`, `results/exp2/advantage_scatter.png`.

---

### 5.3 Experiment 3 — Horizon Scaling on ChainMDP

**Claim tested.** The empirical gap `J_myopic − J_learned` grows linearly with H, with slope consistent with `(1 − c)/2`.

**Method.** AC-DVH (policy iteration) on chain MDPs with `H ∈ {4, 8, 12, 16, 20, 24}`, `c = 0.2`, 5 seeds per H. 15 outer × 20,000 inner, `lr = 0.01`.

**Result.**

| Metric | Value |
|--------|-------|
| Slope of gap vs H | **0.400** |
| R² | **1.000** |
| Spearman | **1.000** |
| J_SL2D vs J_star | Exact match at every H |

Slope `(1 − 0.2) / 2 = 0.4` matches exactly.

**Status: Pass.** The strongest result in the project: on the paper's own construction, the learner recovers `J_star` to four decimal places at every horizon, and the gap scales exactly linearly.

**Interpretation.** The Ω(H) bound is not just a worst-case theoretical artifact — the learner exhibits the linear scaling in practice on the paper's own example. The perfect R² and Spearman are expected because the chain MDP is deterministic and the learner converges to the exact optimum.

**Outputs:** `results/exp3/gap_data.json`, `results/exp3/horizon_scaling.png`.

---

### 5.4 Experiment 4 — Environment Distribution Sweep

**Question.** How reliably does AC-DVH work across a *distribution* of environments? Does the paper's simultaneous-update algorithm converge?

**Method.** Sweep `c ∈ {0.1, 0.15, 0.2}`, `n_lava ∈ {6, 8, 10}`, 10 layout seeds per configuration = 90 candidate gridworlds. Filter to 43 environments with (a) meaningful sequential structure (`J_never − J_star ≥ 0.1`), (b) oracle defers at ≤ 70% of states, (c) myopic and oracle disagree on ≥ 5 states. Two algorithms compared with fixed hyperparameters (`lr = 0.005`, `ε = 0.2`), 3 seeds each. Total: 258 runs.

#### Finding 1: Policy iteration strictly dominates simultaneous update

Head-to-head per-environment J comparison (tolerance 1e-2, ~1% of typical J):

| | PI strictly better | SIM strictly better | Tie |
|-|-------------------|--------------------|----|
| Count | **35** | **0** | 8 |
| Fraction | 81% | 0% | 19% |

Mean J gap (SIM − PI): **+0.244** (positive ⇒ PI achieves lower loss) with std 0.184 across environments.

#### Finding 2: Stationary PI oracle is itself suboptimal on some environments

On ~15 environments (by >0.1% margin), the TD learner finds a strictly better stationary deferral policy than our DP "oracle's" policy iteration. This is not a bug: stationary policy iteration in finite-horizon MDPs does not have a monotone-improvement guarantee, because `V^π` is computed by backward induction rather than as a Bellman fixed point. Greedy improvement using `V_0` can get stuck at stationary policies that are locally optimal in the single-step-lookahead sense but globally suboptimal over the stationary class. The TD learner's stochastic exploration occasionally escapes such traps.

We resolve this artifact in Exp 8 by computing the true non-stationary finite-horizon optimum as a ceiling.

**Interpretation.** Finding 1 is the primary result: the paper's Algorithm 1 (simultaneous update) does not reliably converge on a distribution of tabular environments; restructuring as outer-loop policy iteration with inner TD evaluation fixes it. Finding 2 is a methodological note about using DP-stationary as a ceiling.

**Outputs:** `results/exp4/per_run_metrics.json`, `results/exp4/summary.json`, `results/exp4/distribution_plot.png`, `results/exp4/pairwise_scatter.png`, `results/exp4/absolute_loss_plot.png`.

---

### 5.5 Experiment 6 — SL2D vs Single-Step L2D (Myopic)

**Claim tested.** SL2D captures sequential deferral structure that single-step L2D cannot.

**Method.** In tabular settings with a fixed task policy, trained single-step L2D (Mozannar–Sontag surrogate) converges to the analytical myopic threshold rule (`defer iff E[l_ag(s)] > E[l_hum(s)] + c`) as sample size grows — per-state expected losses are finite-dimensional and learnable at O(1/n). We therefore use the analytical myopic rule as the single-step L2D baseline, representing its asymptotic performance. Post-processes the per-run metrics from Exp 4.

**Result.**

| | SL2D-PI strictly better | Myopic strictly better | Tie |
|-|------------------------|----------------------|-----|
| Count | **43** | **0** | 0 |

- SL2D-PI strictly better on **43/43 environments (100%)**
- Mean gap `J_myopic − J_PI`: **1.285 ± 0.300**
- **Myopic worse than never deferring on 43/43 environments (100%)**

**Interpretation.** Single-step L2D over-defers on every gridworld in our distribution. At states where per-state expected lava risk exceeds `c`, myopic defers, and the cumulative deferral cost across the trajectory blows past the never-defer baseline (which never pays `c`). This confirms the paper's core motivation: single-step deferral decisions are inadequate in sequential settings. The SL2D formulation with `A_defer` is *necessary*, not just *nicer*, on any MDP with non-trivial sequential structure and `c > 0`.

**Outputs:** `results/exp4/myopic_comparison.json`.

---

### 5.6 Experiment 8 — Non-Stationary DP Oracle

**Question.** How much does restricting to stationary deferral policies cost? Can we eliminate the `fraction_captured > 1.0` artifact from Experiment 4?

**Method.** Implement `solve_optimal_deferral_nonstationary`: backward induction with a time-indexed deferral policy `π_defer[t, s]`. This gives the true finite-horizon optimum, which is always at least as good as the best stationary policy. Post-process all Exp 4 runs against this ceiling.

**Result.** Fraction of non-stationary optimum captured (mean over 43 envs):

| Policy | Fraction captured |
|--------|-------------------|
| SL2D-PI (learned) | **0.859** |
| Oracle (best stationary PI) | 0.720 |
| SL2D-SIM (learned) | 0.296 |
| Myopic L2D | −2.213 |
| Never-defer | 0.000 |

- **Stationarity gap: 28.0% ± 29.3% of available benefit** (max 96.3%).
- `fraction_captured_nonstat > 1.0` violations: **0** (artifact eliminated).

**Interpretation.** Two things at once:

1. **The TD-trained PI variant finds meaningfully better stationary policies than analytical stationary PI** on finite-horizon gridworld MDPs. This confirms and generalizes Exp 4's Finding 2: stochastic search across timesteps escapes fixed points that deterministic stationary PI gets stuck at.
2. **The stationarity restriction leaves 28% of available sequential benefit unrealized on average.** Non-stationary deferral policies (policies that know `t`) would capture substantially more. This is a meaningful critique of the paper's implicit stationary-policy assumption — in finite-horizon settings, the right object is arguably time-indexed.

**Outputs:** `results/exp4/nonstationary_comparison.json`.

---

### 5.7 Experiment 9 — Deferral Critic Ablation

**Question.** Does the separate `V_defer` head provide meaningful value, or can a single critic (V alone with myopic-style lookahead) match full AC-DVH?

**Method.** Single-critic variant computes the deferral advantage directly from V:

```
A_defer(s) = l_hum(s) + c + E_{s'|π_exp}[V(s')] − V(s)
```

Same outer PI loop, same inner TD, same exploration, same hyperparameters. The only difference is the `A_defer` source: single-critic uses the learned `V` on both sides of the advantage; full AC-DVH uses an independently-learned `V_defer` head. 43 environments, 3 seeds each.

**Result.**

| | Full AC-DVH strictly better | Single-critic strictly better | Tie |
|-|----------------------------|------------------------------|-----|
| Count | **25** | 11 | 7 |
| Fraction | 58% | 26% | 16% |

- **Wilcoxon signed-rank p = 0.0012** — the full AC-DVH advantage is statistically significant.
- Mean J gap (single − full): 0.060 ± 0.123 (positive ⇒ full is better).
- **No structural pattern** distinguishes the 11 single-critic wins (same mean `c = 0.13` and margin = 0.42 as full-wins).
- **Single-critic wins are marginal** (max gap 0.069). Full AC-DVH wins include larger gaps (up to 0.48).

**Interpretation.** The deferral critic provides a statistically significant but modest benefit on tabular gridworlds. When `V_defer` helps, it helps meaningfully (up to 0.5 in J); when single-critic wins, it wins by a hair (< 0.07). This is consistent with `V_defer` acting as a variance-reduction mechanism that usually helps and occasionally gets noise-dominated. The paper's architectural choice is justified but the benefit is smaller than one might expect — a single well-trained V can go a long way if you're willing to compute the expert-branch expectation on the fly.

**Outputs:** `results/exp9/ablation_metrics.json`, `results/exp9/summary.json`, `results/exp9/ablation_plot.png`.

---

### 5.8 Experiment 7 — Held-Out Hyperparameter Tuning

**Question.** Are Exp 4's findings robust to hyperparameter choice? Do they survive when hyperparameters are tuned on a disjoint environment set?

**Method.** Split the 43 environments into 15 tune / 28 test, stratified by `c` and `n_lava`. Sweep `lr ∈ {0.001, 0.005, 0.01}` × `ε ∈ {0.1, 0.2, 0.3}` = 9 configs on the tune set, 2 seeds each. Select the best config per algorithm by mean `fraction_captured_nonstat` (tiebreak by 10th percentile). Evaluate on the test set with 5 seeds. Parallelized with `ProcessPoolExecutor`.

#### Tuning results

| Algorithm | Best lr | Best ε | Tune frac_captured |
|-----------|---------|--------|--------------------|
| PI | 0.001 | 0.1 | 0.855 |
| SIM | 0.001 | 0.1 | 0.377 |
| Exp 4 defaults | 0.005 | 0.2 | 0.837 (PI) / 0.302 (SIM) |

Both algorithms prefer lower learning rate and less exploration than the Exp 4 defaults. PI's improvement is modest (0.855 vs 0.837); SIM's is larger (0.377 vs 0.302).

#### Test results (28 held-out environments)

| | PI strictly better | SIM strictly better | Tie |
|-|-------------------|--------------------|----|
| Count | **28** | **0** | 0 |

- **PI strictly better on 28/28 test environments (100%)**
- **Wilcoxon p < 10⁻⁸**
- Mean J diff (PI − SIM): −0.126 [−0.173, −0.078] (95% CI)
- **PI frac_captured: 0.904 ± 0.140**
- **SIM frac_captured: 0.551 ± 0.456**

SIM improved from ~0.30 (Exp 4 defaults) to 0.55 with tuned hyperparameters — part of the Exp 4 gap was hyperparameters. But **PI's advantage is robust**: 28/28 head-to-head on a held-out test set with independently tuned hyperparameters for both algorithms.

#### Character of the PI–SIM gap

The two algorithms are highly rank-correlated across environments (Spearman 0.909). SIM is a uniformly noisier, worse-calibrated version of PI on the same difficulty axis — not failing on a different class of environments.

**Seed variance.** PI converges deterministically to the same policy across seeds (mean sample variance 0.000009). SIM does not (0.000385). The correlation between SIM's mean performance and seed variance is flat (Spearman −0.23, p = 0.24): **SIM converges deterministically to wrong answers on its worst environments, not failing to converge**.

#### Failure analysis: c = 0.2, n_lava = 8, env_seed = 7

On SIM's worst test environment (SIM J = 1.33, PI J = 0.91, oracle J = 0.91):

- **Trajectory comparison.** The oracle walks column 0 down to row 7, traverses the bottom, defers to the expert at `(7, 4)` to navigate a tricky crossing, and reaches the goal (cost 0.84). SIM defers at `(3, 0)` — a state where the oracle *acts* — paying `c = 0.2` for the expert to route right toward `(3, 1)`. SIM then acts at `(3, 2)` with the greedy policy and walks into lava (cost 1.46). The expert's locally-optimal action at `(3, 0)` is globally unsafe in this MDP. A sequential-aware deferral rule sees this; SIM does not.

- **Root cause.** SIM's error is a single sign flip in A_defer at state `(3, 0)`: the true advantage is +0.20 (acting is better) but SIM learned −0.03 (thinks deferring is better). This arises from a biased V estimate (`V_sim(3,0) = 1.63` vs the true value under SIM's own hard policy `V_exact(3,0) = 1.37`).

- **Training dynamics.** Tracking `J(hard extraction)` over training reveals SIM reaches `J = 0.92` (near-optimal) at episode 20k, then *degrades* as temperature anneals, settling at `J = 1.38` from episode 170k onward. The final policy is **worse than the mid-training policy**. Temperature annealing acts as policy improvement pressure; when the critic is biased from non-stationarity, tightening temperature amplifies the bias into committed wrong decisions. At deferred states, V's act-branch receives sparse stale updates (only from ε-exploration), so the critic never corrects.

- **Why PI is immune.** PI's exact policy evaluation computes `V^{π, π_defer^k}` independently of training history, coverage, or the behavior policy used to sample states. Once `π_defer` is frozen for the inner loop, the TD targets are consistent.

**Interpretation.** Exp 7 promotes the Exp 4 claim ("PI > SIM") from "exists on this dataset" to "robust under held-out tuning, statistically significant at p < 10⁻⁸, and diagnosable at the trajectory level". The paper's simultaneous-update algorithm is not a reliable tabular method on a distribution of environments, and the failure mode (bias-amplification under temperature annealing) is identifiable.

**Outputs:** `results/exp7/tune_sweep.json`, `results/exp7/best_hparams.json`, `results/exp7/env_split.json`, `results/exp7/test_results.json`, `results/exp7/test_summary.json`, `results/exp7/test_distribution.png`, `results/exp7/paired_comparison.png`.

---

## 6. Summary of Findings

Pulling the threads together:

1. **Proposition 4.1 holds exactly in closed form and empirically.** (Exps 1, 3.) On the paper's own chain MDP, the myopic gap is exactly `⌊H/2⌋ · (1 − c)` and the TD-trained learner recovers `J_star` to numerical precision at every H. Slope = 0.4 for c = 0.2, R² = 1.0.

2. **Our tabular AC-DVH is effective.** (Exps 2, 4, 8.) On a single 8×8 gridworld it matches the DP oracle to 0.05%. Across 43 environments it captures 86% of the true non-stationary finite-horizon optimum — and 105% of the stationary PI oracle, because the learner escapes stationary-PI fixed points.

3. **Single-step L2D is catastrophically inadequate in sequential settings.** (Exp 6.) Myopic deferral over-defers and is **worse than never deferring** on 43/43 gridworlds. SL2D-PI strictly dominates on 43/43 with mean gap 1.29.

4. **The paper's simultaneous-update algorithm does not reliably converge.** (Exps 4, 7.) Our policy-iteration variant strictly outperforms it on 35/43 → 28/28 (held-out test) head-to-head, Wilcoxon p < 10⁻⁸. The failure mode is diagnosable: temperature annealing amplifies critic bias at deferral-boundary states. Policy iteration avoids this because the inner TD loop runs under a frozen `π_defer`.

5. **The separate V_defer head is statistically helpful but modest.** (Exp 9.) Wilcoxon p = 0.0012; mean J gap 0.06. When it helps it helps meaningfully; when the single-critic ablation wins, it wins by noise.

6. **Stationary policies leave substantial value on the table.** (Exp 8.) Restricting deferral to a time-independent rule loses 28% of available benefit on average. Non-stationary deferral is the principled object in finite-horizon settings.

---

## 7. Known Limitations

1. **Small environment distribution.** 43 environments × 8×8 gridworlds. Validates on two structures (chain, stochastic gridworld) but does not generalize to larger state spaces, continuous states, or function approximation.

2. **No LLM-scale validation.** The paper motivates SL2D with LLM-human deferral. Our experiments are entirely tabular. The gap between tabular and practical relevance is large — we do not claim any conclusion here transfers to neural AC-DVH on LLM tasks.

3. **Stationarity restriction of the learner.** Exp 8 shows the stationary class leaves 28% of available benefit unrealized on average. Extending AC-DVH to time-indexed critics is a clear next step.

4. **Exp 4 used untuned hyperparameters.** Exp 7 shows the defaults were not optimal (lr = 0.005 vs tuned lr = 0.001) and SIM's relative performance improves with tuning. The PI > SIM conclusion is robust but the magnitude depends on hyperparameters.

5. **Two environment classes only.** Chain MDP and gridworld. The chain is the paper's own construction; the gridworld is ours. No claim of universal generalization beyond these two families.

6. **Perfect-expert assumption.** `human_loss` in GridWorld is 0 unconditionally, even when the expert slips into lava. Internally consistent but optimistic. A more realistic `human_loss_for_transition` that accounts for slip outcomes is straightforward to add.

7. **Horizon semantics inconsistency.** Learned policies are evaluated with infinite-horizon `solve_V`; the non-stationary ceiling is evaluated with finite-horizon backward induction. Empirical impact is ~0.001 on fraction_captured (<< 1% of the differences we report). See §4.5.

---

## 8. Reproducibility

All randomness uses explicit `np.random.Generator` with fixed seeds. Exps 7 and 9 use `SeedSequence.spawn` for process-safe parallel RNG.

```bash
# Setup (one time)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Tests (verify everything still builds)
pytest tests/                                            # ~0.4s

# Fast experiments (reproduces Exps 1–3 in <5 min)
python experiments/exp1_chain_gap.py                     # ~1s
python experiments/exp3_horizon_scaling.py               # ~3 min
python experiments/exp2_gridworld_acdvh.py               # ~3 min

# Distribution sweep (Exp 4, produces the base data for 6 and 8)
python experiments/exp4_env_distribution.py              # ~4 hours

# Post-processing of Exp 4 (fast)
python experiments/exp4_postprocess_myopic.py            # ~1s   (Exp 6)
python experiments/exp4_postprocess_nonstationary.py     # ~30s  (Exp 8)

# Critic ablation (Exp 9)
python experiments/exp9_ablation.py                      # ~2 hours

# Held-out tuning (Exp 7) — parallelized
python experiments/exp7_tune.py                          # ~30 min
python experiments/exp7_test.py                          # ~15 min
```

Each script writes to `results/exp{N}/` with JSON metrics, PNG figures, and `config.json` recording the hyperparameters used. Post-processing scripts read `results/exp4/per_run_metrics.json`; `exp7_test.py` reads `results/exp7/best_hparams.json` and `results/exp7/env_split.json` from the tune phase.

Dependencies: `numpy`, `matplotlib`, `tqdm`, `pytest`, `scipy`. Python 3.10+.

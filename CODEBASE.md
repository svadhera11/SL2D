# SL2D Experiments — Codebase Walkthrough

*Dev-oriented tour of the source tree. What each module does, which design decisions were made and why, and what to look at when extending the code. For theory, experiments, and results, see [RESULTS.md](RESULTS.md). For a quick project intro, see [README.md](README.md).*

---

## 1. Architecture Overview

```
sl2d/                               # Library code (imported by experiments)
  envs/
    __init__.py                     # DeferredActionMDP abstract base class
    chain_mdp.py                    # Appendix A chain (Exps 1, 3)
    gridworld.py                    # 8x8 with lava + slip (Exps 2, 4, 6-9)
  dp.py                             # Exact DP solvers (see §3.1)
  policies.py                       # GreedyTaskPolicy, ShortestPathExpert, ChainTask/Expert
  baselines.py                      # myopic_deferral_rule, confidence_threshold_rule
  actor_critic.py                   # AC-DVH: PI, SIM, and single-critic variants
  metrics.py                        # evaluate_J_exact, policy_agreement, advantage_scatter
  plotting.py                       # matplotlib helpers

experiments/                        # Executable scripts (one per experiment)
  exp1_chain_gap.py                 # Closed-form gap verification
  exp2_gridworld_acdvh.py           # Single-environment AC-DVH
  exp3_horizon_scaling.py           # Ω(H) scaling on chain MDP
  exp4_env_distribution.py          # 43-env sweep, PI vs SIM
  exp4_postprocess_myopic.py        # Exp 6: SL2D vs myopic baseline
  exp4_postprocess_nonstationary.py # Exp 8: non-stationary oracle
  exp9_ablation.py                  # Single-critic ablation
  exp7_tune.py                      # Hyperparameter sweep on tune set
  exp7_test.py                      # Evaluation on held-out test set

tests/                              # pytest unit tests (38 tests)
  test_chain_mdp.py
  test_gridworld.py
  test_dp.py                        # includes non-stationary DP tests

results/exp{1,2,3,4,7,9}/           # JSON metrics + PNG figures per experiment
```

All experiments share the same library. Adding a new environment means implementing `DeferredActionMDP`; the DP solver and AC-DVH loop work for any subclass.

---

## 2. Module-by-Module Tour

### `sl2d/envs/__init__.py` — `DeferredActionMDP`

Abstract base class. Five required methods:

```python
transition(s, a) -> dict[int, float]    # {next_state: prob}
agent_loss(s, a, t) -> float            # per-state per-step agent loss (myopic sees this)
human_loss(s, a, t) -> float            # expert per-step loss (always 0 in our envs)
is_terminal(s) -> bool
reset(rng) -> int                        # initial state, stochastic OK
```

Optional methods exploited by the DP solver for variance reduction:

- `expected_agent_loss(s, a, t)` — expected per-state loss accounting for transition outcomes (e.g., lava cost weighted by slip probability).
- `agent_loss_for_transition(s, a, s_next, t)` — per-transition loss, used by sampled rollouts in TD training.
- `myopic_agent_loss(s, a, t)` — what the myopic rule sees, which may differ from `agent_loss` (crucial for the chain MDP, where per-state `agent_loss = 0` but the catastrophe is a transition cost).

### `sl2d/envs/chain_mdp.py` — Appendix A chain

Parameters: `horizon H`, `interruption_cost c`, `catastrophe_loss` (default 1.0). Constructs `⌊H/2⌋` two-step traps in a linear chain, terminating at an absorbing state. Per-state `agent_loss = 0` everywhere; the catastrophe shows up only via `agent_loss_for_transition` when acting at a step-1 state. This is what creates the myopic suboptimality gap: the myopic rule never sees the danger.

Used by Exps 1 and 3.

### `sl2d/envs/gridworld.py` — 8×8 stochastic gridworld

Parameters: `rows × cols = 8 × 8`, `horizon H = 20`, `c`, `slip_prob`, `step_penalty`, `n_lava`, `env_seed`. Lava is placed along the greedy diagonal so the greedy task policy encounters it within 2–3 steps. Guaranteed lava-free path from `(0,0)` to `(7,7)` via BFS check.

Actions: N, S, E, W. Slip: with probability `slip_prob`, a uniformly random perpendicular action is executed instead. Stepping into lava → `LAVA_TERM` (absorbing). Reaching goal → `GOAL_TERM` (absorbing).

`agent_loss_for_transition` returns 1.0 for lava, 0.0 for goal, `step_penalty` otherwise. `expected_agent_loss` sums over transition outcomes — used by the DP solver for the act branch and by the myopic rule.

`human_loss` returns 0 unconditionally — the expert is treated as immune to its own slip outcomes ("perfect expert" assumption, documented in [RESULTS.md §4.4](RESULTS.md#44-perfect-expert-assumption-in-gridworld)).

Used by Exps 2, 4, 6–9.

### `sl2d/dp.py` — Exact DP solvers

Three groups of solvers:

**Infinite-horizon value iteration** (for absorbing MDPs like the chain):
- `solve_V(mdp, task_policy, deferral_policy, expert_policy)` — iterate Bellman to tol 1e-10.
- `solve_V_defer(...)` — single-pass computation given `V`, using the pure V bootstrap.
- `solve_optimal_deferral(...)` — policy iteration on `π_defer` with `π_task` fixed, up to `max_iters = 100`. Sticky tie-breaking (`pi_defer` flips only if `A_defer < −1e-12` OR tie-already-deferring) prevents oscillation.

**Finite-horizon backward induction** (for gridworld with H = 20):
- `solve_V_finite(...)` — backward induction from `t = H` to `t = 0`, returns `V_0`.
- `solve_V_defer_finite(...)` — backward induction for V, then single-pass V_defer at `t = 0`.
- `solve_optimal_deferral_finite(...)` — policy iteration with finite-horizon evaluation. Note: the greedy improvement step uses `V_0` but the chosen stationary policy is applied at all `t`, so this is *not* guaranteed to find the best stationary finite-horizon policy. See Exp 4 Finding 2.

**Non-stationary finite-horizon** (time-indexed optimal):
- `solve_V_nonstationary(...)` — backward induction with a `(H, n_states)` deferral policy.
- `solve_optimal_deferral_nonstationary(...)` — the true finite-horizon optimum via direct backward induction. Returns time-indexed `V`, `V_defer`, `A_defer`, `pi_defer_star`.

The non-stationary solver is used as the ground-truth ceiling in Exp 8.

### `sl2d/actor_critic.py` — AC-DVH implementations

Three training functions:

- `train_tabular_acdvh(...)` — **policy iteration with inner-loop TD (primary)**. Outer loop freezes `π_defer`, inner loop runs sampled rollouts updating `V` and `V_defer` via TD. Policy improvement: `π_defer = 1[V_defer < V]`. Stops when `π_defer` doesn't change or `n_outer` reached.

- `train_tabular_acdvh_simultaneous(...)` — **paper's Algorithm 1**. Single loop: compute soft `π_defer = σ(−A_defer/τ)`, sample decision, update V and V_defer via one-step TD, anneal τ linearly. Does not reliably converge on gridworld distribution (see Exp 4).

- `train_tabular_acdvh_single_critic(...)` — **single-critic ablation**. Same outer PI structure, but no separate `V_defer` head. `A_defer` is computed myopically from V: `A_defer(s) = l_hum(s) + c + E_{s'|π_exp}[V(s')] − V(s)`. Used in Exp 9.

All three variants use:
- **Exploring starts**: `s_0` drawn uniformly from non-terminal states.
- **ε-random deferral**: with probability `epsilon_defer`, the deferral decision is uniformly random — ensures both branches get explored.
- **Pure V bootstrap for V_defer**: target is `l_hum(s) + c + E_{s'|π_exp}[V(s')]`, computed via expected-SARSA with the expert's action (not the actually-taken action). This gives `V_defer` updates at *every* visited state, not just deferred ones.

### `sl2d/baselines.py`

- `myopic_deferral_rule(mdp, task_policy, expert_policy)` — returns `π_defer[s] = 1 iff E[l_ag(s, a_task)] > l_hum(s, a_exp) + c`. Uses `mdp.myopic_agent_loss` if available (chain MDP), else `mdp.expected_agent_loss` (gridworld). This is the asymptotic-L2D rule.
- `confidence_threshold_rule(task_policy, n_states, threshold, ...)` — defers when the task policy's max action probability falls below `threshold`. Requires a stochastic task policy; never triggers on deterministic policies.

### `sl2d/policies.py`

- `GreedyTaskPolicy` — greedy-toward-goal for gridworld, ignores lava. Ties broken deterministically: S > E > N > W.
- `ShortestPathExpert` — BFS shortest path on the lava-free subgraph. Falls back to uniform random if no lava-free path exists from a state.
- `ChainTaskPolicy`, `ChainExpertPolicy` — trivial single-action policies for the chain MDP.

All policies expose `action_dist(s) -> np.ndarray` and `best_action(s) -> int`.

### `sl2d/metrics.py`

- `evaluate_J_exact(mdp, task, pi_defer, expert)` — computes `V[s_0]` via `solve_V` (infinite-horizon). Used throughout the experiments.
- `evaluate_J_mc(..., n_episodes, rng)` — Monte Carlo estimate via sampled rollouts. Only used in sanity checks.
- `policy_agreement_nonterminal(pi_a, pi_b, mdp)` — fraction of non-terminal states where two deferral policies agree.
- `advantage_scatter(A_learned, A_ground_truth, mask)` — returns `L_inf`, `L2`, `R²`. The R² is the most informative diagnostic for TD correctness.

### `sl2d/plotting.py`

matplotlib helpers: learning curves, advantage scatter, horizon scaling, distribution histograms, pairwise scatter. All plots are saved as PNG and regenerable from the JSON metrics without retraining.

---

## 3. Key Design Decisions

### 3.1 V_defer bootstrap: pure V, not mixture

The paper's Equation 7 suggests a mixture bootstrap `(1 − π_defer(s')) V(s') + π_defer(s') V_defer(s')`. This double-counts the defer branch at `s'` — after forced deferral at `s` and the expert's transition to `s'`, the joint policy is followed from `s'`, which is captured by `V(s')` alone.

Consequences of using the correct pure-V form:
- `solve_V_defer` is single-pass (no self-recursion).
- `V_defer` updates can be applied at any visited state (not just deferred ones), giving dense coverage.

### 3.2 AC-DVH as policy iteration, not simultaneous update

The paper's Algorithm 1 updates V, V_defer, and π_defer every step. This creates a coupled non-stationary system where the TD targets move as the policy changes. We observed unreliable convergence on the gridworld distribution (Exp 4: 0/43 SIM wins vs PI).

Restructuring as:
1. Outer loop over `π_defer`
2. Inner loop TD evaluation with `π_defer` frozen
3. Greedy policy improvement

gives stable, deterministic convergence across seeds (Exp 7 shows PI has ~10⁻⁵ seed variance vs SIM's ~10⁻⁴).

### 3.3 Myopic rule for gridworld uses transition-aware expected loss

For the gridworld, `expected_agent_loss(s, a)` accounts for slip into lava:
```
exp_loss(s, a) = P(s_next = LAVA_TERM | s, a) · 1.0 + (1 − P(LAVA)) · step_penalty
```

This is what the myopic rule sees. At a state where slipping into adjacent lava has 5% probability, `exp_loss ≈ 0.07` — below typical `c = 0.1`, so myopic doesn't defer there. At a state with two adjacent lava cells, `exp_loss ≈ 0.12` — above `c`, so myopic defers. The over-deferral pattern this creates is what causes myopic to be worse than never-deferring on 43/43 environments (Exp 6).

### 3.4 Environment filtering for Exp 4/7/9

Out of 90 candidate gridworlds (3 `c` × 3 `n_lava` × 10 env seeds), only 43 survive filtering:

- `J_never − J_star ≥ 0.1` — must have meaningful sequential structure
- oracle defers at ≤ 70% of states — rules out environments where almost everything should be deferred
- myopic and oracle disagree on ≥ 5 states — rules out "easy" environments where myopic accidentally works

This filtering is necessary because random gridworlds often have trivial sequential structure or solvable-by-myopic structure. The surviving 43 are environments where the sequential deferral question is actually interesting.

### 3.5 Chain MDP loss structure

The chain MDP has two kinds of loss:

- `agent_loss(s, a, t)` and `myopic_agent_loss(s, a, t)`: always 0. The myopic rule sees zero danger everywhere.
- `agent_loss_for_transition(s, a, s_next, t)`: 1.0 when `s` is step 1 of any trap (acting-at-step-1 is the catastrophe).

The DP solver uses `expected_agent_loss` which sums the transition-based loss over outcomes. The myopic rule uses `myopic_agent_loss`, which returns 0. This split is what creates the Ω(H) gap: the myopic rule has structurally insufficient information.

---

## 4. What Each Experiment Tests

For detailed results and interpretations, see [RESULTS.md §5](RESULTS.md#5-experiments-and-results). Brief summaries:

| Exp | File | Environment | Runtime | Tests |
|-----|------|-------------|---------|-------|
| 1 | `exp1_chain_gap.py` | Chain | ~1s | Closed-form `⌊H/2⌋(1−c)` gap via DP |
| 2 | `exp2_gridworld_acdvh.py` | Single gridworld | ~3 min | Learner matches DP oracle |
| 3 | `exp3_horizon_scaling.py` | Chain, varying H | ~3 min | Linear scaling, slope = (1−c)/2 |
| 4 | `exp4_env_distribution.py` | 43 gridworlds | ~4 h | PI > SIM head-to-head |
| 6 | `exp4_postprocess_myopic.py` | 43 gridworlds (post-hoc) | ~1s | SL2D > myopic on 43/43 |
| 7 | `exp7_tune.py` + `exp7_test.py` | 15 tune / 28 test | ~45 min (parallel) | PI > SIM robust to held-out tuning |
| 8 | `exp4_postprocess_nonstationary.py` | 43 gridworlds (post-hoc) | ~30s | Non-stationary ceiling, 28% stationarity gap |
| 9 | `exp9_ablation.py` | 43 gridworlds | ~2 h | V_defer head vs single-critic |

---

## 5. Debugging Lessons

These are the things that mattered during development. If you're extending the code and things aren't working, start here.

### 5.1 The A_defer scatter plot is the primary diagnostic

When R² was −0.66 (anti-correlated), it pointed directly at the mixture-bootstrap bug. When R² turned positive (0.81), the algorithm was working. Policy-level metrics (agreement, `J_realized`) are lagging indicators and can hide whichever of these is actually broken.

The patterns:

- **Diffuse cloud:** TD target is wrong or learning rate too high.
- **Tight line, offset from y = x:** sign error or scaling bug.
- **On y = x but policy disagrees with oracle:** temperature schedule or threshold bug.

### 5.2 Frozen-policy evaluation is the essential sanity check

Before testing the full joint-optimization loop, freeze `π_defer = π_defer_star` (the DP optimum) and run only TD updates. If V and V_defer converge to within L_∞ < 0.02 of the DP ground truth, the TD machinery is correct; any remaining discrepancy is a joint-optimization issue. This test was what localized the V_defer coverage problem: initially V_defer was only updated at deferred states, so non-deferred states never got V_defer estimates, and the mix-update AC-DVH fell apart.

### 5.3 Environment margin matters

On the initial gridworld layout (`c = 0.3`, 5 lava), the sequential improvement over never-deferring was only 0.069 — too small for TD to reliably capture against its own seed noise. Switching to a harder layout (`c = 0.1`, 8 lava, margin 0.64) made the experiment cleanly testable. If you add a new environment and the learner plateaus at the wrong value, check `J_never − J_star` first.

### 5.4 Don't confuse batch DP with learning

Full Bellman sweeps over all states IS the DP oracle under a different name. The AC-DVH must only update *visited* states, with coverage from sampled rollouts. If you see suspicious performance from a "learner", confirm that (a) the update is only applied to the current `s`, and (b) no `for s in range(n_states)` loop creeps into the inner update step.

### 5.5 SIM's convergence check needs enough log points

The original Exp 4 code logged SIM's `J_realized` only once at the end, which made the "did it converge in the last 20%?" check vacuous. Fix: log 5 points during training (every 40,000 episodes for SIM) and compare the last to the 80% mark. The commit message `2f72da8` records this fix.

### 5.6 Temperature annealing can amplify critic bias

This is the diagnosis of SIM's failure on `c = 0.2, n_lava = 8, env_seed = 7` (Exp 7). SIM reaches near-optimal J at episode 20k, then *degrades* as temperature anneals from 3.0 toward 0.05. When the critic is biased at deferral-boundary states (because coverage at "acting" states depends on ε-exploration), tightening temperature commits the bias into wrong hard decisions. PI avoids this because the inner TD runs under a frozen `π_defer`, so the critic sees consistent targets.

---

## 6. Extending the Code

### Adding a new environment

1. Subclass `DeferredActionMDP` in `sl2d/envs/your_env.py`.
2. Implement the five required methods. If you need transition-aware losses (like lava in gridworld), also implement `expected_agent_loss` and `agent_loss_for_transition`.
3. Write unit tests in `tests/test_your_env.py` — at minimum: transition probabilities sum to 1, terminal states absorb, and a hand-solvable small case.
4. `solve_V`, `solve_optimal_deferral`, `train_tabular_acdvh` all work out of the box.

### Adding a new AC-DVH variant

Copy `train_tabular_acdvh(...)` to `train_tabular_acdvh_yourvariant(...)` and modify the TD target or policy improvement rule. Keep the function signature compatible with the experiment scripts (same kwargs, same `result` dict keys: `episodes`, `J_realized`, `V_final`, `V_defer_final`, `A_defer_snapshots`).

### Adding a new experiment

Follow the pattern in `experiments/expN_name.py`:

1. Parse args (seed, `n_seeds`, any experiment-specific knobs).
2. Write `config.json` with all hyperparameters.
3. Run training with explicit `rng` from `rng_master.spawn(n_seeds)`.
4. Write `metrics.json` (numerical results) and `summary.json` (aggregated stats).
5. Generate PNG figures from the metrics.

Keep all random sources explicit (`np.random.Generator`). Exps 7 and 9 use `SeedSequence.spawn(1)[0]` for process-safe parallel RNG with `ProcessPoolExecutor`.

---

## 7. Testing

38 tests in `tests/`, all fast (< 0.5s total):

- `test_chain_mdp.py` — transition graph invariants, loss structure, horizon handling.
- `test_gridworld.py` — transition graph, slip dynamics, lava/goal termination, layout reproducibility.
- `test_dp.py` — DP solver correctness on hand-solvable MDPs, including non-stationary DP tests.

Run with `pytest tests/` from the repo root.

Test coverage gaps (intentionally accepted for this codebase):
- No direct unit tests for `actor_critic.py`. Instead, end-to-end coverage via Exps 1–3 reproducing to tight tolerances.
- No tests for `baselines.py`, `metrics.py`, `policies.py`, or `plotting.py`. These are thin and exercised end-to-end by every experiment.

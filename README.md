# SL2D Experiments

Small-scale tabular verification of the core claims in *Sequential Learning to Defer* (SL2D). Everything runs on a laptop in NumPy with exact DP ground truth — **no LLMs, no GPUs, no RL benchmarks**.

## New here? Start with these docs

| Doc | Audience | What it covers |
|-----|----------|---------------|
| [RESULTS.md](RESULTS.md) | Everyone | **The full story.** Theory, math, all 8 experiments, results, interpretations, limitations. This is the authoritative report. |
| [CODEBASE.md](CODEBASE.md) | Developers | Code walkthrough: how the modules fit together, key design decisions, debugging tips. Read this if you want to extend the code. |
| README.md (this file) | First-time visitor | Project summary, install, run. You're here. |

If you've never heard of Learning-to-Defer or SL2D, jump straight to **[RESULTS.md §2 — Background and Theory](RESULTS.md#2-background-and-theory)** for a newbie-friendly walkthrough of the math (single-step L2D → sequential setting → value functions → Proposition 4.1 → AC-DVH algorithm). You do not need to have read the SL2D paper first.

## What this repo does, in one paragraph

Classical Learning-to-Defer (L2D) trains a classifier that can hand off hard inputs to a human expert at cost `c`. SL2D extends this to sequential decision-making, where deferral decisions compound across steps of an MDP. The paper claims (a) single-step L2D is Ω(H)-suboptimal in sequential settings (Proposition 4.1), (b) the right object to threshold is a deferral advantage `A_defer(s) = V_defer(s) − V(s)`, and (c) a learned deferral critic (AC-DVH) can recover the optimal policy. We verify all three claims on tabular MDPs — the paper's Appendix A chain construction and a distribution of 43 stochastic gridworlds — where the ground truth is computable by exact DP. We also find that the paper's simultaneous-update AC-DVH does not reliably converge and a policy-iteration reformulation does.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Sanity check (~0.4s)
pytest tests/

# Fast experiments (reproduce Exps 1–3 in <5 min)
python experiments/exp1_chain_gap.py         # closed-form gap verification
python experiments/exp3_horizon_scaling.py   # Ω(H) scaling on chain MDP
python experiments/exp2_gridworld_acdvh.py   # AC-DVH on 8x8 gridworld
```

The slow experiments (Exp 4: ~4h, Exp 9: ~2h, Exp 7 tune+test: ~45min) sweep over environments and hyperparameters; see [RESULTS.md §8 — Reproducibility](RESULTS.md#8-reproducibility) for the full command list. Every script writes to `results/expN/` with a `metrics.json`, a `config.json`, and figures. Figures can be regenerated from the JSONs without retraining.

## Dependencies

`numpy`, `matplotlib`, `tqdm`, `pytest`, `scipy`. Python 3.10+. That's it — no PyTorch, no JAX, no gym.

## Headline results (TL;DR of RESULTS.md)

- **Proposition 4.1 verified exactly.** On the paper's chain MDP, the myopic suboptimality gap matches `⌊H/2⌋·(1−c)` to numerical precision. (Exp 1.)
- **Linear scaling in H.** Learned gap grows with slope 0.4 (= (1−c)/2 for c = 0.2), R² = 1.0 on chain MDP. (Exp 3.)
- **AC-DVH captures 86% of the true non-stationary finite-horizon optimum** on 43 gridworlds, and 100% on the single-environment benchmark. (Exps 2, 4, 8.)
- **Myopic L2D is worse than never deferring on 43/43 gridworlds.** SL2D strictly dominates on all 43. (Exp 6.)
- **The paper's simultaneous-update algorithm does not reliably converge.** Our policy-iteration variant strictly outperforms it on 28/28 held-out test environments after independent hyperparameter tuning, Wilcoxon p < 10⁻⁸. (Exps 4, 7.)
- **The separate V_defer head helps but modestly.** Wilcoxon p = 0.0012 vs single-critic ablation, mean J gap 0.06. (Exp 9.)

See [RESULTS.md](RESULTS.md) for the full writeup, including the math, experiment methodology, interpretations, and known limitations.

## Repository layout

```
sl2d/                        # Library code (imported by experiments)
  envs/                      # DeferredActionMDP interface
    chain_mdp.py             # Appendix A chain construction
    gridworld.py             # 8x8 with lava + slip
  dp.py                      # Exact DP solvers (V, V_defer, stationary/non-stationary optimum)
  policies.py                # Task policies, expert policies
  baselines.py               # Myopic rule, confidence thresholding
  actor_critic.py            # AC-DVH: policy-iteration + simultaneous + single-critic variants
  metrics.py                 # Evaluation, policy agreement, A_defer scatter stats
  plotting.py                # matplotlib helpers
experiments/                 # Executable scripts, one per experiment
tests/                       # pytest unit tests
results/expN/                # Outputs (JSON + PNG) per experiment
```

## Debugging tip

If you're extending the code and training diverges, the single most valuable diagnostic is the `A_defer` scatter plot produced by Experiment 2 (`results/exp2/advantage_scatter.png`). It plots learned vs DP-oracle deferral advantage at every non-terminal state.

- **Diffuse cloud:** TD target is wrong or learning rate is too high.
- **Tight line, offset from y = x:** sign error or scaling bug.
- **On y = x but policy disagrees with oracle:** temperature schedule or threshold bug.

Policy-level metrics (agreement, `J_realized`) are lagging indicators and can hide whichever of these is actually broken. See [CODEBASE.md §5 — Debugging Lessons](CODEBASE.md#5-debugging-lessons).

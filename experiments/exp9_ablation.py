"""Experiment 9: Deferral Critic Ablation.

Compares full AC-DVH (with learned V_defer) against a single-critic variant
(A_defer computed myopically from V alone) on the same 43 environments from
Experiment 4. Tests whether the separate V_defer head does meaningful work.

Both algorithms use identical PI outer loops, inner TD, exploration, and
hyperparameters. The ONLY difference is the deferral advantage computation.

Output:
  results/exp9/ablation_metrics.json — per-run metrics
  results/exp9/summary.json         — aggregate head-to-head
  results/exp9/ablation_plot.png     — pairwise scatter
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sl2d.envs.gridworld import GridWorld
from sl2d.policies import GreedyTaskPolicy, ShortestPathExpert
from sl2d.dp import solve_V, solve_V_defer, solve_optimal_deferral, solve_optimal_deferral_nonstationary
from sl2d.baselines import myopic_deferral_rule
from sl2d.metrics import evaluate_J_exact, policy_agreement_nonterminal, advantage_scatter
from sl2d.actor_critic import train_tabular_acdvh, train_tabular_acdvh_single_critic
from sl2d.plotting import plot_pairwise_scatter


def main():
    parser = argparse.ArgumentParser(description="Experiment 9: Deferral Critic Ablation")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed")
    parser.add_argument("--n-seeds", type=int, default=3, help="Seeds per (env, algo)")
    parser.add_argument("--max-env-seed", type=int, default=10, help="env_seed range [0, max)")
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "exp9")
    os.makedirs(out_dir, exist_ok=True)

    # Same hyperparameters as Exp 4 PI
    config = {
        "seed": args.seed,
        "n_seeds": args.n_seeds,
        "max_env_seed": args.max_env_seed,
        "c_values": [0.1, 0.15, 0.2],
        "n_lava_values": [6, 8, 10],
        "horizon": 20,
        "slip_prob": 0.1,
        "step_penalty": 0.02,
        "gamma": 1.0,
        "n_outer": 15,
        "n_inner": 50000,
        "lr": 0.005,
        "epsilon_defer": 0.2,
        # Filtering (same as Exp 4)
        "min_margin": 0.1,
        "max_defer_frac": 0.7,
        "min_disagreements": 5,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("Experiment 9: Deferral Critic Ablation")
    print("=" * 60)

    # Phase A: Environment filtering (same as Exp 4)
    print("\nPhase A: Filtering environments...")
    candidates = []
    for c in config["c_values"]:
        for n_lava in config["n_lava_values"]:
            for env_seed in range(args.max_env_seed):
                mdp = GridWorld(
                    horizon=config["horizon"], interruption_cost=c,
                    slip_prob=config["slip_prob"], step_penalty=config["step_penalty"],
                    n_lava=n_lava, env_seed=env_seed,
                )
                task = GreedyTaskPolicy(mdp)
                expert = ShortestPathExpert(mdp)

                V_star, V_defer_star, A_defer_star, pi_defer_star = solve_optimal_deferral(mdp, task, expert)
                J_star = float(V_star[mdp.initial_state()])
                J_never = evaluate_J_exact(mdp, task, np.zeros(mdp.n_states), expert)
                pi_myopic = myopic_deferral_rule(mdp, task, expert)
                J_myopic = float(solve_V(mdp, task, pi_myopic, expert)[mdp.initial_state()])

                nt = np.array([not mdp.is_terminal(s) for s in range(mdp.n_states)])
                n_nt = int(nt.sum())
                n_oracle_defer = int(np.sum(pi_defer_star > 0.5))
                n_disagree = int(np.sum(nt & (pi_defer_star != pi_myopic)))
                margin = J_never - J_star

                if margin < config["min_margin"]:
                    continue
                if n_oracle_defer > config["max_defer_frac"] * n_nt:
                    continue
                if n_disagree < config["min_disagreements"]:
                    continue

                # Also compute non-stationary oracle for fraction_captured
                V_ns, _, _, _ = solve_optimal_deferral_nonstationary(mdp, task, expert)
                J_star_ns = float(V_ns[0, mdp.initial_state()])

                candidates.append({
                    "c": c, "n_lava": n_lava, "env_seed": env_seed,
                    "J_star": J_star, "J_never": J_never, "J_myopic": J_myopic,
                    "J_star_nonstat": J_star_ns,
                    "margin": margin,
                    "V_star": V_star, "V_defer_star": V_defer_star,
                    "A_defer_star": A_defer_star, "pi_defer_star": pi_defer_star,
                })

    print(f"  Retained: {len(candidates)} environments")

    # Phase B: Training sweep
    print(f"\nPhase B: Training sweep ({len(candidates)} envs x 2 algos x {args.n_seeds} seeds)")
    rng_master = np.random.default_rng(args.seed)
    all_runs = []
    t_start = time.time()

    for env_idx, env_info in enumerate(candidates):
        c, n_lava, env_seed = env_info["c"], env_info["n_lava"], env_info["env_seed"]
        mdp = GridWorld(
            horizon=config["horizon"], interruption_cost=c,
            slip_prob=config["slip_prob"], step_penalty=config["step_penalty"],
            n_lava=n_lava, env_seed=env_seed,
        )
        task = GreedyTaskPolicy(mdp)
        expert = ShortestPathExpert(mdp)
        nonterminal = np.array([not mdp.is_terminal(s) for s in range(mdp.n_states)])

        seed_rngs = rng_master.spawn(args.n_seeds * 2)

        elapsed = time.time() - t_start
        eta = elapsed / max(1, env_idx) * (len(candidates) - env_idx) if env_idx > 0 else 0
        print(f"\n  [{env_idx+1}/{len(candidates)}] c={c}, lava={n_lava}, seed={env_seed} "
              f"[{elapsed/60:.0f}m elapsed, ~{eta/60:.0f}m remaining]")

        for algo_name, algo_func, algo_offset in [
            ("full", train_tabular_acdvh, 0),
            ("single_critic", train_tabular_acdvh_single_critic, args.n_seeds),
        ]:
            for seed_idx in range(args.n_seeds):
                rng = algo_offset + seed_idx
                train_rng = seed_rngs[rng]

                result = algo_func(
                    mdp, task, expert,
                    n_outer=config["n_outer"],
                    n_inner=config["n_inner"],
                    lr=config["lr"],
                    epsilon_defer=config["epsilon_defer"],
                    gamma=config["gamma"],
                    rng=train_rng,
                )

                # Evaluate
                pi_learned = np.where(
                    result["V_defer_final"] - result["V_final"] < 0, 1.0, 0.0
                )
                for s in range(mdp.n_states):
                    if mdp.is_terminal(s):
                        pi_learned[s] = 0.0

                J_learned = evaluate_J_exact(mdp, task, pi_learned, expert)
                agreement = policy_agreement_nonterminal(pi_learned, env_info["pi_defer_star"], mdp)
                A_learned = result["V_defer_final"] - result["V_final"]
                scatter = advantage_scatter(A_learned, env_info["A_defer_star"], nonterminal)

                margin_ns = env_info["J_never"] - env_info["J_star_nonstat"]
                frac_ns = (env_info["J_never"] - J_learned) / margin_ns if margin_ns > 1e-10 else 1.0

                run_data = {
                    "c": c, "n_lava": n_lava, "env_seed": env_seed,
                    "algorithm": algo_name, "seed": seed_idx,
                    "J_star": env_info["J_star"],
                    "J_never": env_info["J_never"],
                    "J_learned": J_learned,
                    "policy_agreement": agreement,
                    "R2": scatter["R2"],
                    "fraction_captured": (env_info["J_never"] - J_learned) / env_info["margin"],
                    "fraction_captured_nonstat": frac_ns,
                }
                all_runs.append(run_data)

                print(f"    {algo_name} seed={seed_idx}: J={J_learned:.4f} "
                      f"agree={agreement:.2f} R2={scatter['R2']:.2f}")

    # Save per-run metrics
    with open(os.path.join(out_dir, "ablation_metrics.json"), "w") as f:
        json.dump(all_runs, f, indent=2)

    # Phase C: Aggregation
    print("\n" + "=" * 60)
    print("Phase C: Aggregation")

    # Group by environment, compute per-env mean J for each algorithm
    env_means = defaultdict(dict)
    for run in all_runs:
        key = (run["c"], run["n_lava"], run["env_seed"])
        algo = run["algorithm"]
        if algo not in env_means[key]:
            env_means[key][algo] = []
        env_means[key][algo].append(run["J_learned"])

    full_better = 0
    single_better = 0
    tie_count = 0
    j_gaps = []
    full_means_list = []
    single_means_list = []

    for key in sorted(env_means.keys()):
        full_j = np.mean(env_means[key]["full"])
        single_j = np.mean(env_means[key]["single_critic"])
        full_means_list.append(full_j)
        single_means_list.append(single_j)
        gap = single_j - full_j  # positive = full better (lower loss)
        j_gaps.append(gap)

        if full_j < single_j - 1e-6:
            full_better += 1
        elif single_j < full_j - 1e-6:
            single_better += 1
        else:
            tie_count += 1

    j_gaps = np.array(j_gaps)
    full_means_arr = np.array(full_means_list)
    single_means_arr = np.array(single_means_list)

    # Correlation
    r2 = float(np.corrcoef(full_means_arr, single_means_arr)[0, 1] ** 2)
    spearman = float(scipy_stats.spearmanr(full_means_arr, single_means_arr).statistic)

    # Wilcoxon signed-rank: is full AC-DVH systematically better than single-critic?
    try:
        wilcoxon_stat, wilcoxon_p = scipy_stats.wilcoxon(j_gaps, alternative="greater")
        wilcoxon_stat = float(wilcoxon_stat)
        wilcoxon_p = float(wilcoxon_p)
    except ValueError:
        wilcoxon_stat = float("nan")
        wilcoxon_p = float("nan")

    # Post-hoc: characterize the environments where each variant wins.
    sorted_keys = sorted(env_means.keys())
    cs_arr = np.array([k[0] for k in sorted_keys])
    env_margin = {
        (r["c"], r["n_lava"], r["env_seed"]): r["J_never"] - r["J_star"]
        for r in all_runs
    }
    margin_arr = np.array([env_margin[k] for k in sorted_keys])

    full_wins_idx = np.where(j_gaps > 1e-6)[0]
    single_wins_idx = np.where(j_gaps < -1e-6)[0]

    def _mean_or_zero(a):
        return float(np.mean(a)) if len(a) > 0 else 0.0

    max_single_win_gap = float(-j_gaps[single_wins_idx].min()) if len(single_wins_idx) > 0 else 0.0
    max_full_win_gap = float(j_gaps[full_wins_idx].max()) if len(full_wins_idx) > 0 else 0.0

    post_hoc = {
        "single_wins_mean_c": round(_mean_or_zero(cs_arr[single_wins_idx]), 2),
        "single_wins_mean_margin": round(_mean_or_zero(margin_arr[single_wins_idx]), 3),
        "full_wins_mean_c": round(_mean_or_zero(cs_arr[full_wins_idx]), 2),
        "full_wins_mean_margin": round(_mean_or_zero(margin_arr[full_wins_idx]), 3),
        "single_wins_max_gap": round(max_single_win_gap, 3),
        "full_wins_max_gap": round(max_full_win_gap, 3),
        "note": (
            "If mean c and margin are similar across the two win sets, no structural "
            "pattern distinguishes where single-critic wins — it is noise, not a "
            "principled regime."
        ),
    }

    summary = {
        "n_environments": len(env_means),
        "full_strictly_better": full_better,
        "single_critic_strictly_better": single_better,
        "ties": tie_count,
        "j_gap_mean": float(np.mean(j_gaps)),
        "j_gap_std": float(np.std(j_gaps)),
        "j_gap_median": float(np.median(j_gaps)),
        "pairwise_r2": r2,
        "pairwise_spearman": spearman,
        "wilcoxon_statistic": wilcoxon_stat,
        "wilcoxon_p_value": round(wilcoxon_p, 4) if not np.isnan(wilcoxon_p) else wilcoxon_p,
        "wilcoxon_alternative": "greater (H1: single_critic J > full J, i.e. full is better)",
        "post_hoc": post_hoc,
    }

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Plot
    plot_pairwise_scatter(
        full_means_arr, single_means_arr, r2, spearman,
        save_path=os.path.join(out_dir, "ablation_plot.png"),
    )

    # Print summary
    n = len(env_means)
    print(f"\nHead-to-head ({n} environments):")
    print(f"  Full AC-DVH strictly better:    {full_better}/{n} ({100*full_better/n:.0f}%)")
    print(f"  Single-critic strictly better:  {single_better}/{n} ({100*single_better/n:.0f}%)")
    print(f"  Ties:                           {tie_count}/{n} ({100*tie_count/n:.0f}%)")
    print(f"\n  J gap (single - full) mean:     {np.mean(j_gaps):.4f} +/- {np.std(j_gaps):.4f}")
    print(f"  Pairwise R2: {r2:.3f}, Spearman: {spearman:.3f}")
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()

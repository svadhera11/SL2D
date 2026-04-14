"""Experiment 4: Environment Distribution Sweep with Algorithm Comparison.

Runs AC-DVH (policy iteration and simultaneous update) across ~30-50
gridworld environments with fixed hyperparameters. Produces a distribution
of performance, not a single pass/fail result.

Output:
  results/exp4/per_run_metrics.json  — every individual run
  results/exp4/summary.json          — aggregate statistics
  results/exp4/distribution_plot.png — headline figure
  results/exp4/pairwise_scatter.png  — PI vs SIM per environment
  results/exp4/per_env_table.csv     — one row per environment
  results/exp4/config.json           — hyperparameters
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sl2d.envs.gridworld import GridWorld
from sl2d.policies import GreedyTaskPolicy, ShortestPathExpert
from sl2d.dp import solve_V, solve_V_defer, solve_optimal_deferral
from sl2d.baselines import myopic_deferral_rule
from sl2d.metrics import evaluate_J_exact, policy_agreement_nonterminal, advantage_scatter
from sl2d.actor_critic import train_tabular_acdvh, train_tabular_acdvh_simultaneous
from sl2d.plotting import plot_distribution, plot_pairwise_scatter


def main():
    parser = argparse.ArgumentParser(description="Experiment 4: Environment Distribution Sweep")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed")
    parser.add_argument("--n-seeds", type=int, default=3, help="Seeds per (env, algo)")
    parser.add_argument("--max-env-seed", type=int, default=10, help="env_seed range [0, max)")
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "exp4")
    os.makedirs(out_dir, exist_ok=True)

    # Fixed hyperparameters — NOT tuned per environment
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
        # Policy iteration
        "pi_n_outer": 15,
        "pi_n_inner": 50000,
        "pi_lr": 0.005,
        "pi_epsilon_defer": 0.2,
        # Simultaneous
        "sim_n_episodes": 200000,
        "sim_lr": 0.005,
        "sim_tau_start": 3.0,
        "sim_tau_end": 0.05,
        "sim_epsilon_defer": 0.2,
        # Filtering
        "min_margin": 0.1,
        "max_defer_frac": 0.7,
        "min_disagreements": 5,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("Experiment 4: Environment Distribution Sweep")
    print("=" * 60)

    # =========================================================
    # Phase A: Environment filtering
    # =========================================================
    print("\nPhase A: Filtering environments...")
    candidates = []
    for c in config["c_values"]:
        for n_lava in config["n_lava_values"]:
            for env_seed in range(args.max_env_seed):
                mdp = GridWorld(
                    horizon=config["horizon"],
                    interruption_cost=c,
                    slip_prob=config["slip_prob"],
                    step_penalty=config["step_penalty"],
                    n_lava=n_lava,
                    env_seed=env_seed,
                )
                task = GreedyTaskPolicy(mdp)
                expert = ShortestPathExpert(mdp)

                V_star, V_defer_star, A_defer_star, pi_defer_star = solve_optimal_deferral(
                    mdp, task, expert
                )
                J_star = float(V_star[mdp.initial_state()])
                J_never = evaluate_J_exact(mdp, task, np.zeros(mdp.n_states), expert)
                pi_myopic = myopic_deferral_rule(mdp, task, expert)
                J_myopic = float(solve_V(mdp, task, pi_myopic, expert)[mdp.initial_state()])

                nt = np.array([not mdp.is_terminal(s) for s in range(mdp.n_states)])
                n_nt = int(nt.sum())
                n_oracle_defer = int(np.sum(pi_defer_star > 0.5))
                n_disagree = int(np.sum(nt & (pi_defer_star != pi_myopic)))
                margin = J_never - J_star

                # Filtering
                if margin < config["min_margin"]:
                    continue
                if n_oracle_defer > config["max_defer_frac"] * n_nt:
                    continue
                if n_disagree < config["min_disagreements"]:
                    continue

                candidates.append({
                    "c": c,
                    "n_lava": n_lava,
                    "env_seed": env_seed,
                    "J_star": J_star,
                    "J_never": J_never,
                    "J_myopic": J_myopic,
                    "margin": margin,
                    "n_oracle_defer": n_oracle_defer,
                    "n_nonterminal": n_nt,
                    "n_disagree": n_disagree,
                    "V_star": V_star,
                    "V_defer_star": V_defer_star,
                    "A_defer_star": A_defer_star,
                    "pi_defer_star": pi_defer_star,
                })

    n_total = len(config["c_values"]) * len(config["n_lava_values"]) * args.max_env_seed
    print(f"  Candidates: {n_total} total, {len(candidates)} retained after filtering")
    if len(candidates) == 0:
        print("  ERROR: No environments survived filtering!")
        sys.exit(1)

    # =========================================================
    # Phase B: Training sweep
    # =========================================================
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

        V_star = env_info["V_star"]
        V_defer_star = env_info["V_defer_star"]
        A_defer_star = env_info["A_defer_star"]
        pi_defer_star = env_info["pi_defer_star"]
        J_star = env_info["J_star"]
        J_never = env_info["J_never"]
        margin = env_info["margin"]

        seed_rngs = rng_master.spawn(args.n_seeds * 2)  # n_seeds for PI, n_seeds for SIM

        elapsed = time.time() - t_start
        eta = elapsed / max(1, env_idx) * (len(candidates) - env_idx) if env_idx > 0 else 0
        print(f"\n  [{env_idx+1}/{len(candidates)}] c={c}, lava={n_lava}, seed={env_seed} "
              f"(margin={margin:.3f}) [{elapsed/60:.0f}m elapsed, ~{eta/60:.0f}m remaining]")

        for algo_name, algo_idx_offset in [("PI", 0), ("SIM", args.n_seeds)]:
            for seed_idx in range(args.n_seeds):
                rng = seed_rngs[algo_idx_offset + seed_idx]

                if algo_name == "PI":
                    result = train_tabular_acdvh(
                        mdp, task, expert,
                        n_outer=config["pi_n_outer"],
                        n_inner=config["pi_n_inner"],
                        lr=config["pi_lr"],
                        epsilon_defer=config["pi_epsilon_defer"],
                        gamma=config["gamma"],
                        rng=rng,
                        log_every=config["pi_n_outer"],
                        V_star=V_star, V_defer_star=V_defer_star,
                        pi_defer_star=pi_defer_star,
                    )
                else:
                    result = train_tabular_acdvh_simultaneous(
                        mdp, task, expert,
                        n_episodes=config["sim_n_episodes"],
                        lr_V=config["sim_lr"],
                        lr_V_defer=config["sim_lr"],
                        tau_start=config["sim_tau_start"],
                        tau_end=config["sim_tau_end"],
                        epsilon_defer=config["sim_epsilon_defer"],
                        gamma=config["gamma"],
                        rng=rng,
                        log_every=config["sim_n_episodes"] // 5,  # 5 log points for convergence check
                        V_star=V_star, V_defer_star=V_defer_star,
                        pi_defer_star=pi_defer_star,
                    )

                J_learned = result["J_realized"][-1]
                agree = result["policy_agreement"][-1] if "policy_agreement" in result else 0.0
                A_learned = result["V_defer_final"] - result["V_final"]
                stats = advantage_scatter(A_learned, A_defer_star, mask=nonterminal)
                frac = (J_never - J_learned) / margin if margin > 0 else 0.0

                # Convergence flag for SIM: did J stop changing in last 20%?
                converged = True
                if algo_name == "SIM" and len(result["J_realized"]) >= 3:
                    js = result["J_realized"]
                    # Check if final J is within 1% of 80%-mark J
                    idx_80 = max(0, int(0.8 * len(js)) - 1)
                    if abs(js[-1] - js[idx_80]) > 0.01 * max(abs(js[-1]), 1e-6):
                        converged = False

                run_data = {
                    "c": c,
                    "n_lava": n_lava,
                    "env_seed": env_seed,
                    "algorithm": algo_name,
                    "seed": seed_idx,
                    "J_star": J_star,
                    "J_never": J_never,
                    "J_myopic": env_info["J_myopic"],
                    "J_learned": J_learned,
                    "absolute_loss": J_learned - J_star,
                    "policy_agreement": agree,
                    "R2": stats["R2"],
                    "fraction_captured": frac,
                    "converged": converged,
                    "margin": margin,
                }
                all_runs.append(run_data)

            algo_runs = [r for r in all_runs if r["c"] == c and r["n_lava"] == n_lava
                         and r["env_seed"] == env_seed and r["algorithm"] == algo_name]
            mean_frac = np.mean([r["fraction_captured"] for r in algo_runs])
            print(f"    {algo_name}: frac_captured={mean_frac:.3f}", end="")
        print()

    # Save per-run metrics
    with open(os.path.join(out_dir, "per_run_metrics.json"), "w") as f:
        json.dump(all_runs, f, indent=2)

    # =========================================================
    # Phase C: Aggregation and plotting
    # =========================================================
    print("\n\nPhase C: Aggregation")
    print("=" * 60)

    pi_fracs = [r["fraction_captured"] for r in all_runs if r["algorithm"] == "PI"]
    sim_fracs = [r["fraction_captured"] for r in all_runs if r["algorithm"] == "SIM"]

    def stats_summary(fracs):
        a = np.array(fracs)
        return {
            "mean": float(np.mean(a)),
            "std": float(np.std(a)),
            "median": float(np.median(a)),
            "p10": float(np.percentile(a, 10)),
            "p25": float(np.percentile(a, 25)),
            "p75": float(np.percentile(a, 75)),
            "p90": float(np.percentile(a, 90)),
            "frac_ge_0.9": float(np.mean(a >= 0.9)),
        }

    pi_stats = stats_summary(pi_fracs)
    sim_stats = stats_summary(sim_fracs)

    # Per-environment means
    env_keys = sorted(set((r["c"], r["n_lava"], r["env_seed"]) for r in all_runs))
    pi_env_means = []
    sim_env_means = []
    env_rows = []

    for c, n_lava, env_seed in env_keys:
        pi_runs = [r for r in all_runs if r["c"] == c and r["n_lava"] == n_lava
                    and r["env_seed"] == env_seed and r["algorithm"] == "PI"]
        sim_runs = [r for r in all_runs if r["c"] == c and r["n_lava"] == n_lava
                    and r["env_seed"] == env_seed and r["algorithm"] == "SIM"]

        pi_mean = float(np.mean([r["fraction_captured"] for r in pi_runs]))
        pi_std = float(np.std([r["fraction_captured"] for r in pi_runs]))
        sim_mean = float(np.mean([r["fraction_captured"] for r in sim_runs]))
        sim_std = float(np.std([r["fraction_captured"] for r in sim_runs]))
        sim_conv = sum(1 for r in sim_runs if r["converged"]) / len(sim_runs)
        pi_abs_mean = float(np.mean([r.get("absolute_loss", r["J_learned"] - r["J_star"]) for r in pi_runs]))
        sim_abs_mean = float(np.mean([r.get("absolute_loss", r["J_learned"] - r["J_star"]) for r in sim_runs]))

        pi_env_means.append(pi_mean)
        sim_env_means.append(sim_mean)

        env_rows.append({
            "c": c, "n_lava": n_lava, "env_seed": env_seed,
            "J_star": pi_runs[0]["J_star"], "J_never": pi_runs[0]["J_never"],
            "J_myopic": pi_runs[0]["J_myopic"],
            "margin": pi_runs[0]["margin"],
            "PI_frac_mean": pi_mean, "PI_frac_std": pi_std,
            "PI_abs_loss_mean": pi_abs_mean,
            "SIM_frac_mean": sim_mean, "SIM_frac_std": sim_std,
            "SIM_abs_loss_mean": sim_abs_mean,
            "SIM_convergence_rate": sim_conv,
        })

    # Pairwise statistics
    paired_gap = np.array(pi_env_means) - np.array(sim_env_means)
    if len(pi_env_means) >= 3:
        r2_pair = float(np.corrcoef(pi_env_means, sim_env_means)[0, 1] ** 2)
        spearman_pair = float(scipy_stats.spearmanr(pi_env_means, sim_env_means)[0])
    else:
        r2_pair = 0.0
        spearman_pair = 0.0

    n_sim_fail_converge = sum(1 for r in all_runs if r["algorithm"] == "SIM" and not r["converged"])
    n_sim_total = sum(1 for r in all_runs if r["algorithm"] == "SIM")

    # Head-to-head on per-environment mean J (horizon-agnostic).
    # Tolerance 1e-2 treats differences smaller than typical seed-noise scale as ties.
    h2h_tol = 1e-2
    pi_j_means = []
    sim_j_means = []
    for c, n_lava, env_seed in env_keys:
        pi_runs = [r for r in all_runs if r["c"] == c and r["n_lava"] == n_lava
                    and r["env_seed"] == env_seed and r["algorithm"] == "PI"]
        sim_runs = [r for r in all_runs if r["c"] == c and r["n_lava"] == n_lava
                    and r["env_seed"] == env_seed and r["algorithm"] == "SIM"]
        pi_j_means.append(float(np.mean([r["J_learned"] for r in pi_runs])))
        sim_j_means.append(float(np.mean([r["J_learned"] for r in sim_runs])))
    pi_j_arr = np.array(pi_j_means)
    sim_j_arr = np.array(sim_j_means)
    pi_better = int(np.sum(pi_j_arr < sim_j_arr - h2h_tol))
    sim_better = int(np.sum(sim_j_arr < pi_j_arr - h2h_tol))
    h2h_ties = len(env_keys) - pi_better - sim_better
    h2h_mean_gap = float(np.mean(sim_j_arr - pi_j_arr))

    # Save summary
    summary = {
        "n_environments": len(env_keys),
        "n_seeds": args.n_seeds,
        "policy_iteration": pi_stats,
        "simultaneous_update": sim_stats,
        "n_pi_ge_0.9": int(np.sum(np.array(pi_fracs) >= 0.9)),
        "n_sim_ge_0.9": int(np.sum(np.array(sim_fracs) >= 0.9)),
        "mean_paired_gap": float(np.mean(paired_gap)),
        "std_paired_gap": float(np.std(paired_gap)),
        "n_sim_convergence_failures": n_sim_fail_converge,
        "n_sim_total_runs": n_sim_total,
        "pairwise_R2": r2_pair,
        "pairwise_spearman": spearman_pair,
        "head_to_head": {
            "PI_better": pi_better,
            "SIM_better": sim_better,
            "ties": h2h_ties,
            "total_environments": len(env_keys),
            "mean_J_gap_SIM_minus_PI": round(h2h_mean_gap, 4),
            "note": "Horizon-agnostic comparison: does PI achieve lower J than SIM on the same environment?",
        },
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Plots
    print("\nGenerating plots...")
    plot_distribution(
        pi_fracs, sim_fracs, len(env_keys), args.n_seeds,
        os.path.join(out_dir, "distribution_plot.png"),
    )
    if len(pi_env_means) >= 2:
        plot_pairwise_scatter(
            pi_env_means, sim_env_means, r2_pair, spearman_pair,
            os.path.join(out_dir, "pairwise_scatter.png"),
        )

    # Absolute error histogram (companion diagnostic)
    pi_abs = [r.get("absolute_loss", r["J_learned"] - r["J_star"]) for r in all_runs if r["algorithm"] == "PI"]
    sim_abs = [r.get("absolute_loss", r["J_learned"] - r["J_star"]) for r in all_runs if r["algorithm"] == "SIM"]
    plot_distribution(
        pi_abs, sim_abs, len(env_keys), args.n_seeds,
        os.path.join(out_dir, "absolute_loss_plot.png"),
        xlabel="Absolute Loss (J_learned - J_star)",
        ref_lines=False,
    )

    # CSV
    csv_path = os.path.join(out_dir, "per_env_table.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(env_rows[0].keys()))
        writer.writeheader()
        writer.writerows(env_rows)
    print(f"  Saved per-env table to {csv_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"\nEnvironments: {len(env_keys)} (from {n_total} candidates)")
    print(f"Seeds per (env, algo): {args.n_seeds}")
    print()
    print(f"Policy iteration fraction captured:")
    print(f"  mean {pi_stats['mean']:.3f}, median {pi_stats['median']:.3f}, "
          f"10th pct {pi_stats['p10']:.3f}, 90th pct {pi_stats['p90']:.3f}")
    print(f"Simultaneous update fraction captured:")
    print(f"  mean {sim_stats['mean']:.3f}, median {sim_stats['median']:.3f}, "
          f"10th pct {sim_stats['p10']:.3f}, 90th pct {sim_stats['p90']:.3f}")
    print()
    n_envs = len(env_keys)
    print(f"Policy iteration achieved >=0.9 on {summary['n_pi_ge_0.9']}/{len(pi_fracs)} runs "
          f"({summary['n_pi_ge_0.9']/len(pi_fracs)*100:.0f}%)")
    print(f"Simultaneous update achieved >=0.9 on {summary['n_sim_ge_0.9']}/{len(sim_fracs)} runs "
          f"({summary['n_sim_ge_0.9']/len(sim_fracs)*100:.0f}%)")
    print(f"Mean paired gap (PI - SIM): {summary['mean_paired_gap']:.3f} +/- {summary['std_paired_gap']:.3f}")
    print(f"Number of environments where SIM failed to converge: "
          f"{n_sim_fail_converge}/{n_sim_total} "
          f"({n_sim_fail_converge/max(1,n_sim_total)*100:.0f}%)")

    total_time = time.time() - t_start
    print(f"\nTotal compute time: {total_time/60:.1f} minutes")


if __name__ == "__main__":
    main()

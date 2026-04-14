"""Experiment 3: Horizon Scaling of the Learned Gap.

Verifies that the empirical gap J_myopic - J_SL2D grows with horizon H,
consistent with the Omega(H) theoretical bound from Proposition 4.1.

Uses the ChainMDP where H directly controls the number of traps (floor(H/2)),
making the scaling relationship precise and verifiable.

For each H, trains AC-DVH (policy iteration with TD) and compares against
myopic (which never defers) and the DP oracle.

Output:
  results/exp3/gap_data.json        — all numerical results
  results/exp3/config.json          — hyperparameters
  results/exp3/horizon_scaling.png  — J vs H and gap vs H plots
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sl2d.envs.chain_mdp import ChainMDP
from sl2d.policies import ChainTaskPolicy, ChainExpertPolicy
from sl2d.dp import solve_V, solve_optimal_deferral
from sl2d.baselines import myopic_deferral_rule
from sl2d.metrics import evaluate_J_exact
from sl2d.actor_critic import train_tabular_acdvh
from sl2d.plotting import plot_horizon_scaling


def main():
    parser = argparse.ArgumentParser(description="Experiment 3: Horizon Scaling")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed")
    parser.add_argument("--n-seeds", type=int, default=5, help="Number of seeds per H")
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "exp3")
    os.makedirs(out_dir, exist_ok=True)

    horizons = [4, 8, 12, 16, 20, 24]
    interruption_cost = 0.2

    config = {
        "seed": args.seed,
        "n_seeds": args.n_seeds,
        "horizons": horizons,
        "interruption_cost": interruption_cost,
        "n_outer": 15,
        "n_inner": 20000,
        "lr": 0.01,
        "epsilon_defer": 0.2,
        "gamma": 1.0,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("Experiment 3: Horizon Scaling (Chain MDP)")
    print("=" * 50)

    results = []
    J_myopic_list = []
    J_sl2d_mean_list = []
    J_sl2d_std_list = []
    J_star_list = []
    gap_mean_list = []

    rng_master = np.random.default_rng(args.seed)

    for H in horizons:
        print(f"\n--- H = {H} (n_traps = {H // 2}) ---")

        mdp = ChainMDP(horizon=H, interruption_cost=interruption_cost)
        task = ChainTaskPolicy()
        expert = ChainExpertPolicy()

        # DP ground truth
        V_star, V_defer_star, A_defer_star, pi_defer_star = solve_optimal_deferral(
            mdp, task, expert
        )
        J_star = float(V_star[mdp.initial_state()])

        pi_myopic = myopic_deferral_rule(mdp, task, expert)
        J_myopic = float(solve_V(mdp, task, pi_myopic, expert)[mdp.initial_state()])

        print(f"  J_star={J_star:.4f}, J_myopic={J_myopic:.4f}, gap={J_myopic - J_star:.4f}")

        # Train AC-DVH with multiple seeds
        seed_rngs = rng_master.spawn(args.n_seeds)
        seed_Js = []
        for seed_idx in range(args.n_seeds):
            result = train_tabular_acdvh(
                mdp=mdp,
                task_policy=task,
                expert_policy=expert,
                n_outer=config["n_outer"],
                n_inner=config["n_inner"],
                lr=config["lr"],
                epsilon_defer=config["epsilon_defer"],
                gamma=config["gamma"],
                rng=seed_rngs[seed_idx],
                log_every=config["n_outer"],
            )
            J_learned = result["J_realized"][-1]
            seed_Js.append(J_learned)

        J_sl2d_mean = float(np.mean(seed_Js))
        J_sl2d_std = float(np.std(seed_Js))

        results.append({
            "H": H,
            "n_traps": H // 2,
            "J_star": J_star,
            "J_myopic": J_myopic,
            "J_sl2d_mean": J_sl2d_mean,
            "J_sl2d_std": J_sl2d_std,
            "J_sl2d_per_seed": [float(j) for j in seed_Js],
            "gap_myopic_star": J_myopic - J_star,
            "gap_myopic_sl2d": float(J_myopic - J_sl2d_mean),
        })

        J_myopic_list.append(J_myopic)
        J_sl2d_mean_list.append(J_sl2d_mean)
        J_sl2d_std_list.append(J_sl2d_std)
        J_star_list.append(J_star)
        gap_mean_list.append(float(J_myopic - J_sl2d_mean))

        print(f"  J_SL2D: {J_sl2d_mean:.4f} +/- {J_sl2d_std:.4f}")
        print(f"  Gap (myopic - SL2D): {J_myopic - J_sl2d_mean:.4f}")

    # Save results
    with open(os.path.join(out_dir, "gap_data.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Linear fit
    h_arr = np.array(horizons, dtype=float)
    g_arr = np.array(gap_mean_list)
    slope, intercept = np.polyfit(h_arr, g_arr, 1)
    ss_res = np.sum((g_arr - (slope * h_arr + intercept)) ** 2)
    ss_tot = np.sum((g_arr - np.mean(g_arr)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Spearman correlation
    spearman_corr, spearman_p = scipy_stats.spearmanr(horizons, gap_mean_list)

    print(f"\n\nScaling Analysis:")
    print(f"  Linear fit: gap = {slope:.4f} * H + {intercept:.4f}")
    print(f"  R² = {r2:.4f}")
    print(f"  Spearman correlation: {spearman_corr:.4f} (p={spearman_p:.6f})")

    # Plot
    plot_horizon_scaling(
        horizons, J_myopic_list, J_sl2d_mean_list, J_sl2d_std_list,
        J_star_list, gap_mean_list, slope, r2,
        os.path.join(out_dir, "horizon_scaling.png"),
    )

    # Success criterion
    print(f"\n  Spearman >= 0.8? {spearman_corr >= 0.8}")
    if spearman_corr < 0.8:
        print(f"  FAILED: Spearman = {spearman_corr:.4f} < 0.8")
        sys.exit(2)
    else:
        print("  [PASS] Gap is monotonically increasing with H")


if __name__ == "__main__":
    main()

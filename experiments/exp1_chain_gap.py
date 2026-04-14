"""Experiment 1: Closed-form gap verification on the ChainMDP.

Verifies Proposition 4.1: the myopic suboptimality gap scales as
floor(H/2) * (1 - c) for the concatenated chain construction.

Output:
  results/exp1/gap_data.json   — all numerical results
  results/exp1/config.json     — hyperparameters
  results/exp1/gap_vs_horizon.png — empirical vs theoretical gap
"""

import argparse
import json
import os
import sys

import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sl2d.envs.chain_mdp import ChainMDP
from sl2d.policies import ChainTaskPolicy, ChainExpertPolicy
from sl2d.dp import solve_V, solve_optimal_deferral
from sl2d.baselines import myopic_deferral_rule
from sl2d.metrics import evaluate_J_exact
from sl2d.plotting import plot_gap_vs_horizon


def main():
    parser = argparse.ArgumentParser(description="Experiment 1: Chain Gap Verification")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (unused, deterministic)")
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "exp1")
    os.makedirs(out_dir, exist_ok=True)

    horizons = [2, 4, 8, 16, 32, 64]
    costs = [0.05, 0.2, 0.5]

    config = {"horizons": horizons, "costs": costs, "seed": args.seed}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    results = []
    gaps_by_c: dict[float, list[float]] = {c: [] for c in costs}
    theory_by_c: dict[float, list[float]] = {c: [] for c in costs}

    print("Experiment 1: Closed-Form Gap Verification")
    print("=" * 50)

    for H in horizons:
        for c in costs:
            mdp = ChainMDP(horizon=H, interruption_cost=c)
            task = ChainTaskPolicy()
            expert = ChainExpertPolicy()

            # Compute optimal deferral policy via DP
            V_star, V_defer_star, A_defer_star, pi_defer_star = solve_optimal_deferral(
                mdp, task, expert
            )
            J_optimal = float(V_star[mdp.initial_state()])

            # Compute myopic deferral policy
            pi_myopic = myopic_deferral_rule(mdp, task, expert)
            V_myopic = solve_V(mdp, task, pi_myopic, expert)
            J_myopic = float(V_myopic[mdp.initial_state()])

            # Theoretical prediction
            n_traps = H // 2
            gap_theory = n_traps * (1.0 - c)
            gap_empirical = J_myopic - J_optimal

            results.append({
                "H": H,
                "c": c,
                "n_traps": n_traps,
                "J_optimal": J_optimal,
                "J_myopic": J_myopic,
                "gap_empirical": gap_empirical,
                "gap_theory": gap_theory,
            })

            gaps_by_c[c].append(gap_empirical)
            theory_by_c[c].append(gap_theory)

            print(f"  H={H:3d}, c={c:.2f}: gap={gap_empirical:.6f} theory={gap_theory:.6f}")

    # Save results
    with open(os.path.join(out_dir, "gap_data.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    plot_gap_vs_horizon(horizons, gaps_by_c, theory_by_c, os.path.join(out_dir, "gap_vs_horizon.png"))

    # Sanity assertions
    print("\nRunning sanity assertions...")

    # 1. Gap matches theory to within 1e-9
    for r in results:
        assert abs(r["gap_empirical"] - r["gap_theory"]) < 1e-9, (
            f"Gap mismatch at H={r['H']}, c={r['c']}: "
            f"empirical={r['gap_empirical']}, theory={r['gap_theory']}"
        )
    print("  [PASS] All gaps match theoretical predictions to 1e-9")

    # 2. Gap -> 0 as c -> 1
    mdp_big = ChainMDP(horizon=64, interruption_cost=0.99)
    task = ChainTaskPolicy()
    expert = ChainExpertPolicy()
    V_star_big, _, _, _ = solve_optimal_deferral(mdp_big, task, expert)
    pi_myopic_big = myopic_deferral_rule(mdp_big, task, expert)
    V_myopic_big = solve_V(mdp_big, task, pi_myopic_big, expert)
    gap_c99 = V_myopic_big[0] - V_star_big[0]
    expected_c99 = (64 // 2) * (1.0 - 0.99)
    assert abs(gap_c99 - expected_c99) < 1e-9, f"Gap at c=0.99: {gap_c99}"
    assert gap_c99 < 1.0, f"Gap at c=0.99 should be small, got {gap_c99}"
    print(f"  [PASS] Gap at c=0.99, H=64: {gap_c99:.4f} (small as expected)")

    # 3. If catastrophe_loss = 0, gap is zero
    mdp_no_cat = ChainMDP(horizon=64, interruption_cost=0.2, catastrophe_loss=0.0)
    V_star_nc, _, _, _ = solve_optimal_deferral(mdp_no_cat, task, expert)
    pi_myopic_nc = myopic_deferral_rule(mdp_no_cat, task, expert)
    V_myopic_nc = solve_V(mdp_no_cat, task, pi_myopic_nc, expert)
    gap_no_cat = V_myopic_nc[0] - V_star_nc[0]
    assert abs(gap_no_cat) < 1e-9, f"Gap with no catastrophe should be 0, got {gap_no_cat}"
    print("  [PASS] Gap is 0 when catastrophe_loss = 0")

    print("\nAll assertions passed!")


if __name__ == "__main__":
    main()

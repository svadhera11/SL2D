"""Experiment 2: Tabular AC-DVH on 8x8 Gridworld.

Verifies that learned AC-DVH recovers the DP-optimal deferral policy
on a gridworld with lava traps and slip dynamics.

Uses policy iteration with inner-loop TD (sampled rollouts, exploring
starts, epsilon-random deferral for coverage). States are only updated
when visited — this is NOT batch DP.

Output:
  results/exp2/metrics.json          — all logged metrics
  results/exp2/config.json           — hyperparameters
  results/exp2/learning_curves.png   — 4-panel learning curves
  results/exp2/advantage_scatter.png — A_defer scatter at 4 checkpoints
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sl2d.envs.gridworld import GridWorld
from sl2d.policies import GreedyTaskPolicy, ShortestPathExpert
from sl2d.dp import solve_V, solve_optimal_deferral
from sl2d.baselines import myopic_deferral_rule
from sl2d.metrics import evaluate_J_exact, policy_agreement_nonterminal, advantage_scatter
from sl2d.actor_critic import train_tabular_acdvh, get_deferral_prob
from sl2d.plotting import plot_learning_curves, plot_advantage_scatter


def main():
    parser = argparse.ArgumentParser(description="Experiment 2: Gridworld AC-DVH")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed")
    parser.add_argument("--n-seeds", type=int, default=5, help="Number of seeds")
    parser.add_argument("--env-seed", type=int, default=8, help="Gridworld layout seed")
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "exp2")
    os.makedirs(out_dir, exist_ok=True)

    config = {
        "seed": args.seed,
        "n_seeds": args.n_seeds,
        "env_seed": args.env_seed,
        "horizon": 20,
        "interruption_cost": 0.1,
        "slip_prob": 0.1,
        "step_penalty": 0.02,
        "n_lava": 8,
        "n_outer": 15,
        "n_inner": 50000,
        "lr": 0.005,
        "epsilon_defer": 0.2,
        "gamma": 1.0,
        "method": "policy_iteration_with_td",
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("Experiment 2: Tabular AC-DVH on Gridworld")
    print("=" * 50)

    mdp = GridWorld(
        horizon=config["horizon"],
        interruption_cost=config["interruption_cost"],
        slip_prob=config["slip_prob"],
        step_penalty=config["step_penalty"],
        n_lava=config["n_lava"],
        env_seed=config["env_seed"],
    )
    task = GreedyTaskPolicy(mdp)
    expert = ShortestPathExpert(mdp)

    print(f"  Lava cells: {mdp.lava_cells}")
    print(f"  Grid: {mdp.rows}x{mdp.cols}, H={mdp.horizon}, c={mdp.interruption_cost}")

    # DP ground truth
    print("\nComputing DP ground truth...")
    V_star, V_defer_star, A_defer_star, pi_defer_star = solve_optimal_deferral(mdp, task, expert)
    J_star = float(V_star[mdp.initial_state()])
    J_never = evaluate_J_exact(mdp, task, np.zeros(mdp.n_states), expert)

    pi_myopic = myopic_deferral_rule(mdp, task, expert)
    J_myopic = float(solve_V(mdp, task, pi_myopic, expert)[mdp.initial_state()])

    print(f"  J_star (oracle)  = {J_star:.4f}")
    print(f"  J_never_defer    = {J_never:.4f}")
    print(f"  J_myopic         = {J_myopic:.4f}")

    assert J_star < J_never - 0.01, (
        f"Pre-flight failed: oracle ({J_star:.4f}) not better than never-defer ({J_never:.4f})"
    )
    print("  [PASS] Pre-flight: oracle beats never-defer")

    nonterminal = np.array([not mdp.is_terminal(s) for s in range(mdp.n_states)])

    # Training across seeds
    rng_master = np.random.default_rng(args.seed)
    seed_rngs = rng_master.spawn(args.n_seeds)

    print(f"\nTraining AC-DVH (policy iteration + TD): {args.n_seeds} seeds...")

    all_results = []
    checkpoint_fracs = [0.01, 0.10, 0.50, 1.00]

    for seed_idx in range(args.n_seeds):
        print(f"\n  Seed {seed_idx + 1}/{args.n_seeds}")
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
            log_every=1,
            V_star=V_star,
            V_defer_star=V_defer_star,
            pi_defer_star=pi_defer_star,
            checkpoint_fracs=checkpoint_fracs,
        )
        all_results.append(result)
        final_J = result["J_realized"][-1]
        final_agree = result["policy_agreement"][-1]
        print(f"    Final J={final_J:.4f}, agreement={final_agree:.4f}")

    # Aggregate metrics
    # Align to same number of log entries (pad shorter runs)
    max_len = max(len(r["episodes"]) for r in all_results)
    for r in all_results:
        while len(r["episodes"]) < max_len:
            r["episodes"].append(r["episodes"][-1])
            r["J_realized"].append(r["J_realized"][-1])
            r["deferral_rate"].append(r["deferral_rate"][-1])
            for key in ["V_linf_error", "V_defer_linf_error", "policy_agreement"]:
                if key in r:
                    r[key].append(r[key][-1])

    episodes = all_results[0]["episodes"]
    agg = {
        "episodes": episodes,
        "V_linf_error": [r["V_linf_error"] for r in all_results],
        "V_defer_linf_error": [r["V_defer_linf_error"] for r in all_results],
        "policy_agreement": [r["policy_agreement"] for r in all_results],
        "J_realized": [r["J_realized"] for r in all_results],
    }

    # Plot learning curves
    print("\nGenerating plots...")
    plot_learning_curves(agg, J_star, J_myopic, os.path.join(out_dir, "learning_curves.png"))

    # Advantage scatter at checkpoints (first seed)
    snapshots = all_results[0]["A_defer_snapshots"]
    n_snaps = min(4, len(snapshots))
    A_checkpoints = [snapshots[i][1] for i in range(n_snaps)]
    checkpoint_labels = [f"{int(f*100)}%" for f in checkpoint_fracs[:n_snaps]]
    r2_values = []
    for A_learned in A_checkpoints:
        stats = advantage_scatter(A_learned, A_defer_star, mask=nonterminal)
        r2_values.append(stats["R2"])
    # Pad to 4 if needed
    while len(A_checkpoints) < 4:
        A_checkpoints.append(A_checkpoints[-1])
        checkpoint_labels.append(checkpoint_labels[-1])
        r2_values.append(r2_values[-1])

    plot_advantage_scatter(
        A_checkpoints, A_defer_star, checkpoint_labels, r2_values,
        nonterminal, os.path.join(out_dir, "advantage_scatter.png"),
    )

    # Save metrics
    metrics_out = {
        "J_star": J_star,
        "J_never_defer": J_never,
        "J_myopic": J_myopic,
        "episodes": episodes,
        "per_seed": [],
    }
    for i, r in enumerate(all_results):
        seed_metrics = {
            "seed": i,
            "final_J": r["J_realized"][-1],
            "final_policy_agreement": r["policy_agreement"][-1],
            "J_realized": r["J_realized"],
            "policy_agreement": r["policy_agreement"],
        }
        metrics_out["per_seed"].append(seed_metrics)

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics_out, f, indent=2)

    # Success criteria
    print("\nChecking success criteria...")
    final_Js = [r["J_realized"][-1] for r in all_results]
    final_agrees = [r["policy_agreement"][-1] for r in all_results]
    mean_J = np.mean(final_Js)
    mean_agree = np.mean(final_agrees)

    print(f"  Mean J_realized:       {mean_J:.4f} (need <= {1.05 * J_star:.4f})")
    print(f"  Mean policy agreement: {mean_agree:.4f} (need >= 0.80)")
    print(f"  J_star:                {J_star:.4f}")
    print(f"  J_never_defer:         {J_never:.4f}")

    failures = []
    if mean_J > 1.05 * J_star:
        failures.append(f"J_realized {mean_J:.4f} > 1.05 * J_star = {1.05 * J_star:.4f}")
    if mean_J >= J_never:
        failures.append(f"J_realized {mean_J:.4f} >= J_never_defer {J_never:.4f}")
    if mean_agree < 0.80:
        failures.append(f"Policy agreement {mean_agree:.4f} < 0.80")

    if failures:
        print("\n  FAILED criteria:")
        for f in failures:
            print(f"    - {f}")
        sys.exit(2)
    else:
        print("\n  [PASS] All success criteria met!")


if __name__ == "__main__":
    main()

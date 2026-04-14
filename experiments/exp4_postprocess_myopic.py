"""Post-process Experiment 4: SL2D-PI vs Myopic (single-step L2D) head-to-head.

In tabular settings with a fixed task policy, trained single-step L2D
(Mozannar-Sontag surrogate) converges to the analytical myopic threshold
rule as sample size grows. We therefore use the analytical myopic rule
as the single-step L2D baseline, representing its asymptotic performance.

Output:
  results/exp4/myopic_comparison.json — head-to-head results
  stdout — summary table
"""

import json
import os
import sys
from collections import defaultdict

import numpy as np


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exp4_dir = os.path.join(base_dir, "results", "exp4")
    metrics_path = os.path.join(exp4_dir, "per_run_metrics.json")

    with open(metrics_path) as f:
        all_runs = json.load(f)

    # Group PI runs by environment
    env_data = defaultdict(lambda: {"J_learned_list": []})
    for run in all_runs:
        if run["algorithm"] != "PI":
            continue
        key = (run["c"], run["n_lava"], run["env_seed"])
        env_data[key]["J_learned_list"].append(run["J_learned"])
        # These are the same across seeds for a given env
        env_data[key]["J_myopic"] = run["J_myopic"]
        env_data[key]["J_star"] = run["J_star"]
        env_data[key]["J_never"] = run["J_never"]
        env_data[key]["c"] = run["c"]
        env_data[key]["n_lava"] = run["n_lava"]
        env_data[key]["env_seed"] = run["env_seed"]

    # Head-to-head comparison
    sl2d_better = 0
    myopic_better = 0
    ties = 0
    myopic_worse_than_never = 0
    gaps = []
    per_env = []

    for key, data in sorted(env_data.items()):
        J_pi_mean = float(np.mean(data["J_learned_list"]))
        J_myopic = data["J_myopic"]
        J_never = data["J_never"]
        J_star = data["J_star"]

        gap = J_myopic - J_pi_mean  # positive = SL2D better (lower loss)

        if J_pi_mean < J_myopic - 1e-6:
            sl2d_better += 1
            result = "SL2D"
        elif J_myopic < J_pi_mean - 1e-6:
            myopic_better += 1
            result = "Myopic"
        else:
            ties += 1
            result = "Tie"

        if J_myopic > J_never + 1e-6:
            myopic_worse_than_never += 1

        gaps.append(gap)
        per_env.append({
            "c": data["c"],
            "n_lava": data["n_lava"],
            "env_seed": data["env_seed"],
            "J_pi_mean": J_pi_mean,
            "J_myopic": J_myopic,
            "J_star": J_star,
            "J_never": J_never,
            "gap_myopic_minus_pi": gap,
            "winner": result,
            "myopic_worse_than_never": J_myopic > J_never + 1e-6,
        })

    n_envs = len(env_data)
    gaps = np.array(gaps)

    # Summary
    summary = {
        "n_environments": n_envs,
        "sl2d_strictly_better": sl2d_better,
        "myopic_strictly_better": myopic_better,
        "ties": ties,
        "sl2d_win_rate": sl2d_better / n_envs,
        "myopic_worse_than_never_defer": myopic_worse_than_never,
        "myopic_worse_than_never_frac": myopic_worse_than_never / n_envs,
        "gap_mean": float(np.mean(gaps)),
        "gap_std": float(np.std(gaps)),
        "gap_median": float(np.median(gaps)),
        "gap_min": float(np.min(gaps)),
        "gap_max": float(np.max(gaps)),
        "per_env": per_env,
    }

    out_path = os.path.join(exp4_dir, "myopic_comparison.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Print summary
    print("=" * 60)
    print("SL2D-PI vs Myopic (Single-Step L2D) Head-to-Head")
    print("=" * 60)
    print(f"\nEnvironments: {n_envs}")
    print(f"\n  SL2D-PI strictly better:  {sl2d_better}/{n_envs} ({100*sl2d_better/n_envs:.0f}%)")
    print(f"  Myopic strictly better:   {myopic_better}/{n_envs} ({100*myopic_better/n_envs:.0f}%)")
    print(f"  Ties:                     {ties}/{n_envs} ({100*ties/n_envs:.0f}%)")
    print(f"\n  J_myopic - J_PI (mean):   {np.mean(gaps):.4f} +/- {np.std(gaps):.4f}")
    print(f"  J_myopic - J_PI (median): {np.median(gaps):.4f}")
    print(f"  J_myopic - J_PI (range):  [{np.min(gaps):.4f}, {np.max(gaps):.4f}]")
    print(f"\n  Myopic worse than never deferring: {myopic_worse_than_never}/{n_envs} ({100*myopic_worse_than_never/n_envs:.0f}%)")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

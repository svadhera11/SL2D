"""Post-process Experiment 4: Re-evaluate with non-stationary DP oracle.

Computes the true finite-horizon optimum (time-indexed deferral policy) for
each Exp 4 environment. Re-reports fraction_captured relative to this ceiling,
which eliminates the fraction > 1.0 artifact from stationary PI suboptimality.

Output:
  results/exp4/nonstationary_comparison.json
"""

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sl2d.envs.gridworld import GridWorld
from sl2d.policies import GreedyTaskPolicy, ShortestPathExpert
from sl2d.dp import (
    solve_optimal_deferral_finite,
    solve_optimal_deferral_nonstationary,
    solve_V_finite,
)


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exp4_dir = os.path.join(base_dir, "results", "exp4")
    metrics_path = os.path.join(exp4_dir, "per_run_metrics.json")

    with open(metrics_path) as f:
        all_runs = json.load(f)

    # Get unique environments and extract J_myopic
    env_keys = set()
    env_J_myopic = {}
    for run in all_runs:
        key = (run["c"], run["n_lava"], run["env_seed"])
        env_keys.add(key)
        env_J_myopic[key] = run["J_myopic"]

    # Compute non-stationary oracle for each environment
    oracle_cache = {}
    for c, n_lava, env_seed in sorted(env_keys):
        mdp = GridWorld(
            horizon=20, interruption_cost=c, n_lava=n_lava, env_seed=env_seed,
            slip_prob=0.1, step_penalty=0.02,
        )
        task = GreedyTaskPolicy(mdp)
        expert = ShortestPathExpert(mdp)
        s0 = mdp.initial_state()

        # Non-stationary optimum
        V_ns, _, _, pi_ns = solve_optimal_deferral_nonstationary(mdp, task, expert)
        J_star_ns = float(V_ns[0, s0])

        # Stationary finite-horizon optimum (for comparison)
        V_stat, _, _, _ = solve_optimal_deferral_finite(mdp, task, expert)
        J_star_fh = float(V_stat[s0])

        # Never-defer finite-horizon
        pi_never = np.zeros(mdp.n_states)
        V_never = solve_V_finite(mdp, task, pi_never, expert)
        J_never_fh = float(V_never[s0])

        oracle_cache[(c, n_lava, env_seed)] = {
            "J_star_nonstat": J_star_ns,
            "J_star_fh": J_star_fh,
            "J_never_fh": J_never_fh,
            "stationarity_gap": J_star_fh - J_star_ns,
        }

    # Re-evaluate all runs with both ceilings
    violations = 0
    updated_runs = []
    per_env_stats = []

    # Collect per-algorithm, per-env fractions for the side-by-side table
    algo_env_fracs_stat = defaultdict(lambda: defaultdict(list))   # algo -> env_key -> [frac]
    algo_env_fracs_ns = defaultdict(lambda: defaultdict(list))

    for run in all_runs:
        key = (run["c"], run["n_lava"], run["env_seed"])
        oracle = oracle_cache[key]

        # Fraction vs non-stationary ceiling
        margin_ns = oracle["J_never_fh"] - oracle["J_star_nonstat"]
        if margin_ns > 1e-10:
            frac_ns = (oracle["J_never_fh"] - run["J_learned"]) / margin_ns
        else:
            frac_ns = 1.0

        # Fraction vs stationary ceiling
        margin_stat = oracle["J_never_fh"] - oracle["J_star_fh"]
        if margin_stat > 1e-10:
            frac_stat = (oracle["J_never_fh"] - run["J_learned"]) / margin_stat
        else:
            frac_stat = 1.0

        if frac_ns > 1.0 + 1e-6:
            violations += 1

        updated_runs.append({
            **run,
            "J_star_nonstat": oracle["J_star_nonstat"],
            "fraction_captured_nonstat": frac_ns,
            "fraction_captured_stat": frac_stat,
            "stationarity_gap": oracle["stationarity_gap"],
        })

        algo_env_fracs_ns[run["algorithm"]][key].append(frac_ns)
        algo_env_fracs_stat[run["algorithm"]][key].append(frac_stat)

    # Per-environment summary
    stationarity_gaps = []
    stationarity_gap_fracs = []
    for key in sorted(env_keys):
        oracle = oracle_cache[key]
        margin_ns = oracle["J_never_fh"] - oracle["J_star_nonstat"]
        stat_gap_frac = oracle["stationarity_gap"] / margin_ns if margin_ns > 1e-10 else 0.0
        stationarity_gaps.append(oracle["stationarity_gap"])
        stationarity_gap_fracs.append(stat_gap_frac)

        per_env_stats.append({
            "c": key[0],
            "n_lava": key[1],
            "env_seed": key[2],
            "J_star_fh": oracle["J_star_fh"],
            "J_star_nonstat": oracle["J_star_nonstat"],
            "J_never_fh": oracle["J_never_fh"],
            "stationarity_gap": oracle["stationarity_gap"],
            "stationarity_gap_frac": stat_gap_frac,
        })

    stationarity_gaps = np.array(stationarity_gaps)
    stationarity_gap_fracs = np.array(stationarity_gap_fracs)

    # Compute per-algorithm summary fractions (mean across env means)
    algo_summary = {}
    for algo in ["PI", "SIM"]:
        if algo not in algo_env_fracs_ns:
            continue
        env_mean_ns = [np.mean(v) for v in algo_env_fracs_ns[algo].values()]
        algo_summary[algo] = {
            "frac_ns_mean": float(np.mean(env_mean_ns)),
            "frac_ns_std": float(np.std(env_mean_ns)),
        }

    # Oracle's fraction vs non-stationary ceiling = 1 - stationarity_gap_frac
    oracle_frac_ns = 1.0 - stationarity_gap_fracs  # per-env

    # Myopic fraction vs non-stationary ceiling
    myopic_fracs_ns = []
    for key in sorted(env_keys):
        oracle = oracle_cache[key]
        margin_ns = oracle["J_never_fh"] - oracle["J_star_nonstat"]
        J_myopic = env_J_myopic[key]
        if margin_ns > 1e-10:
            myopic_fracs_ns.append((oracle["J_never_fh"] - J_myopic) / margin_ns)
        else:
            myopic_fracs_ns.append(0.0)
    myopic_fracs_ns = np.array(myopic_fracs_ns)

    result = {
        "n_environments": len(env_keys),
        "fraction_captured_violations": violations,
        "stationarity_gap_mean": float(np.mean(stationarity_gaps)),
        "stationarity_gap_std": float(np.std(stationarity_gaps)),
        "stationarity_gap_max": float(np.max(stationarity_gaps)),
        "stationarity_gap_frac_mean": float(np.mean(stationarity_gap_fracs)),
        "stationarity_gap_frac_std": float(np.std(stationarity_gap_fracs)),
        "stationarity_gap_frac_max": float(np.max(stationarity_gap_fracs)),
        "oracle_frac_ns_mean": float(np.mean(oracle_frac_ns)),
        "myopic_frac_ns_mean": float(np.mean(myopic_fracs_ns)),
        "myopic_frac_ns_std": float(np.std(myopic_fracs_ns)),
        "algo_summary": algo_summary,
        "per_env": per_env_stats,
    }

    out_path = os.path.join(exp4_dir, "nonstationary_comparison.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    # Print summary
    print("=" * 60)
    print("Non-Stationary Oracle Re-evaluation")
    print("=" * 60)
    print(f"\nEnvironments: {len(env_keys)}")
    print(f"fraction_captured_nonstat > 1.0 violations: {violations}")
    print(f"\nStationarity gap (J_stat - J_nonstat):")
    print(f"  Mean: {np.mean(stationarity_gaps):.4f} +/- {np.std(stationarity_gaps):.4f}")
    print(f"  Max:  {np.max(stationarity_gaps):.4f}")
    print(f"\nAs fraction of margin:")
    print(f"  Mean: {100*np.mean(stationarity_gap_fracs):.1f}% +/- {100*np.std(stationarity_gap_fracs):.1f}%")
    print(f"  Max:  {100*np.max(stationarity_gap_fracs):.1f}%")

    # Summary table: fraction of non-stationary optimum captured
    print(f"\n{'':=<60}")
    print("Fraction of non-stationary optimum captured (mean over 43 envs)")
    print(f"{'':=<60}")
    print(f"{'Policy':<30} {'frac_captured':>15}")
    print(f"{'-'*30} {'-'*15}")
    print(f"{'Oracle (best stationary PI)':<30} {np.mean(oracle_frac_ns):>15.3f}")
    for algo in ["PI", "SIM"]:
        if algo in algo_summary:
            s = algo_summary[algo]
            label = f"SL2D-{algo} (learned)"
            print(f"{label:<30} {s['frac_ns_mean']:>15.3f}")
    print(f"{'Myopic L2D':<30} {np.mean(myopic_fracs_ns):>15.3f}")
    print(f"{'Never-defer':<30} {'0.000':>15}")

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

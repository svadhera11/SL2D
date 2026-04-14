"""Experiment 7: Held-out Hyperparameter Tuning (Test Phase).

Loads best hyperparameters from the tune phase, evaluates both algorithms
on the disjoint test set with 5 seeds, and reports final results with
paired significance testing.

Parallelized with ProcessPoolExecutor.

Output:
  results/exp7/test_results.json      — per-run metrics on test set
  results/exp7/test_summary.json      — aggregate results + significance
  results/exp7/test_distribution.png  — histogram of fraction_captured
  results/exp7/paired_comparison.png  — PI vs SIM paired scatter
"""

import argparse
import json
import multiprocessing
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sl2d.plotting import plot_distribution, plot_pairwise_scatter


# =====================================================================
# Top-level functions for multiprocessing
# =====================================================================

def compute_one_oracle(env_spec):
    """Compute DP oracle for one test environment."""
    from sl2d.envs.gridworld import GridWorld
    from sl2d.policies import GreedyTaskPolicy, ShortestPathExpert
    from sl2d.dp import solve_optimal_deferral, solve_optimal_deferral_nonstationary
    from sl2d.metrics import evaluate_J_exact

    config = env_spec["config"]
    mdp = GridWorld(
        horizon=config["horizon"], interruption_cost=env_spec["c"],
        slip_prob=config["slip_prob"], step_penalty=config["step_penalty"],
        n_lava=env_spec["n_lava"], env_seed=env_spec["env_seed"],
    )
    task = GreedyTaskPolicy(mdp)
    expert = ShortestPathExpert(mdp)
    s0 = mdp.initial_state()

    V_star, _, _, _ = solve_optimal_deferral(mdp, task, expert)
    J_star = float(V_star[s0])
    J_never = evaluate_J_exact(mdp, task, np.zeros(mdp.n_states), expert)

    V_ns, _, _, _ = solve_optimal_deferral_nonstationary(mdp, task, expert)
    J_star_ns = float(V_ns[0, s0])

    return {
        **{k: env_spec[k] for k in ["c", "n_lava", "env_seed"]},
        "J_star": J_star, "J_never": J_never, "J_star_nonstat": J_star_ns,
        "margin_ns": J_never - J_star_ns,
    }


def train_one_test(task_spec):
    """Run one test training configuration."""
    from sl2d.envs.gridworld import GridWorld
    from sl2d.policies import GreedyTaskPolicy, ShortestPathExpert
    from sl2d.metrics import evaluate_J_exact
    from sl2d.actor_critic import train_tabular_acdvh, train_tabular_acdvh_simultaneous

    config = task_spec["config"]
    env_info = task_spec["env_info"]
    algo_name = task_spec["algorithm"]
    hp = task_spec["hparams"]
    seed_seq = task_spec["seed_sequence"]

    c, n_lava, env_seed = env_info["c"], env_info["n_lava"], env_info["env_seed"]
    mdp = GridWorld(
        horizon=config["horizon"], interruption_cost=c,
        slip_prob=config["slip_prob"], step_penalty=config["step_penalty"],
        n_lava=n_lava, env_seed=env_seed,
    )
    task = GreedyTaskPolicy(mdp)
    expert = ShortestPathExpert(mdp)
    rng = np.random.default_rng(seed_seq)

    if algo_name == "PI":
        result = train_tabular_acdvh(
            mdp, task, expert,
            n_outer=config["pi_n_outer"], n_inner=config["pi_n_inner"],
            lr=hp["lr"], epsilon_defer=hp["epsilon_defer"],
            gamma=config["gamma"], rng=rng,
        )
    else:
        result = train_tabular_acdvh_simultaneous(
            mdp, task, expert,
            n_episodes=config["sim_n_episodes"],
            lr_V=hp["lr"], lr_V_defer=hp["lr"],
            tau_start=config["sim_tau_start"], tau_end=config["sim_tau_end"],
            epsilon_defer=hp["epsilon_defer"],
            gamma=config["gamma"], rng=rng,
        )

    pi_learned = np.where(result["V_defer_final"] - result["V_final"] < 0, 1.0, 0.0)
    for s in range(mdp.n_states):
        if mdp.is_terminal(s):
            pi_learned[s] = 0.0

    J_learned = evaluate_J_exact(mdp, task, pi_learned, expert)
    margin_ns = env_info["margin_ns"]
    frac_ns = (env_info["J_never"] - J_learned) / margin_ns if margin_ns > 1e-10 else 1.0

    return {
        "c": c, "n_lava": n_lava, "env_seed": env_seed,
        "algorithm": algo_name, "seed": task_spec["seed_idx"],
        "J_learned": float(J_learned),
        "J_star": env_info["J_star"],
        "J_never": env_info["J_never"],
        "J_star_nonstat": env_info["J_star_nonstat"],
        "fraction_captured_nonstat": float(frac_ns),
    }


# =====================================================================
# Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Experiment 7: Test Phase")
    parser.add_argument("--seed", type=int, default=100, help="Base seed (different from tune)")
    parser.add_argument("--n-seeds", type=int, default=5, help="Seeds per (env, algo)")
    parser.add_argument("--serial", action="store_true", help="Run sequentially")
    parser.add_argument("--max-workers", type=int, default=None)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(base_dir, "results", "exp7")
    max_workers = args.max_workers or max(1, multiprocessing.cpu_count() - 1)

    with open(os.path.join(out_dir, "best_hparams.json")) as f:
        best_hparams = json.load(f)
    with open(os.path.join(out_dir, "env_split.json")) as f:
        split = json.load(f)

    test_env_specs = split["test"]
    print("Experiment 7: Test Phase")
    print("=" * 60)
    print(f"  Test environments: {len(test_env_specs)}")
    print(f"  PI hparams: {best_hparams['PI']}")
    print(f"  SIM hparams: {best_hparams['SIM']}")
    print(f"  Parallelism: {'serial' if args.serial else f'{max_workers} workers'}")

    config = {
        "horizon": 20, "slip_prob": 0.1, "step_penalty": 0.02, "gamma": 1.0,
        "pi_n_outer": 15, "pi_n_inner": 50000,
        "sim_n_episodes": 200000, "sim_tau_start": 3.0, "sim_tau_end": 0.05,
    }

    # Compute oracles (parallel)
    print("\nComputing oracles...")
    t0 = time.time()
    oracle_specs = [{**spec, "config": config} for spec in test_env_specs]

    if args.serial:
        test_envs = [compute_one_oracle(s) for s in oracle_specs]
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            test_envs = list(executor.map(compute_one_oracle, oracle_specs))
    print(f"  {len(test_envs)} oracles in {time.time()-t0:.1f}s")

    # Build task list
    master_ss = np.random.SeedSequence(args.seed)
    tasks = []
    for env_info in test_envs:
        for algo_name in ["PI", "SIM"]:
            for seed_idx in range(args.n_seeds):
                tasks.append({
                    "config": config,
                    "env_info": env_info,
                    "algorithm": algo_name,
                    "hparams": best_hparams[algo_name],
                    "seed_idx": seed_idx,
                    "seed_sequence": master_ss.spawn(1)[0],
                })

    total_runs = len(tasks)
    print(f"\nTraining ({len(test_envs)} envs x 2 algos x {args.n_seeds} seeds = {total_runs} runs)")

    t_start = time.time()
    all_runs = []
    completed = 0

    if args.serial:
        for t in tasks:
            all_runs.append(train_one_test(t))
            completed += 1
            if completed % 10 == 0:
                elapsed = time.time() - t_start
                eta = elapsed / completed * (total_runs - completed)
                print(f"  [{completed}/{total_runs}] [{elapsed/60:.0f}m, ~{eta/60:.0f}m left]")
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(train_one_test, t): t for t in tasks}
            for future in as_completed(futures):
                all_runs.append(future.result())
                completed += 1
                if completed % 20 == 0 or completed == total_runs:
                    elapsed = time.time() - t_start
                    eta = elapsed / completed * (total_runs - completed) if completed < total_runs else 0
                    print(f"  [{completed}/{total_runs}] [{elapsed/60:.0f}m, ~{eta/60:.0f}m left]")

    with open(os.path.join(out_dir, "test_results.json"), "w") as f:
        json.dump(all_runs, f, indent=2)

    # Aggregate
    env_means = defaultdict(lambda: {"PI": [], "SIM": []})
    for run in all_runs:
        key = (run["c"], run["n_lava"], run["env_seed"])
        env_means[key][run["algorithm"]].append(run["J_learned"])

    pi_means, sim_means = [], []
    pi_fracs, sim_fracs = [], []
    j_diffs = []

    for key in sorted(env_means.keys()):
        pi_j = np.mean(env_means[key]["PI"])
        sim_j = np.mean(env_means[key]["SIM"])
        pi_means.append(pi_j)
        sim_means.append(sim_j)
        j_diffs.append(pi_j - sim_j)

        env_info = next(e for e in test_envs if (e["c"], e["n_lava"], e["env_seed"]) == key)
        margin_ns = env_info["margin_ns"]
        if margin_ns > 1e-10:
            pi_fracs.append((env_info["J_never"] - pi_j) / margin_ns)
            sim_fracs.append((env_info["J_never"] - sim_j) / margin_ns)

    pi_means = np.array(pi_means)
    sim_means = np.array(sim_means)
    j_diffs = np.array(j_diffs)
    pi_fracs = np.array(pi_fracs)
    sim_fracs = np.array(sim_fracs)

    pi_better = int(np.sum(pi_means < sim_means - 1e-6))
    sim_better = int(np.sum(sim_means < pi_means - 1e-6))
    ties = len(pi_means) - pi_better - sim_better

    try:
        wilcoxon_stat, wilcoxon_p = scipy_stats.wilcoxon(j_diffs, alternative='two-sided')
    except ValueError:
        wilcoxon_stat, wilcoxon_p = float("nan"), float("nan")

    r2 = float(np.corrcoef(pi_means, sim_means)[0, 1] ** 2)
    spearman = float(scipy_stats.spearmanr(pi_means, sim_means).statistic)

    mean_diff = float(np.mean(j_diffs))
    se_diff = float(np.std(j_diffs, ddof=1) / np.sqrt(len(j_diffs)))
    ci_95 = (mean_diff - 1.96 * se_diff, mean_diff + 1.96 * se_diff)

    summary = {
        "n_test_envs": len(env_means),
        "n_seeds": args.n_seeds,
        "best_hparams": best_hparams,
        "pi_better": pi_better,
        "sim_better": sim_better,
        "ties": ties,
        "mean_j_diff_pi_minus_sim": mean_diff,
        "ci_95_low": ci_95[0],
        "ci_95_high": ci_95[1],
        "wilcoxon_statistic": float(wilcoxon_stat),
        "wilcoxon_p_value": float(wilcoxon_p),
        "pairwise_r2": r2,
        "pairwise_spearman": spearman,
        "pi_fraction_captured_mean": float(np.mean(pi_fracs)),
        "pi_fraction_captured_std": float(np.std(pi_fracs)),
        "sim_fraction_captured_mean": float(np.mean(sim_fracs)),
        "sim_fraction_captured_std": float(np.std(sim_fracs)),
        "exp4_default_hparams": {"lr": 0.005, "epsilon_defer": 0.2},
        "pi_tuned_matches_default": (
            best_hparams["PI"]["lr"] == 0.005 and best_hparams["PI"]["epsilon_defer"] == 0.2
        ),
    }

    with open(os.path.join(out_dir, "test_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_distribution(
        pi_fracs, sim_fracs,
        n_envs=len(env_means), n_seeds=args.n_seeds,
        save_path=os.path.join(out_dir, "test_distribution.png"),
        xlabel="fraction_captured (non-stationary oracle)",
    )
    plot_pairwise_scatter(
        pi_means, sim_means, r2, spearman,
        save_path=os.path.join(out_dir, "paired_comparison.png"),
    )

    n = len(env_means)
    print("\n" + "=" * 60)
    print("Test Set Results (tuned hyperparameters)")
    print("=" * 60)
    print(f"\nPI hparams: {best_hparams['PI']}")
    print(f"SIM hparams: {best_hparams['SIM']}")
    print(f"Exp 4 defaults: lr=0.005, eps=0.2")
    print(f"PI tuned matches default: {summary['pi_tuned_matches_default']}")
    print(f"\nHead-to-head ({n} test envs, {args.n_seeds} seeds):")
    print(f"  PI strictly better:  {pi_better}/{n} ({100*pi_better/n:.0f}%)")
    print(f"  SIM strictly better: {sim_better}/{n} ({100*sim_better/n:.0f}%)")
    print(f"  Ties:                {ties}/{n} ({100*ties/n:.0f}%)")
    print(f"\n  Mean J diff (PI - SIM): {mean_diff:.4f} [{ci_95[0]:.4f}, {ci_95[1]:.4f}]")
    print(f"  Wilcoxon p-value: {wilcoxon_p:.4f}")
    print(f"\n  PI frac_captured:  {np.mean(pi_fracs):.3f} +/- {np.std(pi_fracs):.3f}")
    print(f"  SIM frac_captured: {np.mean(sim_fracs):.3f} +/- {np.std(sim_fracs):.3f}")

    elapsed = time.time() - t_start
    print(f"\nCompleted in {elapsed/60:.0f}m")
    print(f"Saved to {out_dir}/")


if __name__ == "__main__":
    main()

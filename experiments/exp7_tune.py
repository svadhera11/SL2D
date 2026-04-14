"""Experiment 7: Held-out Hyperparameter Tuning (Tune Phase).

Sweeps lr x epsilon_defer on a disjoint tune set of environments, selects
the best hyperparameters for PI and SIM, and saves them for the test phase.

Parallelized with ProcessPoolExecutor for ~8x speedup on multi-core machines.

Output:
  results/exp7/best_hparams.json  — selected hyperparameters
  results/exp7/tune_sweep.json    — full sweep results
  results/exp7/env_split.json     — tune/test environment split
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

# Must be importable by workers — ensure sl2d is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =====================================================================
# Top-level functions for multiprocessing (must be picklable)
# =====================================================================

def compute_one_oracle(env_spec):
    """Compute DP oracle for one candidate environment. Returns dict or None."""
    from sl2d.envs.gridworld import GridWorld
    from sl2d.policies import GreedyTaskPolicy, ShortestPathExpert
    from sl2d.dp import solve_optimal_deferral, solve_optimal_deferral_nonstationary
    from sl2d.baselines import myopic_deferral_rule
    from sl2d.metrics import evaluate_J_exact

    c, n_lava, env_seed = env_spec["c"], env_spec["n_lava"], env_spec["env_seed"]
    config = env_spec["config"]

    mdp = GridWorld(
        horizon=config["horizon"], interruption_cost=c,
        slip_prob=config["slip_prob"], step_penalty=config["step_penalty"],
        n_lava=n_lava, env_seed=env_seed,
    )
    task = GreedyTaskPolicy(mdp)
    expert = ShortestPathExpert(mdp)

    V_star, _, _, pi_defer_star = solve_optimal_deferral(mdp, task, expert)
    J_star = float(V_star[mdp.initial_state()])
    J_never = evaluate_J_exact(mdp, task, np.zeros(mdp.n_states), expert)
    pi_myopic = myopic_deferral_rule(mdp, task, expert)

    nt = np.array([not mdp.is_terminal(s) for s in range(mdp.n_states)])
    n_nt = int(nt.sum())
    n_oracle_defer = int(np.sum(pi_defer_star > 0.5))
    n_disagree = int(np.sum(nt & (pi_defer_star != pi_myopic)))
    margin = J_never - J_star

    if margin < 0.1 or n_oracle_defer > 0.7 * n_nt or n_disagree < 5:
        return None

    V_ns, _, _, _ = solve_optimal_deferral_nonstationary(mdp, task, expert)
    J_star_ns = float(V_ns[0, mdp.initial_state()])

    return {
        "c": c, "n_lava": n_lava, "env_seed": env_seed,
        "J_star": J_star, "J_never": J_never, "J_star_nonstat": J_star_ns,
        "margin": margin, "margin_ns": J_never - J_star_ns,
    }


def train_one_config(task_spec):
    """Run one training configuration. Returns metrics dict."""
    from sl2d.envs.gridworld import GridWorld
    from sl2d.policies import GreedyTaskPolicy, ShortestPathExpert
    from sl2d.metrics import evaluate_J_exact
    from sl2d.actor_critic import train_tabular_acdvh, train_tabular_acdvh_simultaneous

    config = task_spec["config"]
    env_info = task_spec["env_info"]
    algo_name = task_spec["algorithm"]
    lr = task_spec["lr"]
    eps = task_spec["epsilon_defer"]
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
            n_outer=config["pi_n_outer"],
            n_inner=config["pi_n_inner"],
            lr=lr, epsilon_defer=eps,
            gamma=config["gamma"], rng=rng,
        )
    else:
        result = train_tabular_acdvh_simultaneous(
            mdp, task, expert,
            n_episodes=config["sim_n_episodes"],
            lr_V=lr, lr_V_defer=lr,
            tau_start=config["sim_tau_start"],
            tau_end=config["sim_tau_end"],
            epsilon_defer=eps,
            gamma=config["gamma"], rng=rng,
        )

    pi_learned = np.where(
        result["V_defer_final"] - result["V_final"] < 0, 1.0, 0.0
    )
    for s in range(mdp.n_states):
        if mdp.is_terminal(s):
            pi_learned[s] = 0.0

    J_learned = evaluate_J_exact(mdp, task, pi_learned, expert)
    margin_ns = env_info["margin_ns"]
    frac_ns = (env_info["J_never"] - J_learned) / margin_ns if margin_ns > 1e-10 else 1.0

    return {
        "lr": lr, "epsilon_defer": eps,
        "algorithm": algo_name, "seed": task_spec["seed_idx"],
        "c": c, "n_lava": n_lava, "env_seed": env_seed,
        "J_learned": float(J_learned),
        "fraction_captured_nonstat": float(frac_ns),
    }


# =====================================================================
# Environment split
# =====================================================================

def split_envs(envs, seed=42):
    """Stratified split: ~47% tune, ~53% test, balanced across (c, n_lava)."""
    rng = np.random.default_rng(seed)
    cells = defaultdict(list)
    for env in envs:
        cells[(env["c"], env["n_lava"])].append(env)

    tune, test = [], []
    for key in sorted(cells.keys()):
        cell_envs = cells[key]
        rng.shuffle(cell_envs)
        n_tune = max(1, len(cell_envs) * 47 // 100)
        tune.extend(cell_envs[:n_tune])
        test.extend(cell_envs[n_tune:])

    return tune, test


# =====================================================================
# Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Experiment 7: Hyperparameter Tuning")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-seeds", type=int, default=2, help="Seeds per config (tune)")
    parser.add_argument("--max-env-seed", type=int, default=10)
    parser.add_argument("--serial", action="store_true", help="Run sequentially (for debugging)")
    parser.add_argument("--max-workers", type=int, default=None,
                        help="Max parallel workers (default: cpu_count - 1)")
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "exp7")
    os.makedirs(out_dir, exist_ok=True)

    max_workers = args.max_workers or max(1, multiprocessing.cpu_count() - 1)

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
        "pi_n_outer": 15,
        "pi_n_inner": 50000,
        "sim_n_episodes": 200000,
        "sim_tau_start": 3.0,
        "sim_tau_end": 0.05,
        "lr_values": [0.001, 0.005, 0.01],
        "epsilon_defer_values": [0.1, 0.2, 0.3],
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("Experiment 7: Hyperparameter Tuning (Tune Phase)")
    print("=" * 60)
    print(f"  Parallelism: {'serial' if args.serial else f'{max_workers} workers'}")

    # =================================================================
    # Phase A: Filter environments (parallel oracle computation)
    # =================================================================
    print("\nPhase A: Filtering environments...")
    t_filter = time.time()

    env_specs = []
    for c in config["c_values"]:
        for n_lava in config["n_lava_values"]:
            for env_seed in range(args.max_env_seed):
                env_specs.append({"c": c, "n_lava": n_lava, "env_seed": env_seed, "config": config})

    all_envs = []
    if args.serial:
        for spec in env_specs:
            result = compute_one_oracle(spec)
            if result is not None:
                all_envs.append(result)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for result in executor.map(compute_one_oracle, env_specs):
                if result is not None:
                    all_envs.append(result)

    tune_envs, test_envs = split_envs(all_envs, seed=42)
    print(f"  Total: {len(all_envs)}, Tune: {len(tune_envs)}, Test: {len(test_envs)}")
    print(f"  Filter time: {time.time() - t_filter:.1f}s")

    split_info = {
        "tune": [{"c": e["c"], "n_lava": e["n_lava"], "env_seed": e["env_seed"]} for e in tune_envs],
        "test": [{"c": e["c"], "n_lava": e["n_lava"], "env_seed": e["env_seed"]} for e in test_envs],
    }
    with open(os.path.join(out_dir, "env_split.json"), "w") as f:
        json.dump(split_info, f, indent=2)

    # =================================================================
    # Phase B: Build task list and run sweep
    # =================================================================
    # Create independent SeedSequences for each task
    master_ss = np.random.SeedSequence(args.seed)
    tasks = []
    task_idx = 0

    for lr in config["lr_values"]:
        for eps in config["epsilon_defer_values"]:
            for env_info in tune_envs:
                for algo_name in ["PI", "SIM"]:
                    for seed_idx in range(args.n_seeds):
                        tasks.append({
                            "config": config,
                            "env_info": env_info,
                            "algorithm": algo_name,
                            "lr": lr,
                            "epsilon_defer": eps,
                            "seed_idx": seed_idx,
                            "seed_sequence": master_ss.spawn(1)[0],
                            "task_idx": task_idx,
                        })
                        task_idx += 1

    total_runs = len(tasks)
    n_configs = len(config["lr_values"]) * len(config["epsilon_defer_values"])
    print(f"\nPhase B: Sweep ({n_configs} configs x {len(tune_envs)} envs x {args.n_seeds} seeds x 2 algos = {total_runs} runs)")

    t_start = time.time()
    sweep_results = []
    completed = 0

    if args.serial:
        for task_spec in tasks:
            result = train_one_config(task_spec)
            sweep_results.append(result)
            completed += 1
            if completed % 20 == 0:
                elapsed = time.time() - t_start
                eta = elapsed / completed * (total_runs - completed)
                print(f"  [{completed}/{total_runs}] [{elapsed/60:.0f}m elapsed, ~{eta/60:.0f}m remaining]")
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(train_one_config, t): t for t in tasks}
            for future in as_completed(futures):
                result = future.result()
                sweep_results.append(result)
                completed += 1
                if completed % 20 == 0 or completed == total_runs:
                    elapsed = time.time() - t_start
                    eta = elapsed / completed * (total_runs - completed) if completed < total_runs else 0
                    print(f"  [{completed}/{total_runs}] [{elapsed/60:.0f}m elapsed, ~{eta/60:.0f}m remaining]")

    elapsed_sweep = time.time() - t_start
    print(f"\n  Sweep completed in {elapsed_sweep/60:.1f}m")

    # Save full sweep
    with open(os.path.join(out_dir, "tune_sweep.json"), "w") as f:
        json.dump(sweep_results, f, indent=2)

    # =================================================================
    # Phase C: Select best hyperparameters
    # =================================================================
    for algo in ["PI", "SIM"]:
        print(f"\n{algo} hyperparameter selection:")
        algo_runs = [r for r in sweep_results if r["algorithm"] == algo]

        config_scores = defaultdict(list)
        for r in algo_runs:
            key = (r["lr"], r["epsilon_defer"])
            config_scores[key].append(r["fraction_captured_nonstat"])

        best_config = None
        best_mean = -float("inf")
        best_p10 = -float("inf")

        for key, fracs in sorted(config_scores.items()):
            fracs = np.array(fracs)
            mean_frac = float(np.mean(fracs))
            p10 = float(np.percentile(fracs, 10))
            print(f"  lr={key[0]}, eps={key[1]}: mean={mean_frac:.4f}, p10={p10:.4f}")

            if mean_frac > best_mean + 1e-6 or (abs(mean_frac - best_mean) < 1e-6 and p10 > best_p10):
                best_mean = mean_frac
                best_p10 = p10
                best_config = key

        print(f"  -> Best: lr={best_config[0]}, eps={best_config[1]} (mean={best_mean:.4f}, p10={best_p10:.4f})")

        if algo == "PI":
            best_pi = {"lr": best_config[0], "epsilon_defer": best_config[1]}
        else:
            best_sim = {"lr": best_config[0], "epsilon_defer": best_config[1]}

    best_hparams = {
        "PI": best_pi,
        "SIM": best_sim,
        "selection_criterion": "highest mean fraction_captured_nonstat, tiebreak by p10",
    }
    with open(os.path.join(out_dir, "best_hparams.json"), "w") as f:
        json.dump(best_hparams, f, indent=2)

    elapsed_total = time.time() - t_filter
    print(f"\nTotal time: {elapsed_total/60:.1f}m (filter: {time.time()-t_filter:.0f}s, sweep: {elapsed_sweep/60:.1f}m)")
    print(f"Saved to {out_dir}/")


if __name__ == "__main__":
    main()

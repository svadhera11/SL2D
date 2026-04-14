"""Shared matplotlib helpers for SL2D experiments."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_style() -> None:
    """Set up a clean plotting style."""
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "font.size": 12,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
    })


def plot_learning_curves(
    metrics: dict,
    J_star: float,
    J_myopic: float,
    save_path: str,
) -> None:
    """Plot 4-panel learning curves for Experiment 2.

    Args:
        metrics: Dict with keys 'episodes', 'V_linf_error', 'V_defer_linf_error',
                 'policy_agreement', 'J_realized'. Each is a 2D array of shape
                 (n_seeds, n_checkpoints) except 'episodes' which is 1D.
        J_star: Oracle system loss.
        J_myopic: Myopic baseline system loss.
        save_path: Path to save the figure.
    """
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    episodes = metrics["episodes"]

    panels = [
        ("V_linf_error", "V L-inf Error", axes[0, 0]),
        ("V_defer_linf_error", "V_defer L-inf Error", axes[0, 1]),
        ("policy_agreement", "Policy Agreement", axes[1, 0]),
        ("J_realized", "System Loss J", axes[1, 1]),
    ]

    for key, title, ax in panels:
        data = np.array(metrics[key])  # (n_seeds, n_checkpoints)
        mean = data.mean(axis=0)
        std = data.std(axis=0)
        ax.plot(episodes, mean, linewidth=2)
        ax.fill_between(episodes, mean - std, mean + std, alpha=0.2)
        ax.set_title(title)
        ax.set_ylabel(title)

        if key == "J_realized":
            ax.axhline(J_star, color="green", linestyle="--", label=f"Oracle ({J_star:.4f})")
            ax.axhline(J_myopic, color="red", linestyle="--", label=f"Myopic ({J_myopic:.4f})")
            ax.legend()

    axes[1, 0].set_xlabel("Episodes")
    axes[1, 1].set_xlabel("Episodes")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved learning curves to {save_path}")


def plot_advantage_scatter(
    A_learned_checkpoints: list[np.ndarray],
    A_ground_truth: np.ndarray,
    checkpoint_labels: list[str],
    r2_values: list[float],
    mask: np.ndarray,
    save_path: str,
) -> None:
    """Plot 2x2 scatter of learned vs ground-truth A_defer at 4 checkpoints.

    Args:
        A_learned_checkpoints: List of 4 learned A_defer arrays.
        A_ground_truth: Ground-truth A_defer array.
        checkpoint_labels: Labels for each checkpoint (e.g., "1%", "10%").
        r2_values: R^2 at each checkpoint.
        mask: Boolean mask for non-terminal states.
        save_path: Path to save the figure.
    """
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes_flat = axes.flatten()

    gt = A_ground_truth[mask]

    for i, (A_learned, label, r2) in enumerate(
        zip(A_learned_checkpoints, checkpoint_labels, r2_values)
    ):
        ax = axes_flat[i]
        learned = A_learned[mask]
        ax.scatter(gt, learned, alpha=0.5, s=20, edgecolors="none")

        # Diagonal y=x
        lims = [
            min(gt.min(), learned.min()) - 0.05,
            max(gt.max(), learned.max()) + 0.05,
        ]
        ax.plot(lims, lims, "r--", linewidth=1, label="y=x")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("A_defer* (ground truth)")
        ax.set_ylabel("A_defer (learned)")
        ax.set_title(f"{label} training — R²={r2:.4f}")
        ax.legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved advantage scatter to {save_path}")


def plot_gap_vs_horizon(
    horizons: list[int],
    gaps: dict[float, list[float]],
    theoretical: dict[float, list[float]],
    save_path: str,
) -> None:
    """Plot empirical vs theoretical gap for Experiment 1.

    Args:
        horizons: List of H values.
        gaps: Dict mapping c -> list of empirical gaps.
        theoretical: Dict mapping c -> list of theoretical gaps.
        save_path: Path to save.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(gaps)))
    for (c, emp_gaps), color in zip(sorted(gaps.items()), colors):
        ax.plot(horizons, emp_gaps, "o-", color=color, label=f"Empirical c={c}")
        ax.plot(
            horizons, theoretical[c], "--", color=color,
            label=f"Theory c={c}", alpha=0.7,
        )

    ax.set_xlabel("Horizon H")
    ax.set_ylabel("Gap: J_myopic - J_optimal")
    ax.set_title("Myopic Suboptimality Gap vs Horizon (Proposition 4.1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved gap vs horizon plot to {save_path}")


def plot_horizon_scaling(
    horizons: list[int],
    J_myopic: list[float],
    J_sl2d_mean: list[float],
    J_sl2d_std: list[float],
    J_star: list[float],
    gap_mean: list[float],
    slope: float,
    r2: float,
    save_path: str,
) -> None:
    """Plot horizon scaling for Experiment 3."""
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: J vs H
    ax1.plot(horizons, J_myopic, "r-o", label="J_myopic", linewidth=2)
    ax1.plot(horizons, J_star, "g--o", label="J_star (oracle)", linewidth=2)
    ax1.errorbar(
        horizons, J_sl2d_mean, yerr=J_sl2d_std,
        fmt="b-o", label="J_SL2D (learned)", linewidth=2, capsize=4,
    )
    ax1.set_xlabel("Horizon H")
    ax1.set_ylabel("System Loss J")
    ax1.set_title("System Loss vs Horizon")
    ax1.legend()

    # Right: Gap vs H with linear fit
    ax2.plot(horizons, gap_mean, "b-o", label="Gap (J_myopic - J_SL2D)", linewidth=2)
    h_arr = np.array(horizons, dtype=float)
    ax2.plot(
        h_arr, slope * h_arr, "r--",
        label=f"Linear fit (slope={slope:.4f}, R²={r2:.3f})",
    )
    ax2.set_xlabel("Horizon H")
    ax2.set_ylabel("Gap: J_myopic - J_SL2D")
    ax2.set_title(f"Empirical Gap vs Horizon (slope={slope:.4f}, R²={r2:.3f})")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved horizon scaling plot to {save_path}")


def plot_distribution(
    fracs_pi: list[float],
    fracs_sim: list[float],
    n_envs: int,
    n_seeds: int,
    save_path: str,
    xlabel: str = "Fraction of Sequential Benefit Captured",
    ref_lines: bool = True,
) -> None:
    """Overlaid histograms for two algorithms."""
    setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    all_vals = fracs_pi + fracs_sim
    lo, hi = min(all_vals) - 0.05, max(all_vals) + 0.05
    bins = np.linspace(lo, hi, 30)
    ax.hist(fracs_pi, bins=bins, alpha=0.6, label="Policy Iteration", color="tab:blue", edgecolor="white")
    ax.hist(fracs_sim, bins=bins, alpha=0.6, label="Simultaneous Update", color="tab:orange", edgecolor="white")
    if ref_lines:
        ax.axvline(1.0, color="green", linestyle="--", linewidth=1.5, label="Oracle (1.0)")
        ax.axvline(0.0, color="red", linestyle="--", linewidth=1.5, label="Never-defer (0.0)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count (environment-seed pairs)")
    ax.set_title(f"AC-DVH on {n_envs} gridworld environments, {n_seeds} seeds each")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved distribution plot to {save_path}")


def plot_pairwise_scatter(
    pi_means: list[float],
    sim_means: list[float],
    r2: float,
    spearman: float,
    save_path: str,
) -> None:
    """Scatter: PI fraction_captured vs SIM fraction_captured per environment."""
    setup_style()
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(pi_means, sim_means, alpha=0.7, s=50, edgecolors="none")
    lims = [min(min(pi_means), min(sim_means)) - 0.1, max(max(pi_means), max(sim_means)) + 0.1]
    ax.plot(lims, lims, "r--", linewidth=1, label="y=x")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Policy Iteration: mean fraction captured")
    ax.set_ylabel("Simultaneous Update: mean fraction captured")
    ax.set_title(f"Per-environment comparison (R²={r2:.3f}, Spearman={spearman:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved pairwise scatter to {save_path}")

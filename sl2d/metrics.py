"""Evaluation metrics for SL2D experiments."""

import numpy as np

from sl2d.envs import DeferredActionMDP
from sl2d.dp import solve_V


def evaluate_J_exact(
    mdp: DeferredActionMDP,
    task_policy,
    deferral_policy: np.ndarray,
    expert_policy,
) -> float:
    """Exact system loss via V(s_0) using the infinite-horizon DP solver."""
    V = solve_V(mdp, task_policy, deferral_policy, expert_policy)
    s0 = mdp.initial_state()
    return float(V[s0])


def evaluate_J_mc(
    mdp: DeferredActionMDP,
    task_policy,
    deferral_policy: np.ndarray,
    expert_policy,
    n_episodes: int,
    rng: np.random.Generator,
) -> float:
    """Monte Carlo estimate of the system loss over n_episodes rollouts."""
    total_loss = 0.0

    for _ in range(n_episodes):
        s = mdp.reset(rng)
        episode_loss = 0.0

        for t in range(mdp.horizon):
            if mdp.is_terminal(s):
                break

            # Deferral decision
            if rng.random() < deferral_policy[s]:
                # Defer to expert
                a = expert_policy.best_action(s)
                l = mdp.human_loss(s, a, t) + mdp.interruption_cost
            else:
                # Use task policy
                a = task_policy.best_action(s)
                if hasattr(mdp, "expected_agent_loss"):
                    # For gridworld, loss depends on transition
                    s_next = mdp.sample_transition(s, a, rng)
                    l = mdp.agent_loss_for_transition(s, a, s_next, t)
                    episode_loss += l
                    s = s_next
                    continue
                else:
                    l = mdp.agent_loss(s, a, t)

            episode_loss += l
            s = mdp.sample_transition(s, a, rng)

        total_loss += episode_loss

    return total_loss / n_episodes


def policy_agreement(pi_defer_a: np.ndarray, pi_defer_b: np.ndarray) -> float:
    """Fraction of states where two deferral policies agree (both binary)."""
    a_binary = (pi_defer_a > 0.5).astype(float)
    b_binary = (pi_defer_b > 0.5).astype(float)
    return float(np.mean(a_binary == b_binary))


def policy_agreement_nonterminal(
    pi_defer_a: np.ndarray,
    pi_defer_b: np.ndarray,
    mdp: DeferredActionMDP,
) -> float:
    """Fraction of non-terminal states where two deferral policies agree."""
    a_binary = (pi_defer_a > 0.5).astype(float)
    b_binary = (pi_defer_b > 0.5).astype(float)
    mask = np.array([not mdp.is_terminal(s) for s in range(mdp.n_states)])
    if mask.sum() == 0:
        return 1.0
    return float(np.mean(a_binary[mask] == b_binary[mask]))


def advantage_scatter(
    A_learned: np.ndarray,
    A_ground_truth: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare learned vs ground-truth deferral advantage.

    Args:
        A_learned: Learned A_defer values.
        A_ground_truth: DP ground-truth A_defer values.
        mask: Boolean mask for which states to include (e.g., non-terminal).

    Returns:
        Dict with L_inf, L2, and R2.
    """
    if mask is not None:
        a = A_learned[mask]
        b = A_ground_truth[mask]
    else:
        a = A_learned
        b = A_ground_truth

    l_inf = float(np.max(np.abs(a - b)))
    l2 = float(np.sqrt(np.mean((a - b) ** 2)))

    # R^2
    ss_res = np.sum((a - b) ** 2)
    ss_tot = np.sum((b - np.mean(b)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {"L_inf": l_inf, "L2": l2, "R2": float(r2)}

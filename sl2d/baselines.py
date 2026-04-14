"""Baseline deferral rules: myopic L2D and confidence thresholding."""

import numpy as np

from sl2d.envs import DeferredActionMDP


def myopic_deferral_rule(
    mdp: DeferredActionMDP,
    task_policy,
    expert_policy,
) -> np.ndarray:
    """Myopic deferral: defer iff E[l_ag] > E[l_hum] + c at each state.

    This is Equation (3) of the paper — no value functions, purely local.

    Returns:
        Binary array of shape (n_states,): 1.0 where deferral is chosen.
    """
    pi_defer = np.zeros(mdp.n_states)

    for s in range(mdp.n_states):
        if mdp.is_terminal(s):
            continue

        # Myopic agent loss: uses the MDP's myopic_agent_loss if available
        # (for chain MDP: per-state loss = 0), otherwise expected_agent_loss
        # (for gridworld: includes transition outcomes like lava risk).
        a_task = task_policy.best_action(s)
        if hasattr(mdp, "myopic_agent_loss"):
            l_ag = mdp.myopic_agent_loss(s, a_task, 0)
        elif hasattr(mdp, "expected_agent_loss"):
            l_ag = mdp.expected_agent_loss(s, a_task, 0)
        else:
            l_ag = mdp.agent_loss(s, a_task, 0)

        # Expected human loss under expert policy
        a_expert = expert_policy.best_action(s)
        l_hum = mdp.human_loss(s, a_expert, 0)

        if l_ag > l_hum + mdp.interruption_cost:
            pi_defer[s] = 1.0

    return pi_defer


def confidence_threshold_rule(
    task_policy,
    n_states: int,
    threshold: float,
    terminal_states: set[int] | None = None,
) -> np.ndarray:
    """Confidence thresholding: defer when max action probability < threshold.

    Requires a stochastic task policy for meaningful results. With a
    deterministic policy, max prob is always 1.0 and deferral never happens.

    Args:
        task_policy: Policy with .action_dist(s) method.
        n_states: Total number of states.
        threshold: Confidence threshold in (0, 1).
        terminal_states: States to exclude from deferral.

    Returns:
        Binary array of shape (n_states,): 1.0 where deferral is chosen.
    """
    pi_defer = np.zeros(n_states)
    terminal_states = terminal_states or set()

    for s in range(n_states):
        if s in terminal_states:
            continue
        dist = task_policy.action_dist(s)
        if np.max(dist) < threshold:
            pi_defer[s] = 1.0

    return pi_defer

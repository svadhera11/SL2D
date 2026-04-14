"""Exact dynamic programming solver for V, V_defer, and optimal deferral policy.

Two modes:
- Finite-horizon backward induction (for gridworld with H steps)
- Infinite-horizon value iteration (for chain MDP where episodes terminate at absorption)

V_defer uses pure V bootstrap:
    V_defer(s) = l_hum(s, h) + c + E_{s' ~ P(s,h)}[V(s')]
"""

import numpy as np

from sl2d.envs import DeferredActionMDP


def _expected_loss_and_next(
    mdp: DeferredActionMDP, s: int, a: int, t: int
) -> tuple[float, dict[int, float]]:
    """Compute expected agent loss and transition dict for state s, action a."""
    trans = mdp.transition(s, a)
    if hasattr(mdp, "expected_agent_loss"):
        exp_loss = mdp.expected_agent_loss(s, a, t)
    else:
        exp_loss = mdp.agent_loss(s, a, t)
    return exp_loss, trans


# =====================================================================
# Finite-horizon backward induction
# =====================================================================

def solve_V_finite(
    mdp: DeferredActionMDP,
    task_policy,
    deferral_policy: np.ndarray,
    expert_policy,
) -> np.ndarray:
    """Solve V(s) via finite-horizon backward induction.

    V_t(s) = expected cost from step t to H under the joint policy.
    V_H(s) = 0 for all s. Returns V_0(s) for all s.
    """
    H = mdp.horizon
    # V[t, s] = value at time t, state s
    V = np.zeros((H + 1, mdp.n_states))

    for t in range(H - 1, -1, -1):
        for s in range(mdp.n_states):
            if mdp.is_terminal(s):
                continue

            p_defer = deferral_policy[s]
            p_act = 1.0 - p_defer

            # Task branch
            a_task = task_policy.best_action(s)
            l_ag, trans_task = _expected_loss_and_next(mdp, s, a_task, t)
            v_task = l_ag
            for s_next, prob in trans_task.items():
                v_task += prob * V[t + 1, s_next]

            # Expert branch
            a_expert = expert_policy.best_action(s)
            l_hum = mdp.human_loss(s, a_expert, t)
            trans_expert = mdp.transition(s, a_expert)
            v_expert = l_hum + mdp.interruption_cost
            for s_next, prob in trans_expert.items():
                v_expert += prob * V[t + 1, s_next]

            V[t, s] = p_act * v_task + p_defer * v_expert

    return V[0]


def solve_V_defer_finite(
    mdp: DeferredActionMDP,
    task_policy,
    deferral_policy: np.ndarray,
    expert_policy,
) -> np.ndarray:
    """Solve V_defer(s) via finite-horizon backward induction.

    V_defer_t(s) = l_hum + c + E[V_{t+1}(s')], using pure V bootstrap.
    Returns V_defer_0(s).
    """
    H = mdp.horizon
    # First compute V at all timesteps
    V = np.zeros((H + 1, mdp.n_states))
    for t in range(H - 1, -1, -1):
        for s in range(mdp.n_states):
            if mdp.is_terminal(s):
                continue
            p_defer = deferral_policy[s]
            p_act = 1.0 - p_defer
            a_task = task_policy.best_action(s)
            l_ag, trans_task = _expected_loss_and_next(mdp, s, a_task, t)
            v_task = l_ag + sum(p * V[t + 1, sn] for sn, p in trans_task.items())
            a_expert = expert_policy.best_action(s)
            l_hum = mdp.human_loss(s, a_expert, t)
            trans_expert = mdp.transition(s, a_expert)
            v_expert = l_hum + mdp.interruption_cost + sum(p * V[t + 1, sn] for sn, p in trans_expert.items())
            V[t, s] = p_act * v_task + p_defer * v_expert

    # Now compute V_defer at t=0 using pure V bootstrap
    V_defer = np.zeros(mdp.n_states)
    for s in range(mdp.n_states):
        if mdp.is_terminal(s):
            continue
        a_expert = expert_policy.best_action(s)
        l_hum = mdp.human_loss(s, a_expert, 0)
        trans = mdp.transition(s, a_expert)
        V_defer[s] = l_hum + mdp.interruption_cost + sum(p * V[1, sn] for sn, p in trans.items())

    return V_defer


def solve_optimal_deferral_finite(
    mdp: DeferredActionMDP,
    task_policy,
    expert_policy,
    max_iters: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Policy iteration with finite-horizon evaluation.

    Returns (V_star, V_defer_star, A_defer_star, pi_defer_star) at t=0.
    """
    pi_defer = np.zeros(mdp.n_states)

    for iteration in range(max_iters):
        V = solve_V_finite(mdp, task_policy, pi_defer, expert_policy)
        V_defer = solve_V_defer_finite(mdp, task_policy, pi_defer, expert_policy)
        A_defer = V_defer - V

        pi_defer_new = np.where(
            (A_defer < -1e-12) | ((np.abs(A_defer) < 1e-12) & (pi_defer > 0.5)),
            1.0, 0.0,
        )
        for s in range(mdp.n_states):
            if mdp.is_terminal(s):
                pi_defer_new[s] = 0.0

        if np.array_equal(pi_defer_new, pi_defer):
            return V, V_defer, A_defer, pi_defer

        pi_defer = pi_defer_new

    V = solve_V_finite(mdp, task_policy, pi_defer, expert_policy)
    V_defer = solve_V_defer_finite(mdp, task_policy, pi_defer, expert_policy)
    A_defer = V_defer - V
    return V, V_defer, A_defer, pi_defer


# =====================================================================
# Non-stationary finite-horizon (time-indexed deferral policy)
# =====================================================================

def solve_V_nonstationary(
    mdp: DeferredActionMDP,
    task_policy,
    deferral_policy: np.ndarray,
    expert_policy,
) -> np.ndarray:
    """Finite-horizon backward induction with time-indexed deferral policy.

    Args:
        deferral_policy: shape (H, n_states), deferral probability at each (t, s).

    Returns:
        V: shape (H+1, n_states). V[t, s] = expected cost-to-go from (t, s).
    """
    H = mdp.horizon
    V = np.zeros((H + 1, mdp.n_states))

    for t in range(H - 1, -1, -1):
        for s in range(mdp.n_states):
            if mdp.is_terminal(s):
                continue

            p_defer = deferral_policy[t, s]
            p_act = 1.0 - p_defer

            # Task branch
            a_task = task_policy.best_action(s)
            l_ag, trans_task = _expected_loss_and_next(mdp, s, a_task, t)
            v_task = l_ag + sum(p * V[t + 1, sn] for sn, p in trans_task.items())

            # Expert branch
            a_expert = expert_policy.best_action(s)
            l_hum = mdp.human_loss(s, a_expert, t)
            trans_expert = mdp.transition(s, a_expert)
            v_expert = l_hum + mdp.interruption_cost + sum(p * V[t + 1, sn] for sn, p in trans_expert.items())

            V[t, s] = p_act * v_task + p_defer * v_expert

    return V


def solve_optimal_deferral_nonstationary(
    mdp: DeferredActionMDP,
    task_policy,
    expert_policy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """True finite-horizon optimum via backward induction with time-indexed policy.

    No policy iteration needed: backward induction is exact for finite-horizon
    MDPs with time-indexed policies.

    Returns:
        V: shape (H+1, n_states), optimal value function.
        V_defer: shape (H, n_states), cost of forced deferral at each (t, s).
        A_defer: shape (H, n_states), deferral advantage (V_defer - V).
        pi_defer_star: shape (H, n_states), optimal time-indexed deferral policy.
    """
    H = mdp.horizon
    V = np.zeros((H + 1, mdp.n_states))
    V_defer = np.zeros((H, mdp.n_states))
    pi_defer = np.zeros((H, mdp.n_states))

    for t in range(H - 1, -1, -1):
        for s in range(mdp.n_states):
            if mdp.is_terminal(s):
                continue

            # Cost of acting
            a_task = task_policy.best_action(s)
            l_ag, trans_task = _expected_loss_and_next(mdp, s, a_task, t)
            v_act = l_ag + sum(p * V[t + 1, sn] for sn, p in trans_task.items())

            # Cost of deferring
            a_expert = expert_policy.best_action(s)
            l_hum = mdp.human_loss(s, a_expert, t)
            trans_expert = mdp.transition(s, a_expert)
            v_def = l_hum + mdp.interruption_cost + sum(p * V[t + 1, sn] for sn, p in trans_expert.items())

            V_defer[t, s] = v_def

            if v_def < v_act:
                V[t, s] = v_def
                pi_defer[t, s] = 1.0
            else:
                V[t, s] = v_act

    A_defer = V_defer - V[:H]
    return V, V_defer, A_defer, pi_defer


# =====================================================================
# Infinite-horizon value iteration (for absorbing MDPs like ChainMDP)
# =====================================================================

def solve_V(
    mdp: DeferredActionMDP,
    task_policy,
    deferral_policy: np.ndarray,
    expert_policy,
) -> np.ndarray:
    """Solve V(s) via infinite-horizon value iteration (converges for absorbing MDPs)."""
    V = np.zeros(mdp.n_states)
    tol = 1e-10

    for _ in range(10000):
        V_new = np.zeros(mdp.n_states)
        for s in range(mdp.n_states):
            if mdp.is_terminal(s):
                continue

            p_defer = deferral_policy[s]
            p_act = 1.0 - p_defer

            a_task = task_policy.best_action(s)
            l_ag, trans_task = _expected_loss_and_next(mdp, s, a_task, 0)
            v_task = l_ag
            for s_next, prob in trans_task.items():
                v_task += prob * V[s_next]

            a_expert = expert_policy.best_action(s)
            l_hum = mdp.human_loss(s, a_expert, 0)
            trans_expert = mdp.transition(s, a_expert)
            v_expert = l_hum + mdp.interruption_cost
            for s_next, prob in trans_expert.items():
                v_expert += prob * V[s_next]

            V_new[s] = p_act * v_task + p_defer * v_expert

        if np.max(np.abs(V_new - V)) < tol:
            return V_new
        V = V_new

    return V


def solve_V_defer(
    mdp: DeferredActionMDP,
    task_policy,
    deferral_policy: np.ndarray,
    expert_policy,
) -> np.ndarray:
    """Solve V_defer(s) via infinite-horizon (pure V bootstrap, single pass)."""
    V = solve_V(mdp, task_policy, deferral_policy, expert_policy)
    V_defer = np.zeros(mdp.n_states)

    for s in range(mdp.n_states):
        if mdp.is_terminal(s):
            continue
        a_expert = expert_policy.best_action(s)
        l_hum = mdp.human_loss(s, a_expert, 0)
        trans = mdp.transition(s, a_expert)
        V_defer[s] = l_hum + mdp.interruption_cost + sum(p * V[sn] for sn, p in trans.items())

    return V_defer


def solve_optimal_deferral(
    mdp: DeferredActionMDP,
    task_policy,
    expert_policy,
    max_iters: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Policy iteration on pi_defer using infinite-horizon value iteration.

    For finite-horizon evaluation, use solve_optimal_deferral_finite explicitly.

    Returns (V_star, V_defer_star, A_defer_star, pi_defer_star).
    """
    pi_defer = np.zeros(mdp.n_states)

    for iteration in range(max_iters):
        V = solve_V(mdp, task_policy, pi_defer, expert_policy)
        V_defer = solve_V_defer(mdp, task_policy, pi_defer, expert_policy)
        A_defer = V_defer - V

        pi_defer_new = np.where(
            (A_defer < -1e-12) | ((np.abs(A_defer) < 1e-12) & (pi_defer > 0.5)),
            1.0, 0.0,
        )
        for s in range(mdp.n_states):
            if mdp.is_terminal(s):
                pi_defer_new[s] = 0.0

        if np.array_equal(pi_defer_new, pi_defer):
            return V, V_defer, A_defer, pi_defer

        pi_defer = pi_defer_new

    V = solve_V(mdp, task_policy, pi_defer, expert_policy)
    V_defer = solve_V_defer(mdp, task_policy, pi_defer, expert_policy)
    A_defer = V_defer - V
    return V, V_defer, A_defer, pi_defer

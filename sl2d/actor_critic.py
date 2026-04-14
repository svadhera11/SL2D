"""Tabular AC-DVH (Actor-Critic with Deferral Value Head).

Two implementations:
1. train_tabular_acdvh: Policy iteration with inner-loop TD.
   Outer loop iterates over pi_defer; inner loop runs sampled rollouts
   with pi_defer fixed, updating V and V_defer via TD at visited states.
   Policy improvement: pi_defer(s) = 1 iff V_defer(s) < V(s).

2. train_tabular_acdvh_simultaneous: Single-loop simultaneous update
   (paper's AC-DVH). For comparison.

V_defer uses pure V bootstrap: V_defer(s) = l_hum + c + gamma * E[V(s')].
V already captures future deferral decisions — no mixture with V_defer needed.
Exploring starts and epsilon-random deferral for state coverage.
"""

import numpy as np

from sl2d.envs import DeferredActionMDP
from sl2d.metrics import evaluate_J_exact, policy_agreement_nonterminal, advantage_scatter


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def get_deferral_prob(V: np.ndarray, V_defer: np.ndarray, tau: float) -> np.ndarray:
    """Compute pi_defer(s) = sigmoid(-A_defer(s) / tau)."""
    A_defer = V_defer - V
    arg = np.clip(-A_defer / tau, -50.0, 50.0)
    return sigmoid(arg)


def _td_evaluate(
    mdp: DeferredActionMDP,
    task_policy,
    expert_policy,
    pi_defer: np.ndarray,
    n_episodes: int,
    lr: float,
    gamma: float,
    rng: np.random.Generator,
    epsilon_defer: float = 0.15,
    V_init: np.ndarray | None = None,
    V_defer_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-policy TD evaluation of V and V_defer.

    Runs sampled rollouts under FIXED pi_defer. V_defer only updated on
    deferred steps (pure V bootstrap). Exploring starts for coverage.

    Returns (V, V_defer).
    """
    nonterminal_ids = [s for s in range(mdp.n_states) if not mdp.is_terminal(s)]
    V = V_init.copy() if V_init is not None else np.zeros(mdp.n_states)
    V_defer = V_defer_init.copy() if V_defer_init is not None else np.zeros(mdp.n_states)

    for ep in range(n_episodes):
        # Exploring starts
        s = nonterminal_ids[rng.integers(len(nonterminal_ids))]

        for t in range(mdp.horizon):
            if mdp.is_terminal(s):
                break

            # Deferral decision: use fixed pi_defer with epsilon exploration
            if rng.random() < epsilon_defer:
                d_t = rng.integers(2)
            else:
                d_t = 1 if rng.random() < pi_defer[s] else 0

            if d_t == 1:
                a = expert_policy.best_action(s)
                s_next = mdp.sample_transition(s, a, rng)
                cost = mdp.human_loss(s, a, t) + mdp.interruption_cost
            else:
                a = task_policy.best_action(s)
                s_next = mdp.sample_transition(s, a, rng)
                if hasattr(mdp, "agent_loss_for_transition"):
                    cost = mdp.agent_loss_for_transition(s, a, s_next, t)
                else:
                    cost = mdp.agent_loss(s, a, t)

            # V update (every step)
            target_V = cost + gamma * V[s_next]
            V[s] += lr * (target_V - V[s])

            # V_defer update (every visited state, expected-SARSA with pure V bootstrap)
            # Uses transition model for the TARGET expectation (variance reduction).
            # Coverage comes from sampled rollouts — only visited states get updated.
            a_expert_s = expert_policy.best_action(s)
            l_hum_s = mdp.human_loss(s, a_expert_s, t)
            trans_expert_s = mdp.transition(s, a_expert_s)
            expected_V_next = sum(p_n * V[s_n] for s_n, p_n in trans_expert_s.items())
            target_Vd = l_hum_s + mdp.interruption_cost + gamma * expected_V_next
            V_defer[s] += lr * (target_Vd - V_defer[s])

            s = s_next

    return V, V_defer


def train_tabular_acdvh(
    mdp: DeferredActionMDP,
    task_policy,
    expert_policy,
    n_outer: int = 20,
    n_inner: int = 10000,
    lr: float = 0.02,
    epsilon_defer: float = 0.15,
    gamma: float = 1.0,
    rng: np.random.Generator = None,
    log_every: int = 1,
    V_star: np.ndarray | None = None,
    V_defer_star: np.ndarray | None = None,
    pi_defer_star: np.ndarray | None = None,
    checkpoint_fracs: list[float] | None = None,
    **kwargs,
) -> dict:
    """Policy iteration with inner-loop TD for tabular AC-DVH.

    Outer loop: iterate over pi_defer.
    Inner loop: fixed-policy TD on V and V_defer using sampled rollouts.
    Policy improvement: pi_defer(s) = 1 iff V_defer(s) < V(s).

    This is NOT batch DP — states are only updated when visited in rollouts.
    Exploring starts and epsilon-random deferral ensure coverage.

    Args:
        mdp: The environment.
        task_policy: Fixed task policy.
        expert_policy: Fixed expert policy.
        n_outer: Max outer policy iteration steps.
        n_inner: Episodes per inner TD evaluation.
        lr: Learning rate for TD.
        epsilon_defer: Random deferral probability for exploration.
        gamma: Discount factor.
        rng: Random number generator.
        log_every: Log every N outer iterations.
        V_star, V_defer_star, pi_defer_star: Ground truth for logging.
        checkpoint_fracs: Fractions for A_defer snapshots.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if checkpoint_fracs is None:
        checkpoint_fracs = [0.01, 0.10, 0.50, 1.00]

    nonterminal = np.array([not mdp.is_terminal(s) for s in range(mdp.n_states)])

    # Start with never-defer
    pi_defer = np.zeros(mdp.n_states)
    V = np.zeros(mdp.n_states)
    V_defer = np.zeros(mdp.n_states)

    log_iters: list[int] = []
    log_V_linf: list[float] = []
    log_Vd_linf: list[float] = []
    log_agreement: list[float] = []
    log_J: list[float] = []
    log_deferral_rate: list[float] = []

    checkpoint_iters = {max(1, int(f * n_outer)) for f in checkpoint_fracs}
    checkpoint_iters.add(n_outer)
    A_defer_snapshots: list[tuple[int, np.ndarray]] = []

    for outer_it in range(1, n_outer + 1):
        # Inner loop: TD evaluation with frozen pi_defer
        V, V_defer = _td_evaluate(
            mdp, task_policy, expert_policy, pi_defer,
            n_episodes=n_inner, lr=lr, gamma=gamma, rng=rng,
            epsilon_defer=epsilon_defer,
            V_init=V, V_defer_init=V_defer,
        )

        # Policy improvement: defer iff V_defer < V
        A_defer = V_defer - V
        pi_defer_new = np.where(A_defer < 0, 1.0, 0.0)
        for s in range(mdp.n_states):
            if mdp.is_terminal(s):
                pi_defer_new[s] = 0.0

        # Logging
        if outer_it % log_every == 0 or outer_it == n_outer:
            J_current = evaluate_J_exact(mdp, task_policy, pi_defer_new, expert_policy)
            log_iters.append(outer_it * n_inner)  # total episodes for x-axis
            log_J.append(J_current)
            log_deferral_rate.append(float(np.mean(pi_defer_new[nonterminal])))

            if V_star is not None:
                log_V_linf.append(float(np.max(np.abs(V[nonterminal] - V_star[nonterminal]))))
            if V_defer_star is not None:
                log_Vd_linf.append(
                    float(np.max(np.abs(V_defer[nonterminal] - V_defer_star[nonterminal])))
                )
            if pi_defer_star is not None:
                log_agreement.append(
                    policy_agreement_nonterminal(pi_defer_new, pi_defer_star, mdp)
                )

        if outer_it in checkpoint_iters:
            A_defer_snapshots.append((outer_it * n_inner, (V_defer - V).copy()))

        # Check convergence
        if np.array_equal(pi_defer_new, pi_defer):
            # Ensure at least one log entry exists
            if not log_iters:
                J_final = evaluate_J_exact(mdp, task_policy, pi_defer_new, expert_policy)
                log_iters.append(outer_it * n_inner)
                log_J.append(J_final)
                log_deferral_rate.append(float(np.mean(pi_defer_new[nonterminal])))
                if V_star is not None:
                    log_V_linf.append(float(np.max(np.abs(V[nonterminal] - V_star[nonterminal]))))
                if V_defer_star is not None:
                    log_Vd_linf.append(float(np.max(np.abs(V_defer[nonterminal] - V_defer_star[nonterminal]))))
                if pi_defer_star is not None:
                    log_agreement.append(policy_agreement_nonterminal(pi_defer_new, pi_defer_star, mdp))
            break

        pi_defer = pi_defer_new

    result = {
        "episodes": log_iters,
        "J_realized": log_J,
        "deferral_rate": log_deferral_rate,
        "V_final": V.copy(),
        "V_defer_final": V_defer.copy(),
        "A_defer_snapshots": A_defer_snapshots,
    }
    if V_star is not None:
        result["V_linf_error"] = log_V_linf
    if V_defer_star is not None:
        result["V_defer_linf_error"] = log_Vd_linf
    if pi_defer_star is not None:
        result["policy_agreement"] = log_agreement

    return result


def _td_evaluate_v_only(
    mdp: DeferredActionMDP,
    task_policy,
    expert_policy,
    pi_defer: np.ndarray,
    n_episodes: int,
    lr: float,
    gamma: float,
    rng: np.random.Generator,
    epsilon_defer: float = 0.15,
    V_init: np.ndarray | None = None,
) -> np.ndarray:
    """Fixed-policy TD evaluation of V only (no V_defer).

    Same as _td_evaluate but skips V_defer updates entirely.
    Used by single-critic ablation.

    Returns V.
    """
    nonterminal_ids = [s for s in range(mdp.n_states) if not mdp.is_terminal(s)]
    V = V_init.copy() if V_init is not None else np.zeros(mdp.n_states)

    for ep in range(n_episodes):
        s = nonterminal_ids[rng.integers(len(nonterminal_ids))]

        for t in range(mdp.horizon):
            if mdp.is_terminal(s):
                break

            if rng.random() < epsilon_defer:
                d_t = rng.integers(2)
            else:
                d_t = 1 if rng.random() < pi_defer[s] else 0

            if d_t == 1:
                a = expert_policy.best_action(s)
                s_next = mdp.sample_transition(s, a, rng)
                cost = mdp.human_loss(s, a, t) + mdp.interruption_cost
            else:
                a = task_policy.best_action(s)
                s_next = mdp.sample_transition(s, a, rng)
                if hasattr(mdp, "agent_loss_for_transition"):
                    cost = mdp.agent_loss_for_transition(s, a, s_next, t)
                else:
                    cost = mdp.agent_loss(s, a, t)

            target_V = cost + gamma * V[s_next]
            V[s] += lr * (target_V - V[s])

            s = s_next

    return V


def train_tabular_acdvh_single_critic(
    mdp: DeferredActionMDP,
    task_policy,
    expert_policy,
    n_outer: int = 20,
    n_inner: int = 10000,
    lr: float = 0.02,
    epsilon_defer: float = 0.15,
    gamma: float = 1.0,
    rng: np.random.Generator = None,
    log_every: int = 1,
    V_star: np.ndarray | None = None,
    V_defer_star: np.ndarray | None = None,
    pi_defer_star: np.ndarray | None = None,
    checkpoint_fracs: list[float] | None = None,
    **kwargs,
) -> dict:
    """Single-critic ablation of AC-DVH.

    Same PI outer loop and inner TD as train_tabular_acdvh, but NO separate
    V_defer head. Instead, deferral advantage is computed myopically from V:

        A_defer(s) = [l_hum(s) + c + gamma * E[V(s'|expert)]] - V(s)

    This tests whether the paper's separate deferral critic architecture
    provides value beyond what V alone can give.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if checkpoint_fracs is None:
        checkpoint_fracs = [0.01, 0.10, 0.50, 1.00]

    nonterminal = np.array([not mdp.is_terminal(s) for s in range(mdp.n_states)])

    pi_defer = np.zeros(mdp.n_states)
    V = np.zeros(mdp.n_states)

    log_iters: list[int] = []
    log_V_linf: list[float] = []
    log_agreement: list[float] = []
    log_J: list[float] = []
    log_deferral_rate: list[float] = []

    checkpoint_iters = {max(1, int(f * n_outer)) for f in checkpoint_fracs}
    checkpoint_iters.add(n_outer)
    A_defer_snapshots: list[tuple[int, np.ndarray]] = []

    for outer_it in range(1, n_outer + 1):
        # Inner loop: TD evaluation of V only (no V_defer)
        V = _td_evaluate_v_only(
            mdp, task_policy, expert_policy, pi_defer,
            n_episodes=n_inner, lr=lr, gamma=gamma, rng=rng,
            epsilon_defer=epsilon_defer, V_init=V,
        )

        # Compute A_defer myopically from V
        A_defer = np.zeros(mdp.n_states)
        V_defer_computed = np.zeros(mdp.n_states)
        for s in range(mdp.n_states):
            if mdp.is_terminal(s):
                continue
            a_expert = expert_policy.best_action(s)
            l_hum = mdp.human_loss(s, a_expert, 0)
            trans = mdp.transition(s, a_expert)
            v_defer_s = l_hum + mdp.interruption_cost + gamma * sum(
                p * V[sn] for sn, p in trans.items()
            )
            V_defer_computed[s] = v_defer_s
            A_defer[s] = v_defer_s - V[s]

        # Policy improvement
        pi_defer_new = np.where(A_defer < 0, 1.0, 0.0)
        for s in range(mdp.n_states):
            if mdp.is_terminal(s):
                pi_defer_new[s] = 0.0

        # Logging
        if outer_it % log_every == 0 or outer_it == n_outer:
            J_current = evaluate_J_exact(mdp, task_policy, pi_defer_new, expert_policy)
            log_iters.append(outer_it * n_inner)
            log_J.append(J_current)
            log_deferral_rate.append(float(np.mean(pi_defer_new[nonterminal])))

            if V_star is not None:
                log_V_linf.append(float(np.max(np.abs(V[nonterminal] - V_star[nonterminal]))))
            if pi_defer_star is not None:
                log_agreement.append(
                    policy_agreement_nonterminal(pi_defer_new, pi_defer_star, mdp)
                )

        if outer_it in checkpoint_iters:
            A_defer_snapshots.append((outer_it * n_inner, A_defer.copy()))

        if np.array_equal(pi_defer_new, pi_defer):
            if not log_iters:
                J_final = evaluate_J_exact(mdp, task_policy, pi_defer_new, expert_policy)
                log_iters.append(outer_it * n_inner)
                log_J.append(J_final)
                log_deferral_rate.append(float(np.mean(pi_defer_new[nonterminal])))
                if V_star is not None:
                    log_V_linf.append(float(np.max(np.abs(V[nonterminal] - V_star[nonterminal]))))
                if pi_defer_star is not None:
                    log_agreement.append(
                        policy_agreement_nonterminal(pi_defer_new, pi_defer_star, mdp)
                    )
            break

        pi_defer = pi_defer_new

    result = {
        "episodes": log_iters,
        "J_realized": log_J,
        "deferral_rate": log_deferral_rate,
        "V_final": V.copy(),
        "V_defer_final": V_defer_computed.copy(),
        "A_defer_snapshots": A_defer_snapshots,
    }
    if V_star is not None:
        result["V_linf_error"] = log_V_linf
    if pi_defer_star is not None:
        result["policy_agreement"] = log_agreement

    return result


def train_tabular_acdvh_simultaneous(
    mdp: DeferredActionMDP,
    task_policy,
    expert_policy,
    n_episodes: int = 750000,
    lr_V: float = 0.005,
    lr_V_defer: float = 0.005,
    tau_start: float = 3.0,
    tau_end: float = 0.05,
    epsilon_defer: float = 0.2,
    gamma: float = 1.0,
    rng: np.random.Generator = None,
    log_every: int = 50000,
    V_star: np.ndarray | None = None,
    V_defer_star: np.ndarray | None = None,
    pi_defer_star: np.ndarray | None = None,
    checkpoint_fracs: list[float] | None = None,
) -> dict:
    """Paper's single-loop simultaneous-update AC-DVH.

    On every step:
    1. Compute pi_defer(s) = sigmoid(-A_defer(s) / tau) from current V, V_defer
    2. Sample d_t from this soft policy (with epsilon exploration)
    3. Update V via 1-step TD on the sampled transition
    4. Update V_defer via expected-SARSA with pure-V bootstrap at every visited state
    5. Anneal tau linearly

    Uses the same TD targets as the policy-iteration version. The ONLY
    difference is: no outer loop, soft pi_defer updated every step.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if checkpoint_fracs is None:
        checkpoint_fracs = [0.01, 0.10, 0.50, 1.00]

    nonterminal_ids = [s for s in range(mdp.n_states) if not mdp.is_terminal(s)]
    nonterminal = np.array([not mdp.is_terminal(s) for s in range(mdp.n_states)])

    V = np.zeros(mdp.n_states)
    V_defer = np.zeros(mdp.n_states)

    log_episodes: list[int] = []
    log_V_linf: list[float] = []
    log_Vd_linf: list[float] = []
    log_agreement: list[float] = []
    log_J: list[float] = []
    log_deferral_rate: list[float] = []

    checkpoint_episodes = {max(1, int(f * n_episodes)) for f in checkpoint_fracs}
    checkpoint_episodes.add(n_episodes)
    A_defer_snapshots: list[tuple[int, np.ndarray]] = []

    for ep in range(1, n_episodes + 1):
        # Linear tau annealing over full training
        frac = (ep - 1) / n_episodes
        tau = tau_start + frac * (tau_end - tau_start)

        # Exploring starts
        s = nonterminal_ids[rng.integers(len(nonterminal_ids))]

        for t in range(mdp.horizon):
            if mdp.is_terminal(s):
                break

            # Soft deferral from current V, V_defer
            pi_defer_s = float(get_deferral_prob(V, V_defer, tau)[s])

            # Epsilon-greedy exploration
            if rng.random() < epsilon_defer:
                d_t = rng.integers(2)
            else:
                d_t = 1 if rng.random() < pi_defer_s else 0

            if d_t == 1:
                a = expert_policy.best_action(s)
                s_next = mdp.sample_transition(s, a, rng)
                cost = mdp.human_loss(s, a, t) + mdp.interruption_cost
            else:
                a = task_policy.best_action(s)
                s_next = mdp.sample_transition(s, a, rng)
                if hasattr(mdp, "agent_loss_for_transition"):
                    cost = mdp.agent_loss_for_transition(s, a, s_next, t)
                else:
                    cost = mdp.agent_loss(s, a, t)

            # V update (1-step TD)
            target_V = cost + gamma * V[s_next]
            V[s] += lr_V * (target_V - V[s])

            # V_defer update (expected-SARSA, pure V bootstrap, every visited state)
            a_expert_s = expert_policy.best_action(s)
            l_hum_s = mdp.human_loss(s, a_expert_s, t)
            trans_expert_s = mdp.transition(s, a_expert_s)
            expected_V_next = sum(p_n * V[s_n] for s_n, p_n in trans_expert_s.items())
            target_Vd = l_hum_s + mdp.interruption_cost + gamma * expected_V_next
            V_defer[s] += lr_V_defer * (target_Vd - V_defer[s])

            s = s_next

        # Logging
        if ep % log_every == 0 or ep == n_episodes:
            pi_current = (get_deferral_prob(V, V_defer, tau) > 0.5).astype(float)
            J_current = evaluate_J_exact(mdp, task_policy, pi_current, expert_policy)

            log_episodes.append(ep)
            log_J.append(J_current)
            log_deferral_rate.append(float(np.mean(pi_current[nonterminal])))

            if V_star is not None:
                log_V_linf.append(float(np.max(np.abs(V[nonterminal] - V_star[nonterminal]))))
            if V_defer_star is not None:
                log_Vd_linf.append(
                    float(np.max(np.abs(V_defer[nonterminal] - V_defer_star[nonterminal])))
                )
            if pi_defer_star is not None:
                log_agreement.append(
                    policy_agreement_nonterminal(pi_current, pi_defer_star, mdp)
                )

        if ep in checkpoint_episodes:
            A_defer_snapshots.append((ep, (V_defer - V).copy()))

    result = {
        "episodes": log_episodes,
        "J_realized": log_J,
        "deferral_rate": log_deferral_rate,
        "V_final": V.copy(),
        "V_defer_final": V_defer.copy(),
        "A_defer_snapshots": A_defer_snapshots,
    }
    if V_star is not None:
        result["V_linf_error"] = log_V_linf
    if V_defer_star is not None:
        result["V_defer_linf_error"] = log_Vd_linf
    if pi_defer_star is not None:
        result["policy_agreement"] = log_agreement

    return result

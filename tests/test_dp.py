"""Tests for the DP solver on hand-solvable MDPs."""

import numpy as np
import pytest

from sl2d.envs.chain_mdp import ChainMDP
from sl2d.envs.gridworld import GridWorld
from sl2d.dp import (
    solve_V, solve_V_defer, solve_optimal_deferral,
    solve_V_finite, solve_V_nonstationary,
    solve_optimal_deferral_finite, solve_optimal_deferral_nonstationary,
)
from sl2d.policies import ChainTaskPolicy, ChainExpertPolicy, GreedyTaskPolicy, ShortestPathExpert
from sl2d.baselines import myopic_deferral_rule


class TestDPOnChain:
    """Test DP solver on the ChainMDP where answers are known analytically."""

    def test_never_defer_V_equals_total_catastrophe(self):
        """With never-defer, V(s0) = n_traps * catastrophe_loss."""
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        task = ChainTaskPolicy()
        expert = ChainExpertPolicy()
        pi_defer = np.zeros(mdp.n_states)

        V = solve_V(mdp, task, pi_defer, expert)
        # 2 traps, each catastrophe costs 1.0
        assert abs(V[0] - 2.0) < 1e-9

    def test_always_defer_V_equals_n_traps_times_c(self):
        """With always-defer, V(s0) = n_trap_states * c (defer at every state)."""
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        task = ChainTaskPolicy()
        expert = ChainExpertPolicy()
        pi_defer = np.ones(mdp.n_states)
        pi_defer[mdp.TERMINAL] = 0.0

        V = solve_V(mdp, task, pi_defer, expert)
        # 4 trap states, defer at each: 4 * 0.2 = 0.8
        assert abs(V[0] - 4 * 0.2) < 1e-9

    def test_optimal_deferral_defers_at_step1(self):
        """Optimal defers at step 1 of each trap (avoids catastrophe)."""
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        task = ChainTaskPolicy()
        expert = ChainExpertPolicy()

        V_star, _, A_defer, pi_star = solve_optimal_deferral(mdp, task, expert)

        # Should defer at step 1 (odd states), not step 0 (even states)
        assert pi_star[0] == 0.0  # step 0, trap 0: don't defer
        assert pi_star[1] == 1.0  # step 1, trap 0: defer
        assert pi_star[2] == 0.0  # step 0, trap 1: don't defer
        assert pi_star[3] == 1.0  # step 1, trap 1: defer

        # V_star = n_traps * c (defer only at dangerous steps)
        assert abs(V_star[0] - 2 * 0.2) < 1e-9

    def test_myopic_never_defers(self):
        """Myopic sees l_ag=0 at every state and never defers."""
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        task = ChainTaskPolicy()
        expert = ChainExpertPolicy()

        myopic = myopic_deferral_rule(mdp, task, expert)
        for s in range(mdp.n_states):
            assert myopic[s] == 0.0, f"Myopic should not defer at state {s}"

    def test_gap_h2(self):
        """Gap for H=2, c=0.2 should be floor(2/2)*(1-0.2) = 0.8."""
        mdp = ChainMDP(horizon=2, interruption_cost=0.2)
        task = ChainTaskPolicy()
        expert = ChainExpertPolicy()

        V_star, _, _, _ = solve_optimal_deferral(mdp, task, expert)
        myopic = myopic_deferral_rule(mdp, task, expert)
        V_myopic = solve_V(mdp, task, myopic, expert)

        gap = V_myopic[0] - V_star[0]
        expected = (2 // 2) * (1.0 - 0.2)
        assert abs(gap - expected) < 1e-9, f"Gap {gap} != expected {expected}"

    def test_gap_h4(self):
        """Gap for H=4, c=0.2 should be floor(4/2)*(1-0.2) = 1.6."""
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        task = ChainTaskPolicy()
        expert = ChainExpertPolicy()

        V_star, _, _, _ = solve_optimal_deferral(mdp, task, expert)
        myopic = myopic_deferral_rule(mdp, task, expert)
        V_myopic = solve_V(mdp, task, myopic, expert)

        gap = V_myopic[0] - V_star[0]
        expected = (4 // 2) * (1.0 - 0.2)
        assert abs(gap - expected) < 1e-9, f"Gap {gap} != expected {expected}"

    def test_V_defer_correctness(self):
        """V_defer at s0 with never-defer: forced defer at s0, then agent acts."""
        mdp = ChainMDP(horizon=2, interruption_cost=0.3)
        task = ChainTaskPolicy()
        expert = ChainExpertPolicy()
        pi_defer = np.zeros(mdp.n_states)

        V_defer = solve_V_defer(mdp, task, pi_defer, expert)
        # Forced defer at s0: pay c=0.3, expert acts (no loss), go to s1.
        # At s1, pi_defer=0, so V(s1) is used. V(s1) = 1.0 (catastrophe).
        # V_defer(s0) = 0 + 0.3 + 1.0 = 1.3
        assert abs(V_defer[0] - 1.3) < 1e-9, f"V_defer[0] = {V_defer[0]}"

    def test_terminal_V_is_zero(self):
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        task = ChainTaskPolicy()
        expert = ChainExpertPolicy()
        pi_defer = np.zeros(mdp.n_states)

        V = solve_V(mdp, task, pi_defer, expert)
        assert V[mdp.TERMINAL] == 0.0

    def test_gap_zero_when_c_near_one(self):
        """When c is very close to 1, deferring costs almost as much as catastrophe."""
        mdp = ChainMDP(horizon=4, interruption_cost=0.99)
        task = ChainTaskPolicy()
        expert = ChainExpertPolicy()

        V_star, _, _, _ = solve_optimal_deferral(mdp, task, expert)
        myopic = myopic_deferral_rule(mdp, task, expert)
        V_myopic = solve_V(mdp, task, myopic, expert)

        gap = V_myopic[0] - V_star[0]
        expected = (4 // 2) * (1.0 - 0.99)
        assert abs(gap - expected) < 1e-9


class TestNonstationaryDP:
    """Tests for the non-stationary (time-indexed) DP solver."""

    def test_stationary_broadcast_matches_finite(self):
        """solve_V_nonstationary with stationary policy broadcast == solve_V_finite."""
        mdp = GridWorld(horizon=20, interruption_cost=0.1, n_lava=8, env_seed=8)
        task = GreedyTaskPolicy(mdp)
        expert = ShortestPathExpert(mdp)

        # Stationary policy from finite-horizon PI
        _, _, _, pi_defer_stat = solve_optimal_deferral_finite(mdp, task, expert)

        # Compute V via stationary finite-horizon
        V_finite = solve_V_finite(mdp, task, pi_defer_stat, expert)

        # Broadcast stationary to time-indexed: (H, n_states)
        pi_defer_2d = np.tile(pi_defer_stat, (mdp.horizon, 1))
        V_nonstat = solve_V_nonstationary(mdp, task, pi_defer_2d, expert)

        # V_finite returns V_0(s), V_nonstat returns V[0, s]
        np.testing.assert_allclose(V_nonstat[0], V_finite, atol=1e-10)

    def test_nonstationary_optimum_at_least_as_good(self):
        """Non-stationary optimum V[0, s0] <= stationary optimum V[s0]."""
        for env_seed in [0, 3, 8]:
            mdp = GridWorld(horizon=20, interruption_cost=0.1, n_lava=8, env_seed=env_seed)
            task = GreedyTaskPolicy(mdp)
            expert = ShortestPathExpert(mdp)

            V_stat, _, _, _ = solve_optimal_deferral_finite(mdp, task, expert)
            V_nonstat, _, _, _ = solve_optimal_deferral_nonstationary(mdp, task, expert)

            s0 = mdp.initial_state()
            assert V_nonstat[0, s0] <= V_stat[s0] + 1e-10, (
                f"seed={env_seed}: nonstat {V_nonstat[0, s0]:.6f} > stat {V_stat[s0]:.6f}"
            )

    def test_trivial_2state_optimal_policy(self):
        """On chain MDP with H=2, optimal non-stationary policy is known.

        States: 0 (step0), 1 (step1), TERMINAL.
        Optimal: don't defer at s0 (no cost), defer at s1 (avoids catastrophe).
        """
        mdp = ChainMDP(horizon=2, interruption_cost=0.2)
        task = ChainTaskPolicy()
        expert = ChainExpertPolicy()

        V, V_defer, A_defer, pi_defer = solve_optimal_deferral_nonstationary(mdp, task, expert)

        # pi_defer[t=0, s=0] = 0 (no cost to act at step 0)
        assert pi_defer[0, 0] == 0.0
        # pi_defer[t=0, s=1] = 1 (defer to avoid catastrophe at step 1)
        assert pi_defer[0, 1] == 1.0
        # V[0, s0] = 0 (act at s0) + V[1, s1] = c (defer at s1)
        assert abs(V[0, 0] - 0.2) < 1e-10

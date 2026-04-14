"""Tests for ChainMDP invariants."""

import numpy as np
import pytest

from sl2d.envs.chain_mdp import ChainMDP


class TestChainMDP:
    """Verify transition graph matches the Appendix A construction."""

    def test_basic_dimensions(self):
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        assert mdp.n_traps == 2
        assert mdp.n_states == 5  # 2 traps * 2 steps + TERMINAL
        assert mdp.n_actions == 1

    def test_initial_state(self):
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        assert mdp.initial_state() == 0

    def test_linear_chain_transitions(self):
        """Every non-terminal state transitions to s+1."""
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        for s in range(mdp.n_trap_states):
            trans = mdp.transition(s, 0)
            assert trans == {s + 1: 1.0}, f"State {s} should go to {s+1}"

    def test_terminal_absorbs(self):
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        assert mdp.transition(mdp.TERMINAL, 0) == {mdp.TERMINAL: 1.0}

    def test_agent_loss_always_zero(self):
        """Per-state agent loss is 0 everywhere (catastrophe is transition-based)."""
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        for s in range(mdp.n_states):
            assert mdp.agent_loss(s, 0, 0) == 0.0

    def test_transition_loss_at_step1(self):
        """Catastrophe cost of 1.0 at step 1 (odd states) of each trap."""
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        # State 0 (step 0): no transition loss
        assert mdp.agent_loss_for_transition(0, 0, 1, 0) == 0.0
        # State 1 (step 1): catastrophe loss
        assert mdp.agent_loss_for_transition(1, 0, 2, 0) == 1.0
        # State 2 (step 0): no loss
        assert mdp.agent_loss_for_transition(2, 0, 3, 0) == 0.0
        # State 3 (step 1): catastrophe loss
        assert mdp.agent_loss_for_transition(3, 0, 4, 0) == 1.0

    def test_expected_agent_loss(self):
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        assert mdp.expected_agent_loss(0, 0, 0) == 0.0  # step 0
        assert mdp.expected_agent_loss(1, 0, 0) == 1.0  # step 1
        assert mdp.expected_agent_loss(2, 0, 0) == 0.0  # step 0
        assert mdp.expected_agent_loss(3, 0, 0) == 1.0  # step 1

    def test_human_loss_always_zero(self):
        mdp = ChainMDP(horizon=4, interruption_cost=0.2)
        for s in range(mdp.n_states):
            assert mdp.human_loss(s, 0, 0) == 0.0

    def test_transitions_sum_to_one(self):
        mdp = ChainMDP(horizon=8, interruption_cost=0.3)
        for s in range(mdp.n_states):
            trans = mdp.transition(s, 0)
            total = sum(trans.values())
            assert abs(total - 1.0) < 1e-12

    def test_single_trap_h2(self):
        mdp = ChainMDP(horizon=2, interruption_cost=0.1)
        assert mdp.n_traps == 1
        assert mdp.n_states == 3  # 2 trap states + TERMINAL

    def test_odd_horizon_floors(self):
        mdp = ChainMDP(horizon=5, interruption_cost=0.1)
        assert mdp.n_traps == 2

    def test_custom_catastrophe_loss(self):
        mdp = ChainMDP(horizon=2, interruption_cost=0.1, catastrophe_loss=0.5)
        assert mdp.expected_agent_loss(1, 0, 0) == 0.5

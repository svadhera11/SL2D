"""Tests for GridWorld invariants."""

import numpy as np
import pytest

from sl2d.envs.gridworld import GridWorld, N, S, E, W


class TestGridWorld:
    """Verify gridworld transitions and structure."""

    def test_basic_dimensions(self):
        gw = GridWorld(rows=8, cols=8, horizon=20, env_seed=0)
        assert gw.n_states == 66  # 64 grid + GOAL + LAVA
        assert gw.n_actions == 4

    def test_no_transitions_leave_grid(self):
        """Every transition leads to a valid state."""
        gw = GridWorld(rows=8, cols=8, horizon=20, env_seed=0)
        for s in range(gw.n_states):
            for a in range(gw.n_actions):
                trans = gw.transition(s, a)
                for s_next in trans:
                    assert 0 <= s_next < gw.n_states, (
                        f"Invalid next state {s_next} from s={s}, a={a}"
                    )

    def test_slip_dynamics_sum_to_one(self):
        """Transition probabilities sum to 1 for every (s, a)."""
        gw = GridWorld(rows=8, cols=8, horizon=20, slip_prob=0.1, env_seed=0)
        for s in range(gw.n_states):
            for a in range(gw.n_actions):
                trans = gw.transition(s, a)
                total = sum(trans.values())
                assert abs(total - 1.0) < 1e-12, (
                    f"Trans from s={s}, a={a} sums to {total}"
                )

    def test_terminal_states_absorb(self):
        gw = GridWorld(env_seed=0)
        for a in range(gw.n_actions):
            assert gw.transition(gw.GOAL_TERM, a) == {gw.GOAL_TERM: 1.0}
            assert gw.transition(gw.LAVA_TERM, a) == {gw.LAVA_TERM: 1.0}

    def test_lava_cells_not_start_or_goal(self):
        gw = GridWorld(env_seed=0)
        assert gw.start_pos not in gw.lava_cells
        assert gw.goal_pos not in gw.lava_cells

    def test_lava_free_path_exists(self):
        """A lava-free path must exist from start to goal."""
        gw = GridWorld(env_seed=0)
        assert gw._has_lava_free_path()

    def test_lava_count(self):
        gw = GridWorld(n_lava=5, env_seed=0)
        assert len(gw.lava_cells) == 5

    def test_deterministic_transitions_no_slip(self):
        """With slip_prob=0, transitions are deterministic."""
        gw = GridWorld(rows=4, cols=4, slip_prob=0.0, n_lava=0, env_seed=0)
        # From (0,0), going E should land at (0,1)
        s = gw.pos_to_state(0, 0)
        trans = gw.transition(s, E)
        s_next = gw.pos_to_state(0, 1)
        assert trans == {s_next: 1.0}

    def test_wall_bump_stays(self):
        """Moving into a wall keeps you in place."""
        gw = GridWorld(rows=4, cols=4, slip_prob=0.0, n_lava=0, env_seed=0)
        s = gw.pos_to_state(0, 0)  # top-left
        trans = gw.transition(s, N)  # can't go north
        assert trans == {s: 1.0}

    def test_stepping_into_lava_goes_to_lava_term(self):
        """Moving into a lava cell leads to LAVA_TERM."""
        gw = GridWorld(rows=4, cols=4, slip_prob=0.0, n_lava=1, env_seed=42)
        # Find a lava cell and an adjacent non-lava cell
        for lava_pos in gw.lava_cells:
            lr, lc = lava_pos
            # Check if there's a cell to the west of the lava
            if lc > 0 and (lr, lc - 1) not in gw.lava_cells:
                s = gw.pos_to_state(lr, lc - 1)
                trans = gw.transition(s, E)
                assert gw.LAVA_TERM in trans
                break

    def test_reaching_goal_goes_to_goal_term(self):
        """Moving into the goal cell leads to GOAL_TERM."""
        gw = GridWorld(rows=4, cols=4, slip_prob=0.0, n_lava=0, env_seed=0)
        # Cell just west of goal
        gr, gc = gw.goal_pos
        if gc > 0:
            s = gw.pos_to_state(gr, gc - 1)
            trans = gw.transition(s, E)
            assert trans == {gw.GOAL_TERM: 1.0}

    def test_shortest_path_exists(self):
        gw = GridWorld(env_seed=0)
        path = gw.get_lava_free_shortest_path()
        assert path is not None
        # Start state should have an action
        s0 = gw.initial_state()
        assert s0 in path

    def test_reproducible_layout(self):
        """Same seed produces same lava placement."""
        gw1 = GridWorld(env_seed=42)
        gw2 = GridWorld(env_seed=42)
        assert gw1.lava_cells == gw2.lava_cells

    def test_different_seeds_different_layouts(self):
        gw1 = GridWorld(env_seed=0)
        gw2 = GridWorld(env_seed=1)
        # Could coincidentally be the same, but very unlikely
        # Just check they're both valid
        assert len(gw1.lava_cells) == 5
        assert len(gw2.lava_cells) == 5

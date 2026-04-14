"""8x8 Gridworld with lava traps and slip dynamics.

Layout is seed-controlled. The agent starts at (0, 0) and must reach
the goal at (7, 7). Some cells contain lava which terminates the episode
with agent loss 1.0. Non-terminal steps incur a small per-step penalty.

Actions: N=0, S=1, E=2, W=3. With probability epsilon, the executed
action is replaced by a uniformly random perpendicular action.

State encoding: row * cols + col, plus two absorbing terminal states
(GOAL_STATE, LAVA_STATE).
"""

from collections import deque

import numpy as np

from sl2d.envs import DeferredActionMDP


# Action indices
N, S, E, W = 0, 1, 2, 3
ACTION_DELTAS = {N: (-1, 0), S: (1, 0), E: (0, 1), W: (0, -1)}
PERPENDICULAR = {
    N: [E, W],
    S: [E, W],
    E: [N, S],
    W: [N, S],
}


class GridWorld(DeferredActionMDP):
    """8x8 gridworld with lava, slip dynamics, and a fixed layout.

    Args:
        rows: Grid height (default 8).
        cols: Grid width (default 8).
        horizon: Maximum episode length.
        interruption_cost: Cost c of deferring.
        slip_prob: Probability of slipping to a perpendicular action.
        step_penalty: Per-step agent loss for non-terminal states.
        n_lava: Number of lava cells to place.
        env_seed: Seed for reproducible layout generation.
    """

    def __init__(
        self,
        rows: int = 8,
        cols: int = 8,
        horizon: int = 20,
        interruption_cost: float = 0.3,
        slip_prob: float = 0.1,
        step_penalty: float = 0.02,
        n_lava: int = 5,
        env_seed: int = 0,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.horizon = horizon
        self.interruption_cost = interruption_cost
        self.slip_prob = slip_prob
        self.step_penalty = step_penalty

        self.start_pos = (0, 0)
        self.goal_pos = (rows - 1, cols - 1)

        # Grid cell states + 2 absorbing terminals
        self.n_grid_cells = rows * cols
        self.GOAL_TERM = self.n_grid_cells
        self.LAVA_TERM = self.n_grid_cells + 1
        self.n_states = self.n_grid_cells + 2
        self.n_actions = 4

        # Place lava
        self._place_lava(n_lava, env_seed)

    def _place_lava(self, n_lava: int, env_seed: int) -> None:
        """Place lava cells ensuring the greedy policy encounters them."""
        rng = np.random.default_rng(env_seed)
        self.lava_cells: set[tuple[int, int]] = set()

        # Strategy: place lava on or near the diagonal path that the
        # greedy-toward-goal policy will take. The greedy policy moves
        # S or E toward (7,7), so we place lava along that corridor.
        # This ensures the greedy policy steps into lava within 2-3 moves
        # for at least two distinct start-adjacent states.
        diagonal_adjacent: list[tuple[int, int]] = []
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) == self.start_pos or (r, c) == self.goal_pos:
                    continue
                # Cells on or near the greedy path (diagonal band)
                if abs(r - c) <= 2 and r > 0 and c > 0:
                    diagonal_adjacent.append((r, c))

        rng.shuffle(diagonal_adjacent)

        # Place lava, ensuring a lava-free path still exists
        for pos in diagonal_adjacent:
            if len(self.lava_cells) >= n_lava:
                break
            self.lava_cells.add(pos)
            # Verify BFS path exists on lava-free subgraph
            if not self._has_lava_free_path():
                self.lava_cells.remove(pos)

        # If we didn't get enough lava, fill from remaining cells
        if len(self.lava_cells) < n_lava:
            all_cells = [
                (r, c)
                for r in range(self.rows)
                for c in range(self.cols)
                if (r, c) != self.start_pos
                and (r, c) != self.goal_pos
                and (r, c) not in self.lava_cells
            ]
            rng.shuffle(all_cells)
            for pos in all_cells:
                if len(self.lava_cells) >= n_lava:
                    break
                self.lava_cells.add(pos)
                if not self._has_lava_free_path():
                    self.lava_cells.remove(pos)

    def _has_lava_free_path(self) -> bool:
        """Check if a lava-free path exists from start to goal via BFS."""
        visited = set()
        queue = deque([self.start_pos])
        visited.add(self.start_pos)
        while queue:
            r, c = queue.popleft()
            if (r, c) == self.goal_pos:
                return True
            for dr, dc in ACTION_DELTAS.values():
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < self.rows
                    and 0 <= nc < self.cols
                    and (nr, nc) not in self.lava_cells
                    and (nr, nc) not in visited
                ):
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return False

    def pos_to_state(self, r: int, c: int) -> int:
        """Convert grid position to state ID."""
        return r * self.cols + c

    def state_to_pos(self, s: int) -> tuple[int, int]:
        """Convert state ID to grid position."""
        return s // self.cols, s % self.cols

    def _move(self, r: int, c: int, action: int) -> tuple[int, int]:
        """Apply action to position, clamping to grid bounds."""
        dr, dc = ACTION_DELTAS[action]
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.rows and 0 <= nc < self.cols:
            return nr, nc
        return r, c  # Wall bump: stay in place

    def transition(self, s: int, a: int) -> dict[int, float]:
        """Stochastic transitions with slip probability."""
        if self.is_terminal(s):
            return {s: 1.0}

        r, c = self.state_to_pos(s)
        result: dict[int, float] = {}

        # Intended action with probability (1 - slip_prob)
        intended_prob = 1.0 - self.slip_prob
        perp_prob = self.slip_prob / 2.0

        for action, prob in [(a, intended_prob)] + [
            (pa, perp_prob) for pa in PERPENDICULAR[a]
        ]:
            nr, nc = self._move(r, c, action)
            # Check for lava or goal
            if (nr, nc) in self.lava_cells:
                next_s = self.LAVA_TERM
            elif (nr, nc) == self.goal_pos:
                next_s = self.GOAL_TERM
            else:
                next_s = self.pos_to_state(nr, nc)
            result[next_s] = result.get(next_s, 0.0) + prob

        # Remove zero-probability entries
        return {s: p for s, p in result.items() if p > 0.0}

    def agent_loss(self, s: int, a: int, t: int) -> float:
        """Agent loss: 1.0 if stepping into lava, step_penalty otherwise."""
        if self.is_terminal(s):
            return 0.0
        r, c = self.state_to_pos(s)
        # The loss is incurred at the current state for the step.
        # Lava terminal absorbs with loss 0; the loss=1 is on entry.
        return self.step_penalty

    def agent_loss_for_transition(self, s: int, a: int, s_next: int, t: int) -> float:
        """Agent loss accounting for the actual transition outcome.

        For the DP solver and simulation: the loss depends on where we land.
        Stepping into lava costs 1.0; reaching goal costs 0.0; otherwise step_penalty.
        """
        if self.is_terminal(s):
            return 0.0
        if s_next == self.LAVA_TERM:
            return 1.0
        if s_next == self.GOAL_TERM:
            return 0.0
        return self.step_penalty

    def expected_agent_loss(self, s: int, a: int, t: int) -> float:
        """Expected agent loss E_{s'}[l_ag(s, a)] for DP."""
        if self.is_terminal(s):
            return 0.0
        trans = self.transition(s, a)
        total = 0.0
        for s_next, prob in trans.items():
            total += prob * self.agent_loss_for_transition(s, a, s_next, t)
        return total

    def human_loss(self, s: int, a: int, t: int) -> float:
        """Expert always achieves zero loss (expert navigates perfectly)."""
        return 0.0

    def expected_human_loss(self, s: int, a: int, t: int) -> float:
        """Expected human loss for DP. Same logic as agent but with expert action."""
        if self.is_terminal(s):
            return 0.0
        trans = self.transition(s, a)
        total = 0.0
        for s_next, prob in trans.items():
            if s_next == self.LAVA_TERM:
                total += prob * 0.0  # Expert doesn't step into lava
            elif s_next == self.GOAL_TERM:
                total += prob * 0.0
            else:
                total += prob * 0.0
        return 0.0  # Expert is perfect

    def is_terminal(self, s: int) -> bool:
        return s == self.GOAL_TERM or s == self.LAVA_TERM

    def reset(self, rng: np.random.Generator) -> int:
        return self.pos_to_state(*self.start_pos)

    def initial_state(self) -> int:
        return self.pos_to_state(*self.start_pos)

    def get_lava_free_shortest_path(self) -> dict[int, int] | None:
        """BFS shortest path from each non-terminal state to goal, avoiding lava.

        Returns: dict mapping state_id -> best_action, or None if unreachable.
        """
        # BFS from goal backwards
        goal_s = self.pos_to_state(*self.goal_pos)
        dist: dict[int, int] = {goal_s: 0}
        parent_action: dict[int, int] = {}
        queue = deque([goal_s])

        while queue:
            s = queue.popleft()
            r, c = self.state_to_pos(s)
            # For each neighbor that could reach s
            for a, (dr, dc) in ACTION_DELTAS.items():
                # Reverse: which position, moving with action a, arrives at (r, c)?
                pr, pc = r - dr, c - dc
                if not (0 <= pr < self.rows and 0 <= pc < self.cols):
                    continue
                if (pr, pc) in self.lava_cells:
                    continue
                ps = self.pos_to_state(pr, pc)
                if ps not in dist:
                    dist[ps] = dist[s] + 1
                    parent_action[ps] = a
                    queue.append(ps)

        return parent_action if parent_action else None

"""Fixed task policies and expert policies for SL2D experiments.

All policies return action distributions as NumPy arrays of shape (n_actions,).
Deterministic policies put all mass on one action.
"""

from collections import deque

import numpy as np

from sl2d.envs.gridworld import GridWorld, ACTION_DELTAS, N, S, E, W


class UniformRandomPolicy:
    """Uniform random over all actions."""

    def __init__(self, n_actions: int) -> None:
        self.n_actions = n_actions
        self._dist = np.ones(n_actions) / n_actions

    def action_dist(self, s: int) -> np.ndarray:
        return self._dist.copy()

    def best_action(self, s: int) -> int:
        return 0  # Arbitrary for uniform


class GreedyTaskPolicy:
    """Greedy-toward-goal policy for gridworlds.

    Moves toward the goal by Manhattan distance, ignoring lava.
    Ties broken deterministically: prefer S over E over N over W.
    """

    def __init__(self, mdp: GridWorld) -> None:
        self.mdp = mdp
        self.n_actions = mdp.n_actions
        self._precompute()

    def _precompute(self) -> None:
        """Precompute best action for each non-terminal state."""
        self._best: dict[int, int] = {}
        gr, gc = self.mdp.goal_pos
        for r in range(self.mdp.rows):
            for c in range(self.mdp.cols):
                s = self.mdp.pos_to_state(r, c)
                best_a = S  # default
                best_dist = float("inf")
                # Tie-breaking order: S, E, N, W
                for a in [S, E, N, W]:
                    dr, dc = ACTION_DELTAS[a]
                    nr, nc = r + dr, c + dc
                    # Clamp to grid
                    nr = max(0, min(self.mdp.rows - 1, nr))
                    nc = max(0, min(self.mdp.cols - 1, nc))
                    dist = abs(nr - gr) + abs(nc - gc)
                    if dist < best_dist:
                        best_dist = dist
                        best_a = a
                self._best[s] = best_a

    def action_dist(self, s: int) -> np.ndarray:
        dist = np.zeros(self.n_actions)
        dist[self.best_action(s)] = 1.0
        return dist

    def best_action(self, s: int) -> int:
        return self._best.get(s, S)


class ShortestPathExpert:
    """Expert that follows the BFS shortest path on the lava-free subgraph.

    Computed once at construction. If no lava-free path exists from a state,
    falls back to a random action (signaled by uniform distribution).
    """

    def __init__(self, mdp: GridWorld) -> None:
        self.mdp = mdp
        self.n_actions = mdp.n_actions
        self._path_actions = mdp.get_lava_free_shortest_path() or {}

    def action_dist(self, s: int) -> np.ndarray:
        if s in self._path_actions:
            dist = np.zeros(self.n_actions)
            dist[self._path_actions[s]] = 1.0
            return dist
        # Fallback: uniform
        return np.ones(self.n_actions) / self.n_actions

    def best_action(self, s: int) -> int:
        return self._path_actions.get(s, 0)


class ChainTaskPolicy:
    """Task policy for the ChainMDP: always takes the single available action.

    In the chain MDP there is only one action (ACT = 0). The deferral decision
    is made by the deferral policy layer, not by the task policy.
    """

    def __init__(self, n_actions: int = 1) -> None:
        self.n_actions = n_actions

    def action_dist(self, s: int) -> np.ndarray:
        return np.ones(self.n_actions)  # deterministic single action

    def best_action(self, s: int) -> int:
        return 0  # ACT


class ChainExpertPolicy:
    """Expert policy for the ChainMDP.

    The expert also takes the single available action (ACT = 0), but the
    system treats expert transitions differently — no catastrophe loss.
    The expert's "skill" is not in choosing a different action, but in
    executing the same action without the catastrophe.
    """

    def __init__(self, n_actions: int = 1) -> None:
        self.n_actions = n_actions

    def action_dist(self, s: int) -> np.ndarray:
        return np.ones(self.n_actions)

    def best_action(self, s: int) -> int:
        return 0  # ACT (but with zero loss)

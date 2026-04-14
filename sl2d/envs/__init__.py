"""MDP environments for SL2D experiments."""

from abc import ABC, abstractmethod

import numpy as np


class DeferredActionMDP(ABC):
    """Abstract base class for MDPs with a deferral option.

    All concrete environments implement this interface so that the DP solver,
    AC-DVH loop, and evaluation code work without modification.
    """

    n_states: int
    n_actions: int
    horizon: int
    interruption_cost: float  # c in the paper

    @abstractmethod
    def transition(self, s: int, a: int) -> dict[int, float]:
        """Return {next_state: probability} for taking action a in state s."""

    @abstractmethod
    def agent_loss(self, s: int, a: int, t: int) -> float:
        """Agent loss l_ag_t(s, a), in [0, 1]."""

    @abstractmethod
    def human_loss(self, s: int, a: int, t: int) -> float:
        """Human/expert loss l_hum_t(s, a), in [0, 1]."""

    @abstractmethod
    def is_terminal(self, s: int) -> bool:
        """Whether s is an absorbing terminal state."""

    @abstractmethod
    def reset(self, rng: np.random.Generator) -> int:
        """Return the initial state. May be stochastic."""

    def initial_state(self) -> int:
        """Return the deterministic initial state (for DP evaluation)."""
        return self.reset(np.random.default_rng(0))

    def sample_transition(self, s: int, a: int, rng: np.random.Generator) -> int:
        """Sample a next state from the transition distribution."""
        trans = self.transition(s, a)
        states = list(trans.keys())
        probs = np.array([trans[s_] for s_ in states])
        return states[rng.choice(len(states), p=probs)]

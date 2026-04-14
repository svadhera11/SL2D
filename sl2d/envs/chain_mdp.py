"""Chain MDP from Appendix A of the SL2D paper.

Construction: floor(H/2) independent 2-step traps in a linear chain.
The agent MUST traverse all traps — there is no escape.

Each trap has two steps (step 0 and step 1). The agent always progresses
to the next state regardless of whether it defers or not. The difference
is the LOSS incurred:

  - Acting at step 0: loss 0, move to step 1. (Harmless.)
  - Acting at step 1: loss 1 (catastrophe), move to next trap or terminal.
  - Deferring at any step: loss 0 (expert handles it), move to next state.
    The deferral cost c is added by the system (not part of l_ag or l_hum).

Since agent_loss(s, a=ACT) = 0 at step 0 states, the myopic rule (which
compares per-state l_ag vs l_hum + c) never defers there — it sees no
reason to. At step 1, agent_loss is also 0 (the catastrophe is a
transition cost), so myopic never defers there either.

The optimal policy defers at step 0 of each trap (or step 1) to avoid
the catastrophe. Optimal cost: floor(H/2) * c. Myopic cost: floor(H/2) * 1.
Gap: floor(H/2) * (1 - c).

State encoding:
  - States 0..2K-1: trap states (K = n_traps = floor(H/2))
  - State 2K: TERMINAL (absorbing, zero loss)
  State i corresponds to trap i//2, step i%2.
"""

import numpy as np

from sl2d.envs import DeferredActionMDP


class ChainMDP(DeferredActionMDP):
    """Chain MDP with concatenated 2-step traps.

    The agent traverses a linear chain of 2K states (K traps of 2 steps each).
    At step 1 of each trap, acting incurs a catastrophe loss of 1.0 (as a
    transition cost). The myopic rule sees agent_loss=0 everywhere and never
    defers. The optimal rule defers at step 0 of each trap.

    Args:
        horizon: Total horizon H. Number of traps = floor(H/2).
        interruption_cost: Cost c of deferring to the expert.
        catastrophe_loss: Transition cost at step 1 of each trap (default 1.0).
    """

    def __init__(
        self,
        horizon: int,
        interruption_cost: float,
        catastrophe_loss: float = 1.0,
    ) -> None:
        self.horizon = horizon
        self.interruption_cost = interruption_cost
        self.catastrophe_loss = catastrophe_loss

        self.n_traps = horizon // 2
        self.n_trap_states = self.n_traps * 2
        self.TERMINAL = self.n_trap_states
        self.n_states = self.n_trap_states + 1
        self.n_actions = 1  # Only ACT; deferral is handled by the deferral policy

    def _trap_and_step(self, s: int) -> tuple[int, int] | None:
        """Decode state to (trap_index, step). None for terminal."""
        if s >= self.n_trap_states:
            return None
        return s // 2, s % 2

    def transition(self, s: int, a: int) -> dict[int, float]:
        """Deterministic: always advance to the next state in the chain.

        Both agent and expert advance to the same next state.
        The difference is only in the loss incurred.
        """
        if self.is_terminal(s):
            return {s: 1.0}
        # Next state is always s+1 (linear chain)
        next_s = s + 1
        if next_s > self.TERMINAL:
            next_s = self.TERMINAL
        return {next_s: 1.0}

    def agent_loss(self, s: int, a: int, t: int) -> float:
        """Per-state agent loss: always 0."""
        return 0.0

    def myopic_agent_loss(self, s: int, a: int, t: int) -> float:
        """What the myopic rule sees: always 0.

        The catastrophe is a transition cost invisible to the myopic rule,
        which creates the Omega(H) suboptimality gap.
        """
        return 0.0

    def agent_loss_for_transition(self, s: int, a: int, s_next: int, t: int) -> float:
        """Transition-based agent loss.

        Catastrophe: 1.0 when the agent acts at step 1 of any trap.
        """
        if self.is_terminal(s):
            return 0.0
        info = self._trap_and_step(s)
        if info is None:
            return 0.0
        _, step = info
        if step == 1:
            return self.catastrophe_loss
        return 0.0

    def expected_agent_loss(self, s: int, a: int, t: int) -> float:
        """Expected agent loss (transition-based). Used by DP solver."""
        if self.is_terminal(s):
            return 0.0
        trans = self.transition(s, a)
        total = 0.0
        for s_next, prob in trans.items():
            total += prob * self.agent_loss_for_transition(s, a, s_next, t)
        return total

    def human_loss(self, s: int, a: int, t: int) -> float:
        """Expert always achieves zero loss (no catastrophe)."""
        return 0.0

    def is_terminal(self, s: int) -> bool:
        return s == self.TERMINAL

    def reset(self, rng: np.random.Generator) -> int:
        return 0

    def initial_state(self) -> int:
        return 0

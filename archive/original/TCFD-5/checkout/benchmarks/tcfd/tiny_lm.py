"""Online action-token LM for the TCFD stream, a separate backpropagation control."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

OBSERVATIONS = 6
WINDOW = 4
WIDTH = 16


class Decoder(nn.Module):
    """One pre-norm decoder block without cross-attention, with tied token logits."""

    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(OBSERVATIONS + 2, WIDTH)
        self.positions = nn.Embedding(WINDOW, WIDTH)
        nn.init.normal_(self.tokens.weight, std=0.1)
        nn.init.normal_(self.positions.weight, std=0.05)
        self.block = nn.TransformerEncoderLayer(
            WIDTH,
            nhead=2,
            dim_feedforward=24,
            activation="gelu",
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(WIDTH)
        self.register_buffer("mask", torch.ones(WINDOW, WINDOW, dtype=torch.bool).triu(1))

    def forward(self, context: tuple[int, ...]) -> torch.Tensor:
        length = len(context)
        x = self.tokens(torch.tensor(context, device="cpu")) + self.positions.weight[:length]
        x = self.block(x[None], src_mask=self.mask[:length, :length])
        return F.linear(self.norm(x[0]), self.tokens.weight)


class TinyLM:
    """Fit one next-token example per signed outcome, with no observation loss.

    The two-action payoff is exhaustive. Its sign and the executed action identify
    the paid token. A neutral cue has no such target. Only observations enter the
    rolling window, never actions, rewards, trial numbers or episode labels.
    """

    def __init__(self, seed: int):
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            self.model = Decoder()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.005, betas=(0.5, 0.999))
        self.context = ()
        self.pending = None
        self.updates = self.forward_tokens = self.backward_tokens = 0

    def _learn(self, reward: float):
        context, action = self.pending
        paid = action if reward > 0 else 1 - action
        # Recompute the old decision after a possible sense(), before the new proposal.
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(context)[-1]
        target = torch.tensor(OBSERVATIONS + paid, device="cpu")
        F.cross_entropy(logits, target).backward()
        self.optimizer.step()
        self.updates += 1
        self.forward_tokens += len(context)
        self.backward_tokens += len(context)

    @torch.no_grad()
    def _choose(self, context: tuple[int, ...]) -> int:
        return int(self.model(context)[-1, OBSERVATIONS:].argmax())

    @staticmethod
    def _check(token: int):
        if not isinstance(token, int) or not 0 <= token < OBSERVATIONS:
            raise ValueError("expected an observation token")

    def sense(self, token: int):
        self._check(token)
        self.context = (*self.context, token)[-WINDOW:]

    def issue(self, token: int, reward: float | None, terminal: bool = False) -> int:
        self._check(token)
        if (self.pending is None) != (reward is None):
            raise ValueError("each issued action needs one outcome")
        if reward is not None:
            if reward not in (-1, 0, 1):
                raise ValueError("expected a signed outcome or neutral cue")
            if reward:
                self._learn(reward)
        self.sense(token)
        action = self._choose(self.context)
        self.forward_tokens += len(self.context)
        if terminal:
            self.context = ()
            self.pending = None
        else:
            self.pending = (self.context, action)
        return action

    def probe(self, token: int) -> int:
        """One isolated forward token, outside the life ledger."""
        self._check(token)
        return self._choose((token,))

    def ledger(self) -> dict:
        return dict(
            parameters=sum(p.numel() for p in self.model.parameters()),
            updates=self.updates,
            forward_tokens=self.forward_tokens,
            backward_tokens=self.backward_tokens,
        )

    def state_dict(self) -> dict:
        return deepcopy(
            dict(
                model=self.model.state_dict(),
                optimizer=self.optimizer.state_dict(),
                context=self.context,
                pending=self.pending,
                ledger=self.ledger(),
            )
        )

    def load_state_dict(self, state: dict):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(deepcopy(state["optimizer"]))
        self.context = state["context"]
        self.pending = state["pending"]
        self.updates = state["ledger"]["updates"]
        self.forward_tokens = state["ledger"]["forward_tokens"]
        self.backward_tokens = state["ledger"]["backward_tokens"]

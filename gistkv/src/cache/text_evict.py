"""Spoken-text eviction: bound the text part of the sink too.

On long-form the pinned text prompt dominates the bounded cache (v2 benchmark: ~1,172
text patches vs ~1,425 audio), which caps the memory multiplier. Text the model has
already spoken is plausibly no longer needed. This tracker estimates reading progress
from where one probe layer's attention sits inside the text, and lets every layer's
cache drop text that lies more than `lookback` tokens behind that point.

Protected, never dropped: the first `protect_head` sink positions (the reference-audio
prefix in clone mode) and the last `protect_tail` positions (the audio-start token).

Consistency across layers: the probe layer PROPOSES a new cutoff; the first base_lm
layer COMMITS it at the start of the next decode step, so every layer of a step sees
the same cutoff. The cutoff only moves forward.
"""
import math

import torch


class TextEvictTracker:
    def __init__(self, lookback: int, protect_head: int = 0, protect_tail: int = 1):
        if lookback < 0:
            raise ValueError("lookback must be >= 0")
        self.lookback = lookback
        self.protect_tail = protect_tail
        self.default_head = protect_head
        self.reset()

    def reset(self):
        self.protect_head = self.default_head
        self.S0 = None          # prompt length, set by the first set_sink of a generation
        self.cutoff = None      # committed: evictable text positions < cutoff are dropped
        self.proposed = None

    @property
    def span(self):
        """[start, end) absolute positions of evictable text."""
        return self.protect_head, self.S0 - self.protect_tail

    def on_prefill(self, S: int):
        if self.S0 is None:
            self.S0 = S
            self.cutoff = self.proposed = self.protect_head

    def propose(self, probs: torch.Tensor, positions: torch.Tensor):
        """probs over the currently-held evictable text keys (sums to 1), their absolute positions."""
        if probs.numel() == 0:
            return
        centroid = float((probs.float() * positions.float()).sum())
        start, end = self.span
        c = min(max(start, math.floor(centroid) - self.lookback), end)
        self.proposed = max(self.proposed, c)

    def commit(self):
        if self.proposed is not None:
            self.cutoff = max(self.cutoff, self.proposed)

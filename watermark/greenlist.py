"""Green-list watermark of Kirchenbauer et al. (2023), previous-token seeding.

Permutations always come from a CPU generator, so text generated on a Colab GPU
can be detected on any other machine.
"""

import math
from functools import lru_cache

import torch
from transformers import LogitsProcessor


class GreenList:
    def __init__(self, vocab_size, gamma, hash_key):
        self.vocab_size = vocab_size
        self.gamma = gamma
        self.hash_key = hash_key
        self.green_size = int(vocab_size * gamma)
        self.mask = lru_cache(maxsize=8192)(self._mask)

    def _mask(self, prev_token):
        """Boolean vector over the vocabulary: True = green after prev_token."""
        generator = torch.Generator().manual_seed(self.hash_key * prev_token % (2 ** 63))
        perm = torch.randperm(self.vocab_size, generator=generator)
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        mask[perm[:self.green_size]] = True
        return mask

    def detect(self, ids, prefix_token=None, ignore_repeated=False):
        """One-proportion z-test on the number of green tokens.

        The first token has no predecessor unless prefix_token is given.
        ignore_repeated counts each (previous, current) pair only once.
        """
        if prefix_token is not None:
            ids = [prefix_token] + list(ids)
        pairs = list(zip(ids[:-1], ids[1:]))
        if ignore_repeated:
            pairs = list(dict.fromkeys(pairs))
        total = len(pairs)
        if total == 0:
            return {"z": 0.0, "green": 0, "total": 0}
        green = sum(bool(self.mask(prev)[cur]) for prev, cur in pairs)
        expected = self.gamma * total
        z = (green - expected) / math.sqrt(total * self.gamma * (1 - self.gamma))
        return {"z": z, "green": green, "total": total}


class GreenListLogitsProcessor(LogitsProcessor):
    """Adds delta to the logit of every green token."""

    def __init__(self, greenlist, delta):
        self.greenlist = greenlist
        self.delta = delta

    def __call__(self, input_ids, scores):
        masks = torch.stack([self.greenlist.mask(t) for t in input_ids[:, -1].tolist()])
        # Models can pad the output layer past greenlist.vocab_size; leave the rest alone.
        bias = torch.zeros_like(scores)
        bias[:, :self.greenlist.vocab_size] = masks.to(scores.device, scores.dtype) * self.delta
        return scores + bias

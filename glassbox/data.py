"""Training data: random letters in which a chunk is later repeated.

The letters are random, so there is no "language" to memorise. The only way to
beat guessing is to notice that a chunk has been seen before *in this sequence*
and copy what came next. That is in-context learning in its simplest form.
"""

import torch

LETTERS = "abcdefghijklmnopqrstuvwxyz"
BOS = len(LETTERS)  # marks the start of a sequence
VOCAB = len(LETTERS) + 1


def encode(text: str) -> list[int]:
    return [BOS] + [LETTERS.index(c) for c in text]


def decode(tokens) -> str:
    return "".join("^" if t == BOS else LETTERS[t] for t in tokens)


def make_batch(batch: int, length: int, rng: torch.Generator):
    """Return tokens (batch, length + 1) and a mask of predictable positions.

    Each sequence is random letters, with one chunk pasted again at a random
    later place. `mask[b, i]` is True when token i + 1 can be predicted from
    token i because both are inside the pasted copy.
    """
    tokens = torch.randint(0, len(LETTERS), (batch, length + 1), generator=rng)
    tokens[:, 0] = BOS
    size = torch.randint(6, length // 2, (batch, 1), generator=rng)
    # First copy starts at `src`, second at `dst`, without overlapping.
    room = length + 1 - 2 * size
    src = 1 + (torch.rand(batch, 1, generator=rng) * room).long()
    gap = length + 1 - src - 2 * size
    dst = src + size + (torch.rand(batch, 1, generator=rng) * (gap + 1)).long()

    pos = torch.arange(length + 1).expand(batch, -1)
    inside = (pos >= dst) & (pos < dst + size)
    tokens = torch.where(inside, tokens.gather(1, (pos - dst + src).clamp(0, length)), tokens)
    # Predicting token i + 1 needs token i to be in the copy already.
    mask = inside[:, 1:] & inside[:, :-1]
    return tokens, mask

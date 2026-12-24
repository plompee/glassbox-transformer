"""Measurements: how well the model copies, and which head does which job."""

import torch

from .data import LETTERS, BOS, make_batch


@torch.no_grad()
def copy_accuracy(model, keep=None, batch=512, seed=10_000):
    """Share of predictable letters that the model gets right, and their loss."""
    rng = torch.Generator().manual_seed(seed)
    tokens, mask = make_batch(batch, model.cfg.context, rng)
    logits, _ = model(tokens[:, :-1], keep)
    target = tokens[:, 1:]
    right = (logits.argmax(-1) == target)[mask].float().mean().item()
    loss = -logits.log_softmax(-1).gather(-1, target[..., None])[..., 0][mask].mean().item()
    return right, loss


def repeated_batch(batch, half, seed):
    """Random letters, then exactly the same letters again."""
    rng = torch.Generator().manual_seed(seed)
    first = torch.randint(0, len(LETTERS), (batch, half), generator=rng)
    return torch.cat([torch.full((batch, 1), BOS), first, first], dim=1)


@torch.no_grad()
def head_scores(model, batch=256, seed=20_000):
    """Two scores per head, each the average attention paid to one place.

    previous:  the letter just before the current one.
    induction: the letter that came *after* the last time we saw this letter.
    """
    half = (model.cfg.context - 1) // 2
    _, patterns = model(repeated_batch(batch, half, seed))
    length = 2 * half + 1
    here = torch.arange(1, length)
    second = torch.arange(half + 1, length)
    previous = torch.stack([p[:, :, here, here - 1].mean((0, 2)) for p in patterns])
    induction = torch.stack([p[:, :, second, second - half + 1].mean((0, 2)) for p in patterns])
    return previous, induction


def switch_off(cfg, *heads):
    keep = torch.ones(cfg.layers, cfg.heads)
    for layer, head in heads:
        keep[layer, head] = 0
    return keep

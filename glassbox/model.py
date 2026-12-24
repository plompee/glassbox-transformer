"""The transformer, written out by hand so that every step is visible.

There are no MLP layers. Attention is the only thing that can move information
between letters, so whatever the model learns has to live in the attention heads.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class Config:
    vocab: int = 27
    context: int = 48
    width: int = 64
    heads: int = 4
    layers: int = 2


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.heads = cfg.heads
        self.head_width = cfg.width // cfg.heads
        self.q = nn.Linear(cfg.width, cfg.width, bias=False)
        self.k = nn.Linear(cfg.width, cfg.width, bias=False)
        self.v = nn.Linear(cfg.width, cfg.width, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)

    def forward(self, x, position, keep):
        batch, length, width = x.shape

        def split(y):  # (batch, length, width) -> (batch, head, length, head_width)
            return y.view(batch, length, self.heads, self.head_width).transpose(1, 2)

        # Position is added to queries and keys only. The residual stream that
        # values are read from therefore never contains "where", only "what".
        q, k, v = split(self.q(x + position)), split(self.k(x + position)), split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_width)
        future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        pattern = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        mixed = pattern @ v
        # keep[h] is 1 normally and 0 to silence head h.
        mixed = mixed * keep.view(1, self.heads, 1, 1)
        return self.out(mixed.transpose(1, 2).reshape(batch, length, width)), pattern


class Layer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.width)
        self.attention = Attention(cfg)

    def forward(self, x, position, keep):
        out, pattern = self.attention(self.norm(x), position, keep)
        return x + out, pattern


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.unembed = nn.Linear(cfg.width, cfg.vocab, bias=False)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, std=0.05)

    def forward(self, tokens, keep=None):
        """Return logits and each layer's attention pattern.

        `keep` is (layers, heads) of ones and zeros; a zero switches a head off.
        """
        if keep is None:
            keep = torch.ones(self.cfg.layers, self.cfg.heads, device=tokens.device)
        x = self.token(tokens)
        position = self.position.weight[: tokens.shape[1]]
        patterns = []
        for i, layer in enumerate(self.layers):
            x, pattern = layer(x, position, keep[i])
            patterns.append(pattern)
        return self.unembed(self.norm(x)), patterns

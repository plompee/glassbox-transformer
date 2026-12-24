"""Train the model and save checkpoints: python -m glassbox.train --layers 2 --seed 0"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import make_batch
from .measure import copy_accuracy, head_scores
from .model import Config, Transformer


def train(layers=2, seed=0, steps=1500, batch=128, lr=2e-3, every=25, log=print):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1)
    cfg = Config(layers=layers)
    model = Transformer(cfg)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    history, checkpoints = [], {}
    for step in range(steps + 1):
        if step % every == 0:
            accuracy, loss = copy_accuracy(model)
            previous, induction = head_scores(model)
            history.append(
                dict(step=step, accuracy=accuracy, loss=loss,
                     previous=previous.tolist(), induction=induction.tolist())
            )
            checkpoints[step] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if step % (every * 20) == 0:
                log(f"layers {layers} seed {seed} step {step:5d}  copy accuracy {accuracy:.3f}  "
                    f"best previous {previous.max():.2f}  best induction {induction.max():.2f}")
        tokens, _ = make_batch(batch, cfg.context, rng)
        logits, _ = model(tokens[:, :-1])
        # The loss covers every letter, including the unpredictable ones. The
        # model is never told which positions are part of a repeat.
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab), tokens[:, 1:].reshape(-1))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model, history, checkpoints


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", default="runs")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    _, history, checkpoints = train(args.layers, args.seed, args.steps)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    name = f"L{args.layers}-s{args.seed}"
    (out / f"{name}.json").write_text(json.dumps(history))
    torch.save({"layers": args.layers, "checkpoints": checkpoints}, out / f"{name}.pt")


if __name__ == "__main__":
    main()

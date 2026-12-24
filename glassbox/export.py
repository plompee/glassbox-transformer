"""Turn training runs into results/results.json and web/weights.js.

python -m glassbox.export            (after training seeds 0-4 with 1 and 2 layers)
"""

import base64
import json
import statistics
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .measure import copy_accuracy, head_scores, switch_off
from .model import Config, Transformer

STEPS = [0, 100, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 1000, 1500]


def load(path, step=None):
    run = torch.load(path)
    step = max(run["checkpoints"]) if step is None else step
    model = Transformer(Config(layers=run["layers"]))
    model.load_state_dict(run["checkpoints"][step])
    return model


def ablations(model):
    """Copy accuracy with nothing off, each head off, and the strongest pair alone."""
    cfg = model.cfg
    previous, induction = head_scores(model)
    rows = {"none": copy_accuracy(model)[0]}
    for layer, head in product(range(cfg.layers), range(cfg.heads)):
        rows[f"{layer + 1}.{head + 1}"] = copy_accuracy(model, switch_off(cfg, (layer, head)))[0]
    for layer in range(cfg.layers):
        everything = [(layer, h) for h in range(cfg.heads)]
        rows[f"layer {layer + 1}"] = copy_accuracy(model, switch_off(cfg, *everything))[0]
    return dict(accuracy=rows, previous=previous.tolist(), induction=induction.tolist())


def pack(model):
    """All weights as one float16 array, in state_dict order."""
    flat = np.concatenate([p.detach().numpy().ravel() for p in model.state_dict().values()])
    return base64.b64encode(flat.astype("<f2").tobytes()).decode()


def main(runs=Path("runs")):
    results = {"runs": []}
    for path in sorted(runs.glob("*.pt")):
        layers, seed = int(path.stem[1]), int(path.stem.split("-s")[1])
        results["runs"].append(dict(layers=layers, seed=seed, **ablations(load(path)),
                                    history=json.loads(path.with_suffix(".json").read_text())))
    results["summary"] = {}
    for layers in (1, 2):
        final = [r["accuracy"]["none"] for r in results["runs"] if r["layers"] == layers]
        results["summary"][f"{layers} layer"] = dict(
            seeds=len(final), mean=statistics.mean(final), low=min(final), high=max(final))
    Path("results").mkdir(exist_ok=True)
    Path("results/results.json").write_text(json.dumps(results))

    models = {}
    for layers in (1, 2):
        path = runs / f"L{layers}-s0.pt"
        first = load(path)
        history = json.loads(path.with_suffix(".json").read_text())
        models[layers] = dict(
            config=vars(first.cfg),
            shapes=[[name, list(p.shape)] for name, p in first.state_dict().items()],
            history=[[h["step"], round(h["accuracy"], 4)] for h in history],
            checkpoints={s: pack(load(path, s)) for s in STEPS},
        )
    Path("web/weights.js").write_text("globalThis.GLASSBOX_WEIGHTS = " + json.dumps(models) + ";\n")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()

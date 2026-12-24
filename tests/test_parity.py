"""The JavaScript engine must agree with PyTorch, or the demo would be fiction."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from glassbox.data import encode
from glassbox.model import Config, Transformer

ROOT = Path(__file__).parents[1]
SCRIPT = """
require("./web/engine.js"); require("./web/weights.js");
const { layers, step, text, keep } = JSON.parse(process.argv[1]);
const model = Glassbox.load(GLASSBOX_WEIGHTS[layers], step);
const weights = Object.fromEntries(Object.entries(model.weights).map(([k, v]) => [k, [...v]]));
console.log(JSON.stringify({ weights, ...Glassbox.run(model, Glassbox.encode(text), keep) }));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("layers,step", [(1, 1500), (2, 0), (2, 300), (2, 1500)])
@pytest.mark.parametrize("off", [None, (0, 1)])
def test_same_answers_as_pytorch(layers, step, off):
    text = "mxqtrvbkmxqtrvb"
    keep = torch.ones(layers, 4)
    if off:
        keep[off] = 0
    job = dict(layers=layers, step=step, text=text, keep=keep.bool().tolist())
    done = subprocess.run(["node", "-e", SCRIPT, json.dumps(job)], cwd=ROOT,
                          capture_output=True, text=True, check=True)
    js = json.loads(done.stdout)

    model = Transformer(Config(layers=layers))
    shapes = {k: v.shape for k, v in model.state_dict().items()}
    model.load_state_dict({k: torch.tensor(js["weights"][k]).view(s) for k, s in shapes.items()})
    with torch.no_grad():
        logits, patterns = model(torch.tensor([encode(text)]), keep)
    np.testing.assert_allclose(js["probabilities"], logits.softmax(-1)[0], atol=1e-4)
    for layer in range(layers):
        for head in range(4):
            for to, row in enumerate(js["patterns"][layer][head]):
                np.testing.assert_allclose(row, patterns[layer][0, head, to, : to + 1], atol=1e-4)

# Glassbox Transformer

A transformer small enough to take apart. It learns one trick, continuing a repeated pattern, and this project shows how the trick works inside the model: which attention heads do it, when it appears during training, and what breaks when you switch parts off.

![The demo: arcs show where each attention head looks while the model continues a repeated run of letters](docs/demo.png)

**Try it:** download the repository and open `web/index.html`. There is nothing to install. The model runs in the browser, in JavaScript written for this project.

## What I found

The training data is random letters in which one chunk is pasted twice. There is no language to memorise, so the only way to beat guessing is to look back, find the earlier copy and continue it. I trained each model five times from different random starts, and scored the letters that could be predicted.

| Model | Letters copied correctly | Range over 5 runs |
|---|---|---|
| Guessing | 3.8% | |
| One layer | 21.0% | 20.7% to 21.2% |
| **Two layers** | **96.3%** | 95.9% to 96.7% |

One layer is not enough, because the trick takes two steps:

1. A head in layer 1 looks one letter back, and notes for every letter which letter came before it.
2. A head in layer 2 searches those notes for the current letter. That lands on the letter that followed it last time, which it copies.

Switching heads off in the trained two-layer models supports this (seed 0 shown, the others behave the same way):

| Switched off | Letters copied correctly |
|---|---|
| Nothing | 96% |
| All of layer 1 | 7% |
| All of layer 2 | 4% |
| Any single head | 84% to 96% |

Layer 2 is useless without layer 1. Single heads matter less, because the other heads in the layer do the same job. In some runs one layer 1 head matters more: the worst single loss in all five runs left 62%.

The skill also arrives suddenly. In seed 0 accuracy crept up to 19% by step 250, then jumped to 54% by step 300. You can drag through this moment in the demo.

This circuit is called an induction head. It was described by [Elhage et al. (2021)](https://transformer-circuits.pub/2021/framework/index.html) and [Olsson et al. (2022)](https://arxiv.org/abs/2209.11895). This project reproduces the idea at a very small scale. It does not claim a new result, and it does not show that large models work the same way.

## Run it

You need [uv](https://docs.astral.sh/uv/). A training run takes a few minutes on a laptop CPU.

```bash
uv run pytest                                          # 15 tests
uv run python -m glassbox.train --layers 2 --seed 0    # train one model
```

To rebuild every number above and the demo's weights:

```bash
for layers in 1 2; do for seed in 0 1 2 3 4; do
  uv run python -m glassbox.train --layers $layers --seed $seed
done; done
uv run python -m glassbox.export                       # results/results.json and web/weights.js
```

## How it is built

| File | What it does |
|---|---|
| `glassbox/data.py` | Makes the random sequences, and marks which letters can be predicted |
| `glassbox/model.py` | The transformer in PyTorch, with attention written out by hand |
| `glassbox/measure.py` | Scores copying, scores each head's job, switches heads off |
| `web/engine.js` | The same model again in plain JavaScript |
| `tests/test_parity.py` | Checks that the JavaScript and PyTorch versions agree |

Some choices worth explaining:

- **No MLP layers.** Only attention can move information between letters, so whatever the model learns has to be in the heads.
- **Position goes into queries and keys, not values.** Heads can use position to decide where to look, but what they copy is only about letters. This makes the heads easier to read.
- **The loss covers every letter,** including the ones nobody could predict. The model is never told where the repeats are.
- **Two versions of the model, one test.** The demo would be worthless if the browser version drifted from the trained one, so the tests compare every probability and every attention weight to within 0.0001.

## Limits

- The model has about 40,000 weights and knows 26 letters. It cannot write text.
- "Looks one letter back" is an average. In these models the layer 1 heads share that job and also look at other places.
- The demo scores 40 fixed sequences that repeat in full, which is easier than the random-length repeats in the tables above, so its number is slightly higher.

## License

MIT

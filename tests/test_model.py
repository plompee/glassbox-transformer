import torch

from glassbox.data import BOS, LETTERS, decode, encode, make_batch
from glassbox.measure import head_scores, repeated_batch, switch_off
from glassbox.model import Config, Transformer


def test_encode_round_trip():
    assert decode(encode("hello")) == "^hello"


def test_every_predictable_letter_can_be_found_earlier():
    tokens, mask = make_batch(64, 48, torch.Generator().manual_seed(0))
    assert mask.any(dim=1).all()
    for row, marked in zip(tokens.tolist(), mask.tolist()):
        assert row[0] == BOS
        for i, predictable in enumerate(marked):
            if predictable:
                # The pair (this letter, next letter) already appeared.
                pairs = {(row[j], row[j + 1]) for j in range(i)}
                assert (row[i], row[i + 1]) in pairs


def test_letters_outside_the_copy_are_random():
    tokens, _ = make_batch(2000, 48, torch.Generator().manual_seed(1))
    share = torch.bincount(tokens[:, 1:].reshape(-1), minlength=26)[:26] / tokens[:, 1:].numel()
    assert (share - 1 / len(LETTERS)).abs().max() < 0.005


def test_model_cannot_see_the_future():
    model = Transformer(Config())
    tokens = torch.randint(0, 26, (1, 20))
    changed = tokens.clone()
    changed[0, 12:] = (changed[0, 12:] + 1) % 26
    a, b = model(tokens)[0], model(changed)[0]
    assert torch.allclose(a[0, :12], b[0, :12], atol=1e-6)
    assert not torch.allclose(a[0, 12:], b[0, 12:])


def test_attention_sums_to_one():
    _, patterns = Transformer(Config())(torch.randint(0, 26, (3, 20)))
    for pattern in patterns:
        assert torch.allclose(pattern.sum(-1), torch.ones(3, 4, 20), atol=1e-5)


def test_all_heads_off_leaves_only_the_current_letter():
    cfg = Config()
    model = Transformer(cfg)
    keep = switch_off(cfg, *[(l, h) for l in range(2) for h in range(4)])
    logits, _ = model(torch.tensor([[1, 5, 9, 5]]), keep)
    assert torch.allclose(logits[0, 1], logits[0, 3], atol=1e-6)


def test_head_scores_recognise_a_perfect_induction_head():
    class Fake:
        cfg = Config(layers=1, heads=1)

        def __call__(self, tokens):
            n = tokens.shape[1]
            half = (n - 1) // 2
            pattern = torch.zeros(len(tokens), 1, n, n)
            for i in range(n):
                pattern[:, 0, i, i - half + 1 if i > half else 0] = 1
            return None, [pattern]

    previous, induction = head_scores(Fake())
    assert induction.item() == 1
    assert previous.item() < 0.1
    batch = repeated_batch(2, 5, 0)
    assert torch.equal(batch[:, 1:6], batch[:, 6:])

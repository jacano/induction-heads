"""What each head looks at, and what is left when you remove it.

    python heads.py results/two-layers.csv

Three questions, in order. Does the model use the earlier copy at all, or does
it expect a repeat no matter what? Which positions does each head attend to?
And what happens when one head, or one whole block, is turned off.
"""

import json
import sys

import torch
import torch.nn.functional as F

from train import Model

L = 24


def load(path):
    cfg = json.load(open(path.replace(".csv", ".json")))
    model = Model(cfg["vocab"], cfg["ctx"], cfg["width"], cfg["heads"], cfg["blocks"])
    model.load_state_dict(torch.load(path.replace(".csv", ".pt"), weights_only=True))
    model.eval()
    return model, cfg


def loss_of(model, a, b, length):
    seq = torch.cat([a, b], dim=1)
    x, y = seq[:, :-1], seq[:, 1:]
    with torch.no_grad():
        logits, _ = model(x)
    nll = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none"
    ).reshape(y.shape)
    acc = (logits[:, length:].argmax(-1) == y[:, length:]).float().mean().item()
    return nll[:, : length - 1].mean().item(), nll[:, length:].mean().item(), acc


model, cfg = load(sys.argv[1])
V = cfg["vocab"]
gen = torch.Generator().manual_seed(5)
a = torch.randint(0, V, (128, L), generator=gen)
b = torch.randint(0, V, (128, L), generator=gen)
gap = torch.randint(0, V, (128, 4), generator=gen)

first, second, acc = loss_of(model, a, a, L)
print(f"{cfg["blocks"]} blocks, {cfg['params']:,} weights")
print(f"  first copy {first:5.2f}   second copy {second:5.2f}   "
      f"right {acc:4.1%}")

print("\nwhat the model is shown      second copy   right")
for name, s, ac in [
    ("the same string twice", *loss_of(model, a, a, L)[1:]),
    ("a different string", *loss_of(model, a, b, L)[1:]),
    ("the same tokens, shuffled", *loss_of(model, a, a[:, torch.randperm(L, generator=torch.Generator().manual_seed(3))], L)[1:]),
    ("the same string, 4 in between", *loss_of(model, torch.cat([a, gap], 1), a, L + 4)[1:]),
]:
    print(f"  {name:<30}{s:>8.2f}{ac:>10.1%}")

# attention, from a query in the second copy
with torch.no_grad():
    _, atts = model(torch.cat([a, a], dim=1)[:, :-1], keep=True)
rows = torch.arange(L, 2 * L - 1)
print("\nshare of attention, queries in the second copy")
print(f"{'head':>6}{'prev':>8}{'earlier copy':>15}{'after it':>11}")
for li, att in enumerate(atts):
    for hi in range(att.shape[1]):
        w = att[:, hi]
        print(
            f"{f'L{li}H{hi}':>6}"
            f"{w[:, rows, rows - 1].mean():>8.3f}"
            f"{w[:, rows, rows - L].mean():>15.3f}"
            f"{w[:, rows, rows - L + 1].mean():>11.3f}"
        )

# ablation: the output of head h leaves its block through `d_head` rows
d_head = cfg["width"] // cfg["heads"]
print("\nturn it off")
print(f"{'':>6}{'second copy':>13}{'right':>8}")
for li in range(cfg["blocks"]):
    for hi in range(cfg["heads"]):
        w = model.blocks[li].out.weight.data.clone()
        model.blocks[li].out.weight.data[hi * d_head : (hi + 1) * d_head] = 0
        _, s, ac = loss_of(model, a, a, L)
        model.blocks[li].out.weight.data = w
        print(f"{f'  L{li}H{hi}':>6}{s:>13.2f}{ac:>8.1%}")
for li in range(cfg["blocks"]):
    w = model.blocks[li].out.weight.data.clone()
    model.blocks[li].out.weight.data.zero_()
    _, s, ac = loss_of(model, a, a, L)
    model.blocks[li].out.weight.data = w
    print(f"{f'  block {li}':>6}{s:>13.2f}{ac:>8.1%}")

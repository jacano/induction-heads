"""The head, one checkpoint at a time.

    python birth.py results/trace

Reads the checkpoints that `train.py --save-every 50` writes, measures, for
every head, the share of attention that a query in the second copy gives to the
token after the earlier copy of the same token, and draws two panels: the loss
of each copy above, the best head below.

The same batch is used for every checkpoint, so the two lines can be read
against each other.
"""

import glob
import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from train import Model

stem = sys.argv[1]
L = 24
xmax = float(sys.argv[2]) if len(sys.argv) > 2 else 0

cfg = json.load(open(stem + ".json"))
model = Model(cfg["vocab"], cfg["ctx"], cfg["width"], cfg["heads"], cfg["blocks"])
model.eval()

gen = torch.Generator().manual_seed(11)
a = torch.randint(0, cfg["vocab"], (64, L), generator=gen)
seq = torch.cat([a, a], dim=1)[:, :-1]
rows = torch.arange(L, 2 * L - 1)

files = sorted(
    glob.glob(stem + ".*.pt"),
    key=lambda f: int(re.search(r"\.(\d+)\.pt$", f).group(1)),
)
steps = [int(re.search(r"\.(\d+)\.pt$", f).group(1)) for f in files]

tokens = [0.0] * len(steps)
series = [[] for _ in range(cfg["blocks"] * cfg["heads"])]
for i, f in enumerate(files):
    model.load_state_dict(torch.load(f, weights_only=True))
    with torch.no_grad():
        _, atts = model(seq, keep=True)
    k = 0
    for att in atts:
        for hi in range(att.shape[1]):
            series[k].append(att[:, hi][:, rows, rows - L + 1].mean().item())
            k += 1

# the loss of each copy, from the CSV beside the checkpoints
import csv

losses = {int(r["step"]): r for r in csv.DictReader(open(stem + ".csv"))}
tok = [float(losses[s]["tokens"]) / 1e6 if s in losses else 0 for s in steps]
first = [float(losses[s]["first"]) if s in losses else float("nan") for s in steps]
second = [float(losses[s]["second"]) if s in losses else float("nan") for s in steps]

best = max(range(len(series)), key=lambda k: sum(series[k]))
names = [f"L{li}H{hi}" for li in range(cfg["blocks"]) for hi in range(cfg["heads"])]

fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)
for ax in (top, bottom):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.15, linewidth=0.6)
    ax.set_axisbelow(True)

top.plot(tok, first, color="#1a73e8", linewidth=1.6, label="first copy")
top.plot(tok, second, color="#e8710a", linewidth=1.6, label="second copy")
top.set_ylabel("loss (nats per token)", fontsize=9)
top.legend(frameon=False, fontsize=8)
top.set_title("the same run, read two ways", fontsize=10)

for k in range(len(series)):
    if k == best:
        continue
    bottom.plot(tok, series[k], color="#cccccc", linewidth=0.8)
bottom.plot(tok, [1 / (2 * L - 1)] * len(tok), color="#888", linestyle=":", linewidth=0.8)
bottom.plot(tok, series[best], color="#d93025", linewidth=2.0,
            label=f"{names[best]}: attention on the token after the earlier copy")
bottom.set_ylabel("share of attention", fontsize=9)
bottom.set_xlabel("tokens seen (millions)", fontsize=9)
bottom.set_ylim(0, 1)
if xmax:
    bottom.set_xlim(0, xmax)
bottom.legend(frameon=False, fontsize=8)

fig.tight_layout()
fig.savefig("results/birth.svg")
fig.savefig("results/birth.png", dpi=160)
print("wrote results/birth.svg")

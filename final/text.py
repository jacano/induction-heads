"""The same circuit, on real text.

    python text.py --corpus data/tinyshakespeare.txt --out results/text.csv

A character-level model reads Shakespeare. Every few steps it is shown a
passage it has never read, then the same passage again, and asked to predict
both. Nothing in the training data is a repeat, so any gain on the second
reading comes from the copy circuit and not from the corpus.
"""

import argparse
import csv
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from train import Model


def corpus(path, ctx):
    text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    cut = int(0.9 * len(ids))
    return ids[:cut], ids[cut:], len(chars)


p = argparse.ArgumentParser()
p.add_argument("--corpus", default="data/tinyshakespeare.txt")
p.add_argument("--layers", type=int, default=2)
p.add_argument("--heads", type=int, default=2)
p.add_argument("--width", type=int, default=64)
p.add_argument("--ctx", type=int, default=128)
p.add_argument("--span", type=int, default=48)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--steps", type=int, default=4000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--eval-every", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()

torch.manual_seed(a.seed)
random.seed(a.seed)
if a.threads:
    torch.set_num_threads(a.threads)

train_ids, test_ids, vocab = corpus(a.corpus, a.ctx)
model = Model(vocab, a.ctx, a.width, a.heads, a.layers)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
gen = torch.Generator().manual_seed(a.seed)

# passages the model never reads, each shown twice
ev = torch.Generator().manual_seed(4242)
starts = torch.randint(0, len(test_ids) - 2 * a.span - 1, (24,), generator=ev)
pairs = []
for s in starts:
    span = test_ids[s : s + a.span]
    seq = torch.cat([span, span])
    pairs.append((seq[:-1].unsqueeze(0), seq[1:].unsqueeze(0)))

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
f = open(a.out, "w", newline="")
w = csv.writer(f)
w.writerow(["step", "tokens", "loss", "first", "second", "score"])
json.dump(vars(a) | {"vocab": vocab, "params": model.weights()},
          open(os.path.splitext(a.out)[0] + ".json", "w"), indent=2)

print(f"{a.layers} layers, {model.weights():,} weights, {vocab} characters", flush=True)
tokens, start = 0, time.time()

for step in range(a.steps):
    lr = a.lr * min(1.0, (step + 1) / 200)
    lr *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps))
    for g in opt.param_groups:
        g["lr"] = lr

    ix = torch.randint(0, len(train_ids) - a.ctx - 1, (a.batch,), generator=gen)
    x = torch.stack([train_ids[i : i + a.ctx] for i in ix])
    y = torch.stack([train_ids[i + 1 : i + a.ctx + 1] for i in ix])
    tokens += x.numel()

    logits, _ = model(x)
    loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

    if step % a.eval_every == 0 or step == a.steps - 1:
        model.eval()
        with torch.no_grad():
            first = second = 0.0
            for px, py in pairs:
                lg, _ = model(px)
                nll = F.cross_entropy(
                    lg.reshape(-1, vocab), py.reshape(-1), reduction="none"
                ).reshape(py.shape)
                first += nll[:, : a.span - 1].mean().item()
                second += nll[:, a.span :].mean().item()
            first, second = first / len(pairs), second / len(pairs)
        model.train()
        w.writerow([step, tokens, loss.item(), first, second, second - first])
        f.flush()
        print(f"step {step:5d}  loss {loss.item():.3f}  first {first:.2f}  "
              f"second {second:.2f}  score {second - first:+.2f}", flush=True)

f.close()
torch.save(model.state_dict(), os.path.splitext(a.out)[0] + ".pt")
print(f"done in {time.time() - start:.0f}s", flush=True)

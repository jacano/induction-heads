"""Induction heads in the smallest transformer that shows them.

The model reads a random string and then the same string again. The first copy
cannot be guessed. The second can, but only by a circuit nobody asked for: find
the earlier copy of the current token, and copy the token that followed it.

One run writes one CSV row per checkpoint:

    step, tokens, loss, first, second, score, ctl

`score` is the loss on the second copy minus the loss on the first. `ctl` is
the same difference when the second half is a fresh string, not a copy: it must
stay at zero.

Usage:
    python train.py --layers 2 --out results/two-layers.csv
"""

import argparse
import csv
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- the model


class Block(nn.Module):
    """One attention step. No MLP: attention is the whole circuit."""

    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.width, self.heads, self.d_head = width, heads, width // heads
        self.ln = nn.LayerNorm(width, bias=False)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, keep=False):
        b, t, d = x.shape
        q, k, v = (
            z.transpose(1, 2)
            for z in self.qkv(self.ln(x)).view(b, t, 3, self.heads, self.d_head).unbind(2)
        )
        if keep:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
            mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
            att = scores.masked_fill(mask, float("-inf")).softmax(-1)
            mixed = att @ v
        else:
            att = None
            mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + self.out(mixed.transpose(1, 2).reshape(b, t, d)), att


class Model(nn.Module):
    def __init__(self, vocab, ctx, width=64, heads=2, blocks=2):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(ctx, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(blocks))
        self.ln = nn.LayerNorm(width, bias=False)
        self.head = nn.Linear(width, vocab, bias=False)
        # One table, read from both ends: the token that goes in and the score
        # that comes out.
        self.head.weight = self.tok.weight
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, keep=False):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        atts = []
        for block in self.blocks:
            x, att = block(x, keep)
            if keep:
                atts.append(att)
        return self.head(self.ln(x)), atts

    def weights(self):
        return sum(p.numel() for p in self.parameters())


# ------------------------------------------------------------------ the data


def sample(batch, lo, hi, vocab, device="cpu"):
    """`batch` strings, each a random string repeated twice.

    The length changes from batch to batch. A fixed length would let a head
    learn 'look this many places back', which is not induction: it would not
    survive a longer or a shorter repeat.
    """
    length = random.randint(lo, hi)
    half = torch.randint(0, vocab, (batch, length), device=device)
    seq = torch.cat([half, half], dim=1)
    return seq[:, :-1], seq[:, 1:]


def fixed(batches, batch, lo, hi, vocab, seed, repeat=True):
    """A set of batches drawn once, so every checkpoint sees the same thing."""
    gen = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    out = []
    for _ in range(batches):
        length = rng.randint(lo, hi)
        first = torch.randint(0, vocab, (batch, length), generator=gen)
        second = first if repeat else torch.randint(0, vocab, (batch, length), generator=gen)
        seq = torch.cat([first, second], dim=1)
        out.append((seq[:, :-1], seq[:, 1:]))
    return out


# --------------------------------------------------------------- the measure


def copies(model, x, y):
    """Loss on each copy. Position p answers the token at p + 1.

    The last position of the first copy answers the first token of the second
    copy, and that token has no earlier copy to look at, so both halves drop
    it.
    """
    logits, _ = model(x)
    nll = F.cross_entropy(
        logits.view(-1, logits.shape[-1]), y.reshape(-1), reduction="none"
    ).view(y.shape)
    half = (x.shape[1] + 1) // 2
    return nll.mean(), nll[:, : half - 1].mean(), nll[:, half:].mean()


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    total = first = second = 0.0
    for x, y in batches:
        a, b, c = copies(model, x, y)
        total, first, second = total + a.item(), first + b.item(), second + c.item()
    n = len(batches)
    model.train()
    return total / n, first / n, second / n


# ---------------------------------------------------------------- the running


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--vocab", type=int, default=96)
    p.add_argument("--ctx", type=int, default=64)
    p.add_argument("--l-min", type=int, default=8)
    p.add_argument("--l-max", type=int, default=32)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-batches", type=int, default=24)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)

    model = Model(args.vocab, args.ctx, args.width, args.heads, args.blocks)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    ev = fixed(args.eval_batches, args.batch, args.l_min, args.l_max,
               args.vocab, seed=1234)
    ctl = fixed(args.eval_batches, args.batch, args.l_min, args.l_max,
                args.vocab, seed=777, repeat=False)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    f = open(args.out, "w", newline="")
    w = csv.writer(f)
    w.writerow(["step", "tokens", "loss", "first", "second", "score", "ctl"])
    json.dump(vars(args) | {"params": model.weights()},
              open(os.path.splitext(args.out)[0] + ".json", "w"), indent=2)

    print(f"{args.blocks} blocks, {model.weights():,} weights", flush=True)
    tokens, start = 0, time.time()

    for step in range(args.steps):
        if step < args.warmup:
            lr = args.lr * (step + 1) / args.warmup
        else:
            t = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = sample(args.batch, args.l_min, args.l_max, args.vocab)
        tokens += x.numel()
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, args.vocab), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 500 == 0:
            print(f"step {step:5d}  {tokens/1e6:6.1f}M  loss {loss.item():.3f}",
                  flush=True)

        if args.save_every and step and step % args.save_every == 0:
            torch.save(model.state_dict(),
                       os.path.splitext(args.out)[0] + f".{step}.pt")

        if step % args.eval_every == 0 or step == args.steps - 1:
            _, first, second = evaluate(model, ev)
            _, cf, cs = evaluate(model, ctl)
            w.writerow([step, tokens, loss.item(), first, second, second - first, cs - cf])
            f.flush()
            print(f"      first {first:.2f}  second {second:.2f}  "
                  f"score {second - first:+.2f}", flush=True)

    f.close()
    torch.save(model.state_dict(), os.path.splitext(args.out)[0] + ".pt")
    print(f"done in {time.time() - start:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

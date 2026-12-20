"""Draw the figures from the CSVs that train.py writes.

    python plot.py jump results/one-layer.csv results/two-layers.csv --out results/jump.svg
    python plot.py seeds results/seed-*.csv --out results/arrival.svg

The number of blocks in each run is read from the JSON file that train.py
writes beside the CSV, so a run does not need a name that says how deep it is.
"""

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {1: "#9aa0a6", 2: "#e8710a", 3: "#1a73e8"}


def read(path):
    rows = list(csv.DictReader(open(path)))
    cfg = json.load(open(path.replace(".csv", ".json")))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}, cfg


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, labelsize=9)
    ax.grid(alpha=0.15, linewidth=0.6)
    ax.set_axisbelow(True)


def jump(args):
    runs = sorted(
        ((json.load(open(c.replace(".csv", ".json")))["blocks"], read(c)) for c in args.csv),
        key=lambda run: run[0],
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    style(ax)
    for layers, (d, cfg) in runs:
        ax.plot(
            [t / 1e6 for t in d["tokens"]],
            d["score"],
            color=COLORS.get(layers, "#000"),
            linewidth=1.9,
            label=f"{layers} block" + ("s" if layers > 1 else "")
            + f" ({cfg['params']:,} weights)",
        )
    ax.axhline(0, color="#444", linewidth=0.8)
    ax.set_xlabel("tokens seen (millions)", fontsize=9)
    ax.set_ylabel("induction score\n(loss on 2nd copy − loss on 1st)", fontsize=9)
    if args.xmax:
        ax.set_xlim(0, args.xmax)
    if args.title:
        ax.set_title(args.title, fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out)
    fig.savefig(args.out.replace(".svg", ".png"), dpi=160)
    print(f"wrote {args.out}")


def seeds(args):
    by = {}
    for c in args.csv:
        d, cfg = read(c)
        hit = next((t / 1e6 for t, s in zip(d["tokens"], d["score"]) if s < args.at), None)
        by.setdefault(cfg["blocks"], []).append(hit)

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    style(ax)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    last = max(x for v in by.values() for x in v if x) * 1.05
    for i, layers in enumerate(sorted(by)):
        got = [x for x in by[layers] if x]
        never = [x for x in by[layers] if not x]
        c = COLORS.get(layers, "#000")
        ax.scatter(got, [i] * len(got), s=70, color=c, edgecolor="white",
                   linewidth=1.2, zorder=3)
        if never:
            ax.scatter([last] * len(never), [i] * len(never), s=70, facecolor="white",
                       edgecolor=c, linewidth=1.6, zorder=3)
            ax.annotate("", xy=(last * 1.01, i), xytext=(last * 1.13, i),
                        arrowprops=dict(arrowstyle="->", color=c, linewidth=1.2))
    ax.set_yticks(range(len(by)))
    ax.set_yticklabels([f"{n} block" + ("s" if n > 1 else "") for n in sorted(by)])
    ax.set_ylim(-0.6, len(by) - 0.4)
    ax.set_xlim(0, last * 1.16)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"tokens seen when the score first passes {args.at} (millions)",
                  fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out)
    fig.savefig(args.out.replace(".svg", ".png"), dpi=160)
    print(f"wrote {args.out}")


p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="what", required=True)
j = sub.add_parser("jump")
j.add_argument("--out", default="results/jump.svg")
j.add_argument("--title", default="")
j.add_argument("--xmax", type=float, default=0)
j.add_argument("csv", nargs="+")
s = sub.add_parser("seeds")
s.add_argument("--out", default="results/arrival.svg")
s.add_argument("--at", type=float, default=-3.0)
s.add_argument("csv", nargs="+")
a = p.parse_args()
jump(a) if a.what == "jump" else seeds(a)

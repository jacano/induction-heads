# Induction heads, from nothing

A small network reads a random string, and then the same string again. Inside
it there are 43,200 weights, and training only changes those.

At first the second reading costs as much as the first: 4.6 nats, the price of
a guess among 96 tokens. The string is random, so there is nothing to know.

Then, inside a quarter of a million tokens, the second reading becomes almost
free: 0.05 nats, and the right token 99% of the time. The first reading stays
at 4.7 for the whole run.

That jump is the birth of an **induction head**: the circuit that finds the
earlier copy of the token it is reading, and copies what came after it. It is
the smallest machine behind in-context learning, the thing that lets a
_transformer_ learn from its own input.

| Property | Value |
| --- | ---: |
| runtime | Python 3.13 + PyTorch 2.16, CPU |
| the data | random strings from 96 tokens, built on the fly |
| the model | **two attention blocks, 2 heads, 64 numbers: 43,200 weights** |
| a full run | **about 4 minutes on a laptop CPU** |
| result | **0.05 nats on the second copy, from 4.6; 99% of the tokens right** |

This is the companion code for the second article in a pair. The first,
[Grokking: the jump from memory to
rule](https://jacano.github.io/blog/grokking-from-memory-to-rule/), is a jump
in *generalisation*. This one is a jump in *what the network can do at all*.

## The task

One example is a string of tokens, then the same string again:

```
7 42 3 91 15 68 ... | 7 42 3 91 15 68 ...
```

The network reads it left to right and, at each position, gives a score to each
of the 96 tokens. The loss is the price of the right token.

The length changes from batch to batch, between 8 and 32 tokens. This matters.
A fixed length would let a head learn "look this many places back", which is
not induction: it would not survive a longer or a shorter repeat. With the
length changing, the only way to find the answer is to read the tokens.

## The measure

At each position `p` the network answers the token at `p + 1`. For a string of
length `2L`, the first copy is positions `0 .. L-1` and the second copy is
`L .. 2L-1`.

- **first copy**: the mean loss at positions `0 .. L-2`, which answer the rest of
  the first copy.
- **second copy**: the mean loss at positions `L .. 2L-2`, which answer the rest
  of the second copy.

The position that answers the first token of the second copy belongs to
neither: there is no earlier copy of that token, so charging the network for it
would punish a guess it cannot make.

**Induction score** is the loss on the second copy minus the loss on the first.
At the start it is zero, because one random token is as good as another. It goes
negative only when the network has found the repeat.

## The model

Each token becomes a vector of 64 numbers. A table with one row per token does
that, and a second table says where in the string the token sits.

One block is attention and nothing else. There is no MLP:

```python
def forward(self, x, keep=False):
    h = self.ln(x)
    q, k, v = split_heads(self.qkv(h))       # 3 × 2 heads × 32 numbers
    out = scaled_dot_product_attention(q, k, v, is_causal=True)
    return x + self.out(out), att            # add the result back
```

Two of these blocks run in order. The final normalisation is followed by one
last layer that turns the vector into 96 scores. Its weights are the same table
as the input embedding, read from the other side.

| blocks | weights |
| ---: | ---: |
| 1 | 26,752 |
| **2** | **43,200** |
| 3 | 59,648 |

AdamW with a learning rate of 1e-3, a warmup of 200 steps and a slow cosine
down. Each step reads 128 strings of a random length. There is no data file and
no dropout.

## The jump

![Induction score against tokens seen, for one, two and three blocks](/results/jump.svg)

The horizontal line is zero: as good as guessing. One block falls away from it
and stops near −1.8. Two blocks slide from 0 to −1 for two million tokens, and
then fall to −3.5 in a quarter of a million: the second copy goes from 3.9 nats
to 1.2 between 2.2 and 2.5 million tokens. The third block arrives at the same
place and buys nothing.

| blocks | first copy | second copy | right |
| ---: | ---: | ---: | ---: |
| 1 | 4.80 | 3.50 | 12.8% |
| **2** | 4.73 | **0.05** | **99.0%** |
| 3 | 4.62 | 0.05 | 99.5% |

## The circuit

Each head is asked one question: from a position in the second copy, how much
of its attention goes to the token after the earlier copy of the same token?
That position holds the answer.

| block | head | previous token | after the earlier copy |
| ---: | ---: | ---: | ---: |
| 0 | 0 | **0.260** | 0.002 |
| 0 | 1 | **0.284** | 0.000 |
| 1 | 0 | 0.001 | **0.401** |
| 1 | 1 | 0.000 | **0.886** |

Two heads carry the search and two carry the copy, and they sit in different
blocks:

1. **Block 0 sends the previous token forward.** Its heads move the token at
   `p - 1` into position `p`. That is all they do, and on its own it is worth
   nothing here: a bigram cannot predict a random string.
2. **Block 1 reads it.** A head looks for the position whose *previous token* is
   the token it is reading now. That position is `p - L + 1`, and the token
   sitting there is the answer.

That is why two blocks are needed and one is not. The second block reads
something the first block wrote, and with a single block there is nowhere to
write it.

One example, from the end of the run above:

```
L = 24. query position 34: token 10, next token 75
the earlier copy of token 10 sits at 10, and the token after it is 75

L1H1: pos 11(tok 75) 0.93   pos 1(tok 56) 0.02   pos 34(tok 10) 0.02
prediction: 75 (score 9.7)
```

The head puts 93% of its attention on the one position that holds the answer.

## Removing it

A head that looks right is not the same as a head that does the work. The test
is to turn it off and see what is left. The output of a head leaves its block
through 32 of the 64 rows of the projection, so writing zeros there removes
that head and nothing else.

| what is removed | second copy | right |
| --- | ---: | ---: |
| nothing | 0.05 | 99.0% |
| the first search head | 1.67 | 65.7% |
| the second search head | 1.31 | 73.0% |
| the first copy head | 0.40 | 98.0% |
| the second copy head | 0.41 | 97.7% |
| **all of block 0** | 5.15 | **7.5%** |
| **all of block 1** | 6.22 | **1.1%** |

The capability lives in the blocks, not in one head. The two heads of block 0
are the search, and each is needed. The two heads of block 1 are the copy, and
either one is enough: remove one and the network still gets 98% right. Remove
a block and it is back to guessing.

## One block is not enough

The induction score is not proof on its own. A one-block network reaches −1.8,
which looks like a good part of the way. It is not.

| | one block | two blocks |
| --- | ---: | ---: |
| loss on the second copy | 3.50 | 0.05 |
| **says the right token** | **12.8%** | **99.0%** |
| chance | 1.0% | 1.0% |

One block is right one time in eight. Two blocks are right almost always. The
one-block network has found a cheap habit, not the algorithm: its head looks at
a band of positions near the earlier copy and sometimes lands close enough.

The lesson is the one from the first article, in another place: **the aggregate
metric flatters a network that has not understood the task.** Only the share of
right answers separates a habit from a circuit.

## The controls

An untrained network scores zero on everything. A trained network must not
score below zero on anything that is not a repeat.

| what the network is shown | second copy | right |
| --- | ---: | ---: |
| the same string twice | 0.05 | 99.0% |
| a different string | 6.72 | 1.0% |
| the same tokens, shuffled | 7.89 | 5.8% |
| the same string, four tokens in between | 0.05 | 99.1% |

The last two say what the network learned. Shuffle the second copy and the
answer is gone, so the network is not counting tokens. Put four random tokens
between the two copies and the answer is still there, at exactly the same cost,
so the network is not counting positions either. It finds the earlier copy by
what the tokens are.

## Three seeds

One run proves nothing, so the same configuration with three seeds, and one
question: does the score pass −3, and when?

![When each seed arrives](/results/arrival.svg)

| blocks | seeds that arrive | tokens at arrival (millions) |
| ---: | ---: | --- |
| 1 | 0 of 3 | never |
| 2 | 3 of 3 | 2.5, 3.9, 5.6 |
| 3 | 3 of 3 | 2.2, 2.3, 2.5 |

Every two-block run arrives. No one-block run does. The moment is not on a
schedule: the same configuration, with a different seed, arrives at 2.5 or at
5.6 million tokens.

## Reproduce it

```
pip install -r requirements.txt
python train.py --blocks 2 --out results/two-blocks.csv
python train.py --blocks 1 --out results/one-block.csv
python plot.py jump results/one-block.csv results/two-blocks.csv --out results/jump.svg
python heads.py results/two-blocks.csv
```

The runs of this article are in `results/`, one CSV per seed, with the model
saved beside it.

| file | what it does |
| --- | --- |
| `train.py` | the task, the model, the loop, the measure |
| `plot.py` | `jump` draws the score, `seeds` draws when each run arrives |
| `heads.py` | the head table, the controls and the ablations |
| `birth.py` | attention on the answer position, one checkpoint at a time |

A run takes about 4 minutes on one laptop CPU (i7-13700K, 7 threads), 6,000
steps and 128 strings per step.

## What is left

- **the arrangement varies.** In this run the search sits in block 0 and the
  copy in block 1. Other seeds reach the same accuracy with the work spread
  differently. The function is stable; the address is not.
- **the early slide is not the phenomenon.** All three networks learn something
  cheap before the jump, down to −1. It is real, and it is in the figure on
  purpose.
- **real text needs a wider network.** The same task on Shakespeare agrees with
  the shape, but at 64 numbers the model does not get there inside this budget.

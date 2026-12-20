# Induction heads, from nothing

A small network reads a random string, and then the same string again. Inside
it there are 59,648 weights, and training only changes those.

At first the second reading costs as much as the first: 4.6, the price of a
guess among 96 _tokens_. The string is random, so there is nothing to know.

Then, inside a few hundred thousand tokens, the second reading becomes almost
free: 0.01, and every token is right. The first reading stays at 4.6 for the
whole run.

That jump is the birth of an **induction head**: the circuit that finds the
earlier copy of the token it is reading, and copies what came after it. It is
the smallest machine behind in-context learning, the thing that lets a
_transformer_ learn from its own input.

| Property | Value |
| --- | ---: |
| runtime | .NET 11 + TorchSharp, CPU |
| the data | random strings from 96 tokens, built on the fly |
| the model | **three attention blocks, 2 heads, 64 numbers: 59,648 weights** |
| a full run | **about 3 minutes on a laptop CPU** |
| result | **0.01 on the second copy, from 4.6; every token right** |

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

The loss is a price, and the price of an answer is set by the chance the network
gives it. A chance of 90% costs 0.1, one in a thousand costs 7. Each time the
chance falls by a factor of ten, the price rises by about 2.3. A guess among 96
tokens costs 4.56, and that is where every run starts.

## The model

Each token becomes a vector of 64 numbers. A table with one row per token does
that, and a second table says where in the string the token sits.

One block is attention and nothing else. There is no MLP:

```csharp
public override Tensor forward(Tensor x)
{
    Tensor h = _norm.forward(x);
    Tensor qkv = _qkv.forward(h).reshape(batch, length, 3, _heads, _dHead);
    Tensor q = qkv.select(2, 0).transpose(1, 2);      // 2 heads of 32 numbers
    Tensor k = qkv.select(2, 1).transpose(1, 2);
    Tensor v = qkv.select(2, 2).transpose(1, 2);
    Tensor shares = (q.matmul(k.transpose(-2, -1)) / Math.Sqrt(_dHead))
        .masked_fill(ahead, double.NegativeInfinity).softmax(-1);
    return x + _project.forward(shares.matmul(v).transpose(1, 2).reshape(batch, length, width));
}
```

Three of these blocks run in order. A last normalisation is followed by one
readout, and the readout weights are the same table as the input embedding,
read from the other side.

| blocks | weights |
| ---: | ---: |
| 1 | 26,752 |
| 2 | 43,200 |
| **3** | **59,648** |

AdamW with a learning rate of 3e-3, a warmup of 200 steps and a slow cosine
down. Each step reads 128 strings of a random length. There is no data file and
no dropout.

## The jump

![Induction score against tokens seen, for one, two and three blocks](figures/jump.svg)

The horizontal line is zero: as good as guessing. One block falls away from it
and stops near −1.1. Two blocks fall to −4.5 and get nine tokens in ten right.
Three blocks fall at about three million tokens, and every token is right.

| blocks | first copy | second copy | right |
| ---: | ---: | ---: | ---: |
| 1 | 4.74 | 3.76 | 14.0% |
| 2 | 4.80 | 0.29 | 92.7% |
| **3** | 4.62 | **0.01** | **100.0%** |

## The circuit

Each head is asked one question: from a position in the second copy, how much
of its attention goes to the token after the earlier copy of the same token?
That position holds the answer.

| block | head | previous token | after the earlier copy |
| ---: | ---: | ---: | ---: |
| 0 | 0 | **0.812** | 0.000 |
| 1 | 1 | 0.368 | 0.013 |
| 2 | 0 | 0.028 | 0.507 |
| 2 | 1 | 0.000 | **0.955** |

The first block sends the previous token forward: head 0 moves the token at
`p - 1` into position `p`, and its attention is almost all there. The second
block carries it along. The third block reads it: a head looks for the position
whose *previous token* is the token it is reading now, that position is
`p - L + 1`, and the token sitting there is the answer.

That is why one block is not enough. The block that finds the previous token
has nowhere to put it if it is also the block that must read it. **A circuit is
a path between blocks.**

## Removing a head

A head that looks right is not the same as a head that does the work. The test
is to turn it off and see what is left. The output of a head leaves its block
through 32 of the 64 rows of the projection, so writing zeros there removes
that head and nothing else.

| what is removed | second copy | right |
| --- | ---: | ---: |
| nothing | 0.01 | 100.0% |
| the search head | 1.73 | 70.0% |
| the second head of block 0 | 3.05 | 47.1% |
| head 0 of block 1 | 0.76 | 90.3% |
| head 1 of block 1 | 0.69 | 92.0% |
| the first copy head | 0.77 | 80.8% |
| the second copy head | 0.17 | 99.2% |
| **all of block 0** | 7.81 | **3.8%** |
| all of block 1 | 1.57 | 70.6% |
| **all of block 2** | 5.91 | **1.1%** |

The two ends are the circuit: remove block 0 or block 2, and the network is
back to guessing. The middle block is a relay, and the network survives it at
70%.

## What depth buys

The score is not proof on its own. A one-block network reaches −1.1, which
looks like a good part of the way, and it is not.

| blocks | right, three seeds | second copy |
| ---: | --- | ---: |
| 1 | 14.0%, 12.6%, 9.9% | 3.76, 3.72, 3.87 |
| 2 | 92.7%, 92.8%, 92.1% | 0.29, 0.27, 0.30 |
| 3 | 100.0%, 99.6%, 99.9% | 0.01, 0.04, 0.01 |

One block is right one time in eight. Two blocks are right nine times in ten.
Three blocks are always right. The one-block network has a cheap habit, not the
algorithm: its head looks at a band of positions near the earlier copy, and
sometimes it lands close enough.

**The aggregate metric flatters a network that has not understood the task.**
Only the share of right answers separates a habit from a circuit.

## The controls

A network that has learned the repeat must not score below zero on anything
else.

| what the network is shown | second copy | right |
| --- | ---: | ---: |
| the same string twice | 0.01 | 100.0% |
| a different string | 9.92 | 1.0% |
| the same tokens, shuffled | 10.19 | 2.9% |
| the same string, four tokens in between | 0.01 | 100.0% |

Shuffle the second copy and the answer is gone, so the network is not counting
tokens. Put four random tokens between the two copies and the answer is still
there, at exactly the same cost, so it is not counting positions either. It
finds the earlier copy by what the tokens are.

## Three seeds

![When each seed arrives](figures/arrival.svg)

| blocks | seeds that arrive | tokens at arrival (millions) |
| ---: | ---: | --- |
| 1 | 0 of 3 | never |
| 2 | 3 of 3 | 3.8, 4.1, 5.1 |
| 3 | 3 of 3 | 3.2, 3.4, 7.9 |

Every deeper run arrives, and no one-block run does. The moment is not on a
schedule: the same configuration, with a different seed, arrives at 3.2 or at
7.9 million tokens.

## Reproduce it

```
git clone https://github.com/jacano/induction-heads
cd induction-heads
make run
```

You need the .NET SDK 11 or newer. The first build downloads libtorch, a few
hundred megabytes.

| file | what it does |
| --- | --- |
| `src/Program.cs` | the task, the training loop, the CSV |
| `src/Model.cs` | three blocks of attention and nothing else |
| `src/Measure.cs` | the head table, the controls and the ablations |
| `src/Plot.cs` | the three figures, from the CSVs |

`make seeds` runs the nine runs of the article, about 35 minutes.
`make trace` runs the three-block network again and records, at every
checkpoint, the share of attention that the best head gives to the answer. That
is the second panel of the birth figure.
`make figures` redraws the three figures from the CSVs already in `runs/`.

## What is left

- **the arrangement moves.** The three-block run puts the search in block 0 and
  the copy in block 2. Two blocks reach 93% with the work spread differently.
  The function is stable; the address is not.
- **the early slide is not the phenomenon.** All three depths learn something
  cheap before the jump, down to −1. It is real, and it is in the figure on
  purpose.
- **the moment is not reproducible.** Two runs of the same seed do not arrive at
  the same token count, because the arithmetic on many threads is not exact.
  The shape is stable; the date is not.


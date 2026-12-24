# Induction heads, from nothing

[![Validate](https://github.com/jacano/induction-heads/actions/workflows/ci.yml/badge.svg)](https://github.com/jacano/induction-heads/actions/workflows/ci.yml)

A small network reads a random string, and then the same string again. It has
59,648 weights.

The first reading costs 4.6, the price of a guess among 96 _tokens_. The second
starts there and ends at 0.01, with 99.9% of the tokens right. That fall is an
**induction head**: a circuit that finds the earlier copy of the token it is
reading, and copies what came after it. It is the smallest machine behind
in-context learning.

| Property | Value |
| --- | ---: |
| runtime | .NET 11 + TorchSharp, CPU |
| the data | random strings from 96 tokens, built on the fly |
| the model | **three attention blocks, 2 heads, 64 numbers: 59,648 weights** |
| a run | **about 4 minutes on a laptop CPU** |
| result | **0.01 on the second copy, from 4.6; 99.9% of the tokens right** |

Companion code for
[the article](https://jacano.github.io/blog/induction-heads-the-jump-from-nothing-to-a-circuit/).
The other half of the pair is
[grokking](https://jacano.github.io/blog/grokking-from-memory-to-rule/).

## The task

One example is a string of tokens, then the same string again:

```
7 42 3 91 15 68 ... | 7 42 3 91 15 68 ...
```

The network reads it left to right and gives a score to each of the 96 tokens
at each position. The length moves between 8 and 32 tokens from batch to batch,
so no head can learn to look a fixed distance back. The only way to the answer
is to read the tokens.

The loss is a price: a chance of 90% costs 0.1, one in a thousand costs 7. Each
time the chance falls by a factor of ten, the price rises by about 2.3.

## The model

Each token becomes a vector of 64 numbers, and a second table adds where in the
string it sits. Then three blocks of attention, and nothing else. There is no
MLP.

```csharp
public override Tensor forward(Tensor x, bool keep)
{
    Tensor h = _norm.forward(x);
    Tensor qkv = _qkv.forward(h).reshape(batch, length, 3, _heads, _dHead);
    Tensor q = qkv.select(2, 0).transpose(1, 2);     // 2 heads of 32 numbers
    Tensor k = qkv.select(2, 1).transpose(1, 2);
    Tensor v = qkv.select(2, 2).transpose(1, 2);
    Tensor attentionWeights = (q.matmul(k.transpose(-2, -1)) / Math.Sqrt(_dHead))
        .masked_fill(ahead, double.NegativeInfinity).softmax(-1);
    return x + _project.forward(attentionWeights.matmul(v).transpose(1, 2).reshape(batch, length, width));
}
```

A last rescale is followed by one readout, and the readout weights are the same
table as the input, read from the other side.

| blocks | weights |
| ---: | ---: |
| 1 | 26,752 |
| 2 | 43,200 |
| **3** | **59,648** |

## The jump

![Induction score against tokens seen, for one, two and three blocks](figures/jump.svg)

| blocks | second copy | right |
| ---: | ---: | ---: |
| 1 | 3.76 | 14.0% |
| 2 | 0.29 | 92.7% |
| **3** | **0.01** | **100.0%** |

This table uses one fresh batch of 24-token strings. On the 24 evaluation batches, with
lengths from 8 to 32, the 3-block run gets 99.9% right.

The score is a difference of two prices, and each 2.3 is a factor of ten in the
chance: −4.6 means the network is about a hundred times more likely to be right
on the second reading than on the first.

## The circuit

![The loss and the head, against tokens seen](figures/birth.svg)

Each head is asked one question: from a position in the second copy, how much
of its attention goes to the token after the earlier copy of the same token?

| block | head | previous token | after the earlier copy |
| ---: | ---: | ---: | ---: |
| 0 | 0 | **0.812** | 0.000 |
| 1 | 1 | 0.368 | 0.013 |
| 2 | 0 | 0.028 | 0.507 |
| 2 | 1 | 0.000 | **0.955** |

Block 0 sends the previous token forward. Block 2 reads it: a head looks for
the position whose previous token is the token it is reading now, which is
`p - L + 1`, and copies what sits there.

The two ends are the circuit. Remove block 0 or block 2 and the network is back
to guessing; one block cannot hold both ends. The ablation also shows that the
circuit is redundant: with only the 0.955 head off, the network still answers
99.2% of the second copy. Head L2H0, at 0.507 on the answer position, carries
part of the same work.

## What it takes

| blocks | right, three seeds | second copy |
| ---: | --- | ---: |
| 1 | 14.0%, 12.6%, 9.9% | 3.76, 3.72, 3.87 |
| 2 | 92.7%, 92.8%, 92.1% | 0.29, 0.27, 0.30 |
| 3 | 100.0%, 99.6%, 99.9% | 0.01, 0.04, 0.01 |

Shuffle the second copy and the answer is gone. Put four random tokens between
the two copies and it stays, at the same cost. The network finds the earlier
copy by what the tokens are, not by where they sit.

## Reproduce it

```
git clone https://github.com/jacano/induction-heads
cd induction-heads
make run
```

`make run` trains the 3-block model of the article. `make control` runs the
one-block control. A run uses AdamW with a peak learning rate of 0.003 and
weight decay 0.01, 200 warm-up steps, a cosine schedule and 6,000 steps of 128
strings. It logs one row every 25 steps; the last column is the accuracy on the
second copy, over the fixed evaluation batches.

You need the .NET SDK 11 or newer. The first build downloads libtorch, a few
hundred megabytes.

| file | what it does |
| --- | --- |
| `src/Program.cs` | the task, the training loop, the CSV |
| `src/Network.cs` | three blocks of attention and nothing else |
| `src/Measure.cs` | the head table, the controls and the ablations |
| `src/Plot.cs` | the two figures, from the CSVs |

`make seeds` runs the nine runs of the article, about 35 minutes.
`make trace` records the best head at every checkpoint, which is the second
panel of the birth figure. `make figures` redraws from the CSVs in `runs/`.
`dotnet run -c Release -- --help` lists every flag.

## License

MIT. See [LICENSE](LICENSE).

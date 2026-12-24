# Induction heads, from nothing

[![Validate](https://github.com/jacano/induction-heads/actions/workflows/ci.yml/badge.svg)](https://github.com/jacano/induction-heads/actions/workflows/ci.yml)

You take a walk in a town you do not know, and the next day you take it again.
On day 1 you cannot know what comes next. On day 2 you can. Here a small network
of 59,648 weights reads the 2 days and learns to do the same.

Day 1 costs 4.6, the price of a guess among 96 _tokens_. Day 2 starts there and
ends at 0.01, with 99.9% of the tokens right. That fall is an **induction head**:
a circuit that finds the last time it passed the thing it is reading, and copies
what came after it. It is a small example of in-context learning.

| Property | Value |
| --- | ---: |
| runtime | .NET 11 + TorchSharp, CPU |
| the data | random walks past 96 things, built on the fly |
| the model | **three attention blocks, 2 heads, 64 numbers: 59,648 weights** |
| a run | **about 4 minutes on a laptop CPU** |
| result | **0.01 on day 2, from 4.6; 99.9% of the tokens right** |

Companion code for
[the article](https://jacano.github.io/blog/induction-heads-the-jump-from-nothing-to-a-circuit/).
The other half of the pair is
[grokking](https://jacano.github.io/blog/grokking-from-memory-to-rule/).

## The task

One example is a walk, then the same walk again:

```
day 1:  tree bench bakery fountain church statue bridge school
day 2:  tree bench bakery fountain church statue bridge school
```

The network reads the 2 days as one list, left to right, and gives a score to
each of the 96 things at each position. Inside, each thing is a number from 0 to
95, a token; `src/Walk.cs` holds the words. Each walk is drawn at random, and the
same thing can appear twice in it. The length moves between 8 and 32 things from
batch to batch, so no head can learn to look a fixed distance back. The only way
to the answer is to read.

The loss is a price: a chance of 90% costs 0.1, one in a thousand costs 7. Each
time the chance falls by a factor of ten, the price rises by about 2.3.

## The model

Each token becomes a vector of 64 numbers, and a second table adds where in the
input it sits. Then three blocks of attention, and nothing else. There is no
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

| blocks | day 2 | right |
| ---: | ---: | ---: |
| 1 | 3.76 | 14.0% |
| 2 | 0.29 | 92.7% |
| **3** | **0.01** | **100.0%** |

This table uses one fresh batch of 24-token walks. On the 24 evaluation batches, with
lengths from 8 to 32, the 3-block run gets 99.9% right.

The score is a difference of two prices, and each 2.3 is a factor of ten in the
chance: −4.6 means the network is about a hundred times more likely to be right
on day 2 than on day 1.

## The same walk, at 3 moments

![What the network says on day 2 at 3 checkpoints](figures/answers.svg)

This is the walk of the example above. The checkpoints are step 400, step 575,
which is the closest to half of the evaluation tokens right, and the last one.
`runs/answers.csv` has the answers at every checkpoint. It comes from a repeat of
the published run; the two differ a little in the decimals.

## The circuit

![The loss and the head, against tokens seen](figures/birth.svg)

Each head is asked one question: from a position on day 2, how much
of its attention goes to what came after the same thing on day 1?

| block | head | previous token | what came next on day 1 |
| ---: | ---: | ---: | ---: |
| 0 | 0 | **0.812** | 0.000 |
| 1 | 1 | 0.368 | 0.013 |
| 2 | 0 | 0.028 | 0.507 |
| 2 | 1 | 0.000 | **0.955** |

Block 0 sends the previous token forward. Block 2 reads it: a head looks for
the position whose previous token is the token it is reading now, which is
`p - L + 1`, and copies what sits there.

The two ends are the circuit. Turn one part off and measure day 2 again:

| turned off | right | loss |
| --- | ---: | ---: |
| nothing | 99.9% | 0.01 |
| L0H0, which sends the previous token | 9.0% | 8.17 |
| L0H1 | 95.5% | 0.27 |
| L1H0 | 99.9% | 0.06 |
| L1H1 | 82.4% | 1.17 |
| L2H0 | 99.9% | 0.01 |
| L2H1, the induction head | 0.0% | 6.48 |
| block 0 | 4.5% | 7.82 |
| block 1 | 71.6% | 1.55 |
| block 2 | 1.1% | 5.87 |

L0H0 and L2H1 carry the task, and one block cannot hold both. L1H1 helps, and the
other three heads hardly matter. Earlier versions of this table were wrong: the program
cleared the output side of the projection, which damages both heads of a block, instead
of the input side, which holds one head.

`dotnet run -c Release -- --measure runs/three-blocks-s0.dat` measures a trained
network again without training it.

## What it takes

| blocks | right, three seeds | day 2 |
| ---: | --- | ---: |
| 1 | 14.0%, 12.6%, 9.9% | 3.76, 3.72, 3.87 |
| 2 | 92.7%, 92.8%, 92.1% | 0.29, 0.27, 0.30 |
| 3 | 100.0%, 99.6%, 99.9% | 0.01, 0.04, 0.01 |

Shuffle day 2 and the answer is gone. Put four random things between the 2 days
and it stays, at the same cost. The network finds its place by what the tokens
are, not by where they sit.

## Reproduce it

```
git clone https://github.com/jacano/induction-heads
cd induction-heads
make run
```

`make run` trains the 3-block model of the article. `make control` runs the
one-block control. A run uses AdamW with a peak learning rate of 0.003 and
weight decay 0.01, 200 warm-up steps, a cosine schedule and 6,000 steps of 128
walks. It logs one row every 25 steps; the last column is the accuracy on the
day 2, over the fixed evaluation batches. At the end it prints a new walk and
the answers of the network.

You need the .NET SDK 11 or newer. The first build downloads libtorch, a few
hundred megabytes.

| file | what it does |
| --- | --- |
| `src/Walk.cs` | the words of the 96 things, and one walk to look at |
| `src/Program.cs` | the task, the training loop, the CSV |
| `src/Network.cs` | three blocks of attention and nothing else |
| `src/Measure.cs` | the head table, the controls and the ablations |
| `src/Plot.cs` | the three figures, from the CSVs |

`make seeds` runs the nine runs of the article, about 35 minutes.
`make trace` records, at every checkpoint, the best head and the answers on the
example walk: the second panel of the birth figure, and the answers figure. `make figures` redraws from the CSVs in `runs/`.
`dotnet run -c Release -- --help` lists every flag.

## License

MIT. See [LICENSE](LICENSE).

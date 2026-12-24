# Induction heads, from nothing

[![Validate](https://github.com/jacano/induction-heads/actions/workflows/ci.yml/badge.svg)](https://github.com/jacano/induction-heads/actions/workflows/ci.yml)

You take a walk in a town you do not know, and the next day you take it again.
On day 1 you cannot know what comes next. On day 2 you can. Here a small network
of 59,648 weights reads the 2 days and learns to do the same.

The loss on day 1 stays at 4.6, a blind guess among 96 words. The loss on day 2
starts there and ends at 0.01, with 99.9% of the words right. The network does it
with an **induction head**: it looks for the last time the current word appeared,
and answers with the word that came next. It is a small example of in-context
learning.

| Property | Value |
| --- | ---: |
| runtime | .NET 11 + TorchSharp, CPU |
| the data | random walks of 96 different words, built during the training |
| the network | **three attention blocks, 2 heads, 64 numbers: 59,648 weights** |
| the training | **about 4 minutes on a laptop CPU** |
| result | **loss on day 2 from 4.6 to 0.01; 99.9% of the words right** |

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

The network reads the 2 days as one list, left to right, and after each word it
gives a probability to each of the 96 words. In the code, each word is a number
from 0 to 95, a _token_; `src/Walk.cs` has the table. Each walk is random, and the
same word can appear twice in it. The length is between 8 and 32 words and changes
from batch to batch, so no head can learn to look a fixed distance back.

The loss measures how wrong the answers are. If the right word gets a probability
of 90%, the loss is 0.1; if it gets one in a thousand, the loss is 7. Each time the
probability falls by a factor of ten, the loss rises by about 2.3.

## The network

Each word becomes a vector of 64 numbers, and a second table adds its position in
the list. Then there are three blocks of attention, with 2 heads each. There is no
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

After a last normalization, the output uses the same table as the input.

| blocks | weights |
| ---: | ---: |
| 1 | 26,752 |
| 2 | 43,200 |
| **3** | **59,648** |

## The jump

![Induction score against words read, for one, two and three blocks](figures/jump.svg)

| blocks | loss on day 2 | day 2 right |
| ---: | ---: | ---: |
| 1 | 3.76 | 14.0% |
| 2 | 0.29 | 92.7% |
| **3** | **0.01** | **100.0%** |

This table uses one new batch of walks of 24 words. On the 24 batches of test walks,
with lengths from 8 to 32, the 3-block network gets 99.9% right.

The induction score is the loss on day 2 minus the loss on day 1. A score of −4.6
means that the network gives the right word about a hundred times more probability
on day 2 than on day 1.

## The answers on one walk

![The answers of the network on day 2 at 3 checkpoints](figures/answers.svg)

This is the walk of the example above. The checkpoints are step 400, step 575,
which is the closest to half of day 2 right in the test walks, and the last one.
`runs/answers.csv` has the answers at every checkpoint. It comes from a repeat of
the published training; the two differ a little in the decimals.

## The 2 heads

![Loss and attention, against words read](figures/birth.svg)

For each head, I measured where its attention goes on day 2: how much to the
previous word, and how much to the word that came next on day 1.

| block | head | previous word | what came next on day 1 |
| ---: | ---: | ---: | ---: |
| 0 | 0 | **0.812** | 0.000 |
| 1 | 1 | 0.368 | 0.013 |
| 2 | 0 | 0.028 | 0.507 |
| 2 | 1 | 0.000 | **0.955** |

The **previous-word head** is L0H0 (block 0, head 0). After it, each word also keeps
its previous word. The **induction head** is L2H1: it looks for the word that keeps
the current one, which is at position `p - L + 1`, and that word is the answer.

This is day 2 again, with one head or one block turned off:

| turned off | day 2 right | loss on day 2 |
| --- | ---: | ---: |
| nothing | 99.9% | 0.01 |
| L0H0, the previous-word head | 9.0% | 8.17 |
| L0H1 | 95.5% | 0.27 |
| L1H0 | 99.9% | 0.06 |
| L1H1 | 82.4% | 1.17 |
| L2H0 | 99.9% | 0.01 |
| L2H1, the induction head | 0.0% | 6.48 |
| block 0 | 4.5% | 7.82 |
| block 1 | 71.6% | 1.55 |
| block 2 | 1.1% | 5.87 |

The task needs L0H0 and L2H1. L2H1 uses the result of L0H0, so they cannot be in
the same block. L1H1 helps, and the other three heads hardly matter. Earlier versions of this table were wrong: the program
cleared the output side of the projection, which damages both heads of a block, instead
of the input side, which holds one head.

### Exchange what 2 words keep

This is a more direct check. It takes 2 words of day 1 and exchanges what one head of
block 0 added to them. The walk does not change. If the induction head uses what each
word keeps, the 2 answers on day 2 should change places. These are 5,120 random walks,
without repeated words, and only the 2 answers that should change:

| exchanged | original answer | exchanged answer | another word |
| --- | ---: | ---: | ---: |
| L0H0, the previous-word head | 8.9% | **38.7%** | 52.4% |
| L0H1, the other head of the block | 87.4% | 0.1% | 12.5% |

A blind guess is right about 1% of the time, so the network does use what each word
keeps. But 38.7% is far from 100%: the 2 heads are not the whole explanation. I have
not found what is missing.

`dotnet run -c Release -- --measure runs/three-blocks-s0.dat` measures a trained
network again without training it.

## Three seeds

| blocks | day 2 right | loss on day 2 |
| ---: | --- | ---: |
| 1 | 14.0%, 12.6%, 9.9% | 3.76, 3.72, 3.87 |
| 2 | 92.7%, 92.8%, 92.1% | 0.29, 0.27, 0.30 |
| 3 | 100.0%, 99.6%, 99.9% | 0.01, 0.04, 0.01 |

With day 2 in another order, the network gets 3% to 5% right. With four random words
between the 2 days, the loss does not change. So it does not count how many words
to go back: it follows the words.

## Reproduce it

```
git clone https://github.com/jacano/induction-heads
cd induction-heads
make run
```

`make run` trains the 3-block network of the article. `make control` runs the
one-block control. The training uses AdamW with a peak learning rate of 0.003 and
weight decay 0.01, 200 warm-up steps, a cosine schedule and 6,000 steps of 128
walks. It logs one row every 25 steps; the last column is the fraction
of day 2 right in the test walks. At the end it prints a new walk and
the answers of the network.

You need the .NET SDK 11 or newer. The first build downloads libtorch, a few
hundred megabytes.

| file | what it does |
| --- | --- |
| `src/Walk.cs` | the 96 words, and one walk to print |
| `src/Program.cs` | the task, the training loop, the CSV |
| `src/Network.cs` | three blocks of attention and nothing else |
| `src/Measure.cs` | the head table, the controls and the ablations |
| `src/Plot.cs` | the three figures, from the CSVs |

`make seeds` runs the nine runs of the article, about 35 minutes.
`make trace` records, at every checkpoint, the best head and the answers on the
example walk: the second panel of the birth figure, and the answers figure.
`make figures` redraws from the CSVs in `runs/`.
`dotnet run -c Release -- --help` lists every flag.

## License

MIT. See [LICENSE](LICENSE).

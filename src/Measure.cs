// What the network learned, and what is left when you remove it.
//
// Three questions: does it use day 1 at all, which positions does each
// head attend to, and what happens when a head or a whole block is turned off.

using TorchSharp;
using static TorchSharp.torch;

namespace Induction;

internal static class Measure
{
    private const int L = 24;
    private const int B = 128;

    public static void Report(Network network, int blocks)
    {
        int vocab = network.VocabSize;
        Tensor a = torch.randint(0, vocab, new long[] { B, L });
        Tensor different = torch.randint(0, vocab, new long[] { B, L });
        Tensor gap = torch.randint(0, vocab, new long[] { B, 4 });
        Tensor shuffled = a.index_select(1, torch.randperm(L));

        (double first, double second, double right) = Check(network, torch.cat([a, a], 1), L);
        Console.WriteLine();
        Console.WriteLine($"loss: day 1 {first:F2} | day 2 {second:F2} | right {right:P1}");

        Console.WriteLine("what the network is shown                day 2   right");
        Row(network, "the same walk twice", torch.cat([a, a], 1), L);
        Row(network, "a different walk", torch.cat([a, different], 1), L);
        Row(network, "the same words, shuffled", torch.cat([a, shuffled], 1), L);
        Row(network, "the same walk, 4 in between", torch.cat([a, gap, a], 1), L + 4);

        Heads(network, torch.cat([a, a], 1));
        Ablate(network, blocks, torch.cat([a, a], 1));
        Swap(network);
        Walk.Show(network);
    }

    private static void Row(Network network, string label, Tensor seq, int start)
    {
        (_, double second, double right) = Check(network, seq, start);
        Console.WriteLine($"{label,-34}{second,10:F2}{right,9:P1}");
    }

    private static void Heads(Network network, Tensor seq)
    {
        Console.WriteLine("fraction of attention, queries on day 2");
        Console.WriteLine($"{"head",6}{"prev",8}{"earlier copy",15}{"after it",11}");
        using (torch.no_grad())
        {
            network.forward(seq.narrow(1, 0, seq.shape[1] - 1), keep: true);
            for (int b = 0; b < network.Blocks.Count; b++)
            {
                Block block = network.Blocks[b];
                Tensor attention = block.Attention!.mean(new long[] { 0 }); // [heads, t, t]
                for (int h = 0; h < attention.shape[0]; h++)
                {
                    Tensor head = attention[h];
                    double prev = 0, copy = 0, after = 0;
                    int rows = 0;
                    for (int p = L; p <= 2 * L - 2; p++)
                    {
                        prev += head[p, p - 1].item<float>();
                        copy += head[p, p - L].item<float>();
                        after += head[p, p - L + 1].item<float>();
                        rows++;
                    }
                    Console.WriteLine($"{$"L{b}H{h}",6}{prev / rows,8:F3}" +
                                      $"{copy / rows,15:F3}{after / rows,11:F3}");
                }
            }
        }
    }

    private static void Ablate(Network network, int blocks, Tensor seq)
    {
        Console.WriteLine("turn it off                              day 2   right");
        foreach (Block block in network.Blocks) block.Save();
        for (int b = 0; b < blocks; b++)
        {
            Block block = network.Blocks[b];
            for (int h = 0; h < block.Heads; h++)
            {
                block.Mute(h);
                (_, double second, double right) = Check(network, seq, L);
                block.Restore();
                Console.WriteLine($"{"  L" + b + "H" + h,-34}{second,10:F2}{right,9:P1}");
            }
        }
        for (int b = 0; b < blocks; b++)
        {
            network.Blocks[b].MuteAll();
            (_, double second, double right) = Check(network, seq, L);
            network.Blocks[b].Restore();
            Console.WriteLine($"{"  block " + b,-34}{second,10:F2}{right,9:P1}");
        }
    }



    /// <summary>
    /// Does the last block use what a head of block 0 adds to each word? Take 2 words
    /// of day 1, exchange what that head added to them, and ask on day 2 at the word
    /// before each one. If the answer depends on it, the 2 answers change places.
    /// </summary>
    private static void Swap(Network network)
    {
        const int pairs = 40;
        // Its own generator, so that this check does not change any other number. No
        // word is repeated in a walk, so each question has one right answer.
        Random rng = new(5);
        Console.WriteLine("exchange it between 2 words of day 1    same answer   exchanged   other answers right");
        for (int h = 0; h < network.Blocks[0].Heads; h++)
        {
            double same = 0, exchanged = 0, others = 0;
            for (int n = 0; n < pairs; n++)
            {
                long i = rng.Next(1, L), j;
                do j = rng.Next(1, L); while (Math.Abs(i - j) < 2);

                using (torch.no_grad())
                {
                    using var scope = torch.NewDisposeScope();
                    long[] words = new long[B * L];
                    for (int b = 0; b < B; b++)
                    {
                        long[] all = Enumerable.Range(0, network.VocabSize).Select(word => (long)word).ToArray();
                        rng.Shuffle(all);
                        Array.Copy(all, 0, words, b * L, L);
                    }
                    Tensor day = torch.tensor(words).reshape(B, L);
                    network.Blocks[0].Swap = (h, i, j);
                    // The answer at position L + p is the word p + 1 of the walk.
                    Tensor said = network.forward(torch.cat([day, day], 1)).argmax(-1).narrow(1, L, L - 1);
                    network.Blocks[0].Swap = null;

                    Tensor right = said.eq(day.narrow(1, 1, L - 1)).to_type(ScalarType.Float32);
                    double atPair = right.select(1, i - 1).sum().item<float>() + right.select(1, j - 1).sum().item<float>();
                    same += atPair / (2 * B);
                    others += (right.sum().item<float>() - atPair) / (B * (L - 3));
                    exchanged += (said.select(1, i - 1).eq(day.select(1, j)).sum().item<long>()
                        + said.select(1, j - 1).eq(day.select(1, i)).sum().item<long>()) / (2.0 * B);
                }
            }
            Console.WriteLine($"{"  L0H" + h,-38}{same / pairs,13:P1}{exchanged / pairs,12:P1}{others / pairs,22:P1}");
        }
    }

    /// <summary>Loss on each day, and the fraction of right tokens, for one arrangement.</summary>
    private static (double First, double Second, double Right) Check(Network network, Tensor seq, int start)
    {
        using (torch.no_grad())
        {
            using var scope = torch.NewDisposeScope();
            Tensor x = seq.narrow(1, 0, seq.shape[1] - 1);
            Tensor y = seq.narrow(1, 1, seq.shape[1] - 1);
            Tensor logits = network.forward(x);
            Tensor nll = Program.Nll(logits, y);

            double first = nll.narrow(1, 0, start - 1).mean().item<float>();
            double second = nll.narrow(1, start, nll.shape[1] - start).mean().item<float>();
            Tensor correct = logits.narrow(1, start, logits.shape[1] - start)
                .argmax(-1).eq(y.narrow(1, start, y.shape[1] - start));
            return (first, second, correct.to_type(ScalarType.Float32).mean().item<float>());
        }
    }

    /// <summary>The largest fraction of attention that any head gives to the answer position.</summary>
    public static double BestHead(Network network, Tensor first)
    {
        Tensor seq = torch.cat([first, first], dim: 1);
        using (torch.no_grad())
        {
            network.forward(seq.narrow(1, 0, seq.shape[1] - 1), keep: true);
            double best = 0;
            foreach (Block block in network.Blocks)
            {
                Tensor attention = block.Attention!.mean(new long[] { 0 });
                for (int h = 0; h < attention.shape[0]; h++)
                {
                    double sum = 0;
                    int rows = 0;
                    for (int p = L; p <= 2 * L - 2; p++)
                    {
                        sum += attention[h][p, p - L + 1].item<float>();
                        rows++;
                    }
                    best = Math.Max(best, sum / rows);
                }
            }
            return best;
        }
    }
}

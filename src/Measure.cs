// What the network learned, and what is left when you remove it.
//
// Three questions: does it use the earlier copy at all, which positions does each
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
        Console.WriteLine($"loss: first copy {first:F2} | second copy {second:F2} | right {right:P1}");

        Console.WriteLine("what the network is shown          second copy   right");
        Row(network, "the same string twice", torch.cat([a, a], 1), L);
        Row(network, "a different string", torch.cat([a, different], 1), L);
        Row(network, "the same tokens, shuffled", torch.cat([a, shuffled], 1), L);
        Row(network, "the same string, 4 in between", torch.cat([a, gap, a], 1), L + 4);

        Heads(network, torch.cat([a, a], 1));
        Ablate(network, blocks, torch.cat([a, a], 1));
    }

    private static void Row(Network network, string label, Tensor seq, int start)
    {
        (_, double second, double right) = Check(network, seq, start);
        Console.WriteLine($"{label,-34}{second,10:F2}{right,9:P1}");
    }

    private static void Heads(Network network, Tensor seq)
    {
        Console.WriteLine("fraction of attention, queries in the second copy");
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
        Console.WriteLine("turn it off                        second copy   right");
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



    /// <summary>Loss on each copy, and the fraction of right tokens, for one arrangement.</summary>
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

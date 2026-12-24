// Induction heads in a small attention-only transformer.
//
//   make run                          # train, log, draw the figures
//   make run ARGS="--blocks 1"        # the control: one block never finds it
//   make run ARGS="--seed 3"          # another seed
//
// The task is a random walk through a town, then the same walk again: a list of
// the things you pass, on day 1 and on day 2. Day 1 cannot be guessed. Day 2 can,
// but only by a circuit nobody asked for: find the last time you passed this
// thing, and copy the thing that followed it. Walk.cs has the words.
//
// The article is at https://jacano.github.io/blog/induction-heads-the-jump-from-nothing-to-a-circuit/

using System.Diagnostics;
using System.Globalization;
using TorchSharp;
using static TorchSharp.torch;

namespace Induction;

internal static class Program
{
    // The settings the article uses.
    private const int Vocab = 96;      // things you can pass on a walk
    private const int Context = 64;    // the longest input is 2 × 32 - 1 tokens
    private const int Width = 64;      // numbers per position
    private const int Heads = 2;       // heads per block
    private const int Blocks = 3;      // blocks. Three is the article's run; two is the smallest that works.
    private const int Batch = 128;     // walks per step
    private const int LMin = 8;        // the length of the walk moves from batch to batch
    private const int LMax = 32;
    private const int Steps = 6000;
    private const double Lr = 3e-3;
    private const double Wd = 0.01;
    private const int Warmup = 200;
    private const int EvalEvery = 25;
    private const int EvalBatches = 24;
    private const int Seed = 0;

    private const string FigDir = "figures";

    private static readonly Stopwatch Clock = Stopwatch.StartNew();

    private static void Main(string[] args)
    {
        if (Array.IndexOf(args, "--help") >= 0 || Array.IndexOf(args, "-h") >= 0)
        {
            Usage();
            return;
        }

        if (Array.IndexOf(args, "--figures") >= 0)
        {
            Plot.WriteAll("runs", FigDir);
            return;
        }

        int blocks = IntArg(args, "blocks", Blocks);
        int seed = IntArg(args, "seed", Seed);
        int steps = IntArg(args, "steps", Steps);
        double lr0 = DoubleArg(args, "lr", Lr);
        string depth = blocks switch { 1 => "one-block", 2 => "two-blocks", 3 => "three-blocks", _ => $"{blocks}-blocks" };
        string csvPath = StringArg(args, "out", $"runs/{depth}-s{seed}.csv");
        bool trace = Array.IndexOf(args, "--trace") >= 0;

        torch.manual_seed(seed);
        Random rng = new(seed);

        var network = new Network(Vocab, Context, Width, Heads, blocks);
        long weights = network.parameters().Sum(p => p.numel());
        Console.WriteLine($"task: {Vocab} things, walk length {LMin}..{LMax} | " +
                          $"network: {weights:N0} weights, {blocks} block(s), {Heads} heads, width {Width}");

        if (StringArg(args, "measure", null) is { Length: > 0 } saved)
        {
            network.load(saved);
            Measure.Report(network, blocks);
            return;
        }

        // The eval batches are drawn once, before training, so every checkpoint
        // sees the same walks.
        var evaluated = BuildEval(1234, repeat: true);
        var control = BuildEval(777, repeat: false);
        Tensor traceBatch = torch.randint(0, Vocab, new long[] { 64, 24 });

        using var optimiser = torch.optim.AdamW(network.parameters(), lr: Lr, weight_decay: Wd);
        Directory.CreateDirectory(Path.GetDirectoryName(csvPath) ?? ".");
        using StreamWriter? traceCsv = trace ? new StreamWriter("runs/trace.csv") : null;
        if (traceCsv != null) traceCsv.NewLine = "\n";
        traceCsv?.WriteLine("step,tokens,loss,first,second,score,head,right");
        using StreamWriter? answersCsv = trace ? new StreamWriter("runs/answers.csv") : null;
        if (answersCsv != null) answersCsv.NewLine = "\n";
        answersCsv?.WriteLine("step,tokens,right,answers");

        long tokens = 0;
        double trainLoss = 0;

        using (var csv = new StreamWriter(csvPath))
        {
            csv.NewLine = "\n";
            csv.WriteLine("step,tokens,loss,first,second,score,ctl,right");

            for (int step = 0; step < steps; step++)
            {
                double lr = step < Warmup
                    ? lr0 * (step + 1) / Warmup
                    : lr0 * (0.1 + 0.9 * 0.5 * (1 + Math.Cos(Math.PI * (step - Warmup) / (double)(steps - Warmup))));
                foreach (var group in optimiser.ParamGroups) group.LearningRate = lr;

                using var scope = torch.NewDisposeScope();
                (Tensor x, Tensor y) = Sample(rng, Batch, LMin, LMax, Vocab);
                tokens += x.numel();
                Tensor loss = Nll(network.forward(x), y).mean();
                trainLoss = loss.item<float>();

                optimiser.zero_grad();
                loss.backward();
                optimiser.step();

                if (step % EvalEvery != 0 && step != steps - 1) continue;
                (double first, double second, double right) = Copies(network, evaluated);
                (double ctlFirst, double ctlSecond, _) = Copies(network, control);
                csv.WriteLine($"{step},{tokens},{trainLoss:F6},{first:F6},{second:F6},{second - first:F6},{ctlSecond - ctlFirst:F6},{right:F6}");
                csv.Flush();
                if (traceCsv != null)
                {
                    traceCsv.WriteLine($"{step},{tokens},{trainLoss:F6},{first:F6},{second:F6},{second - first:F6},{Measure.BestHead(network, traceBatch):F6},{right:F6}");
                    traceCsv.Flush();
                }
                answersCsv?.WriteLine($"{step},{tokens},{right:F6},{string.Join(' ', Walk.Answers(network, Walk.Example))}");
                Console.WriteLine($"step {step,5} | {tokens / 1e6,6:F1}M | day 1 {first:F2} day 2 {second:F2} " +
                                  $"score {second - first:+0.00;-0.00} | right {right * 100,5:F1}% | {Clock.Elapsed.TotalSeconds,5:F0}s");
            }
        }

        // Plot.WriteAll reads both files back, so close the writers before it runs.
        traceCsv?.Dispose();
        answersCsv?.Dispose();

        network.save(Path.ChangeExtension(csvPath, ".dat"));
        Console.WriteLine($"wrote {csvPath} | {Clock.Elapsed.TotalSeconds:F0}s");

        Measure.Report(network, blocks);
        Plot.WriteAll(Path.GetDirectoryName(csvPath) ?? ".", FigDir);
        Console.WriteLine($"total {Clock.Elapsed.TotalSeconds:F0}s");
    }

    // -----------------------------------------------------------------------

    /// <summary>One walk and the same walk again. The length moves with the batch.</summary>
    internal static (Tensor X, Tensor Y) Sample(Random rng, int batch, int lo, int hi, int vocab)
    {
        int length = rng.Next(lo, hi + 1);
        Tensor half = torch.randint(0, vocab, new long[] { batch, length });
        return Halves(torch.cat([half, half], dim: 1), length);
    }

    /// <summary>The inputs and the targets of one walk, cut before the last token.</summary>
    private static (Tensor X, Tensor Y) Halves(Tensor seq, int length) =>
        (seq.narrow(1, 0, 2 * length - 1), seq.narrow(1, 1, 2 * length - 1));

    /// <summary>A set of batches drawn once, so every checkpoint sees the same walks.</summary>
    private static List<(Tensor X, Tensor Y)> BuildEval(int seed, bool repeat)
    {
        Random rng = new(seed);
        var batches = new List<(Tensor, Tensor)>();
        for (int i = 0; i < EvalBatches; i++)
        {
            int length = rng.Next(LMin, LMax + 1);
            Tensor first = torch.randint(0, Vocab, new long[] { Batch, length });
            Tensor second = repeat ? first : torch.randint(0, Vocab, new long[] { Batch, length });
            batches.Add(Halves(torch.cat([first, second], dim: 1), length));
        }
        return batches;
    }

    /// <summary>Loss on both days and accuracy on the second, averaged over a set of batches.</summary>
    internal static (double First, double Second, double Right) Copies(Network network, List<(Tensor X, Tensor Y)> batches)
    {
        double first = 0, second = 0, right = 0;
        using (torch.no_grad())
        {
            foreach ((Tensor x, Tensor y) in batches)
            {
                using var scope = torch.NewDisposeScope();
                (double f, double s, double r) = OneCopy(network, x, y);
                first += f; second += s; right += r;
            }
        }
        return (first / batches.Count, second / batches.Count, right / batches.Count);
    }

    /// <summary>
    /// The two halves of one batch. Position p answers the token at p + 1. The
    /// position that answers the first token of day 2 belongs to neither
    /// half: nothing earlier says what that token is.
    /// </summary>
    internal static (double First, double Second, double Right) OneCopy(Network network, Tensor x, Tensor y)
    {
        long half = (x.shape[1] + 1) / 2;
        Tensor logits = network.forward(x);
        Tensor nll = Nll(logits, y);
        long tail = x.shape[1] - half;
        Tensor correct = logits.narrow(1, half, tail).argmax(-1).eq(y.narrow(1, half, tail));
        return (nll.narrow(1, 0, half - 1).mean().item<float>(),
                nll.narrow(1, half, tail).mean().item<float>(),
                correct.to_type(ScalarType.Float32).mean().item<float>());
    }

    /// <summary>The loss of every position: how much the right token cost.</summary>
    internal static Tensor Nll(Tensor logits, Tensor targets)
    {
        Tensor logp = torch.nn.functional.log_softmax(logits, dim: -1);
        return -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1);
    }

    private static double DoubleArg(string[] args, string name, double fallback) =>
        StringArg(args, name, null) is { Length: > 0 } text
            ? double.Parse(text, CultureInfo.InvariantCulture)
            : fallback;

    private static int IntArg(string[] args, string name, int fallback) =>
        StringArg(args, name, null) is { Length: > 0 } text
            ? int.Parse(text, CultureInfo.InvariantCulture)
            : fallback;

    private static string StringArg(string[] args, string name, string? fallback)
    {
        int at = Array.IndexOf(args, "--" + name);
        return at >= 0 && at + 1 < args.Length ? args[at + 1] : fallback ?? "";
    }

    private static void Usage()
    {
        Console.WriteLine("Usage: dotnet run -c Release -- [options]");
        Console.WriteLine("  --blocks N    attention blocks to train (default 3)");
        Console.WriteLine("  --seed N      random seed (default 0)");
        Console.WriteLine("  --steps N     training steps (default 6000)");
        Console.WriteLine("  --lr X        peak learning rate (default 0.003)");
        Console.WriteLine("  --out PATH    CSV path (default runs/<depth>-s<seed>.csv)");
        Console.WriteLine("  --trace       also log the best head and the answers at every checkpoint");
        Console.WriteLine("  --measure PATH  measure a saved network again, and exit");
        Console.WriteLine("  --figures     redraw the figures from runs/ and exit");
        Console.WriteLine("  --help        show this text");
    }
}

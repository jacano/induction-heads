// Reads the run CSVs and writes the figures as SVG. A chart has to come from the
// data behind it, so the generator lives next to the training run that writes the
// CSV, and the two cannot drift apart.

using System.Globalization;
using System.Text;

namespace Induction;

internal sealed class Run
{
    public required string Label;
    public required string Color;
    public List<(double X, double Y)> Points = [];
    public double Width = 2.4;
}

/// <summary>One plot box: where it sits on the card, and which numbers it covers.</summary>
internal sealed class Box
{
    public double Left, Top, Width, Height;
    public double XMin, XMax, YMin, YMax;
    public double Px(double x) => Left + (x - XMin) / (XMax - XMin) * Width;
    public double Py(double y) => Top + Height - (y - YMin) / (YMax - YMin) * Height;
}

public static class Plot
{
    private const int W = 900, H = 460;
    private const string TextColor = "#64748b";
    private const string GridColor = "#e2e8f0";
    private const string AxisColor = "#94a3b8";

    private static string F(double value, int digits) =>
        value.ToString("F" + digits, CultureInfo.InvariantCulture);

    private static StringBuilder Canvas(int height, string title, string subtitle)
    {
        StringBuilder svg = new();
        svg.Append($"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{W}\" height=\"{height}\" viewBox=\"0 0 {W} {height}\" font-family=\"ui-sans-serif,system-ui,Segoe UI,Helvetica,Arial,sans-serif\">\n");
        svg.Append($"<rect width=\"{W}\" height=\"{height}\" fill=\"#ffffff\"/>\n");
        svg.Append($"<text x=\"78\" y=\"26\" font-size=\"17\" font-weight=\"600\" fill=\"{TextColor}\">{title}</text>\n");
        if (subtitle.Length > 0)
            svg.Append($"<text x=\"78\" y=\"46\" font-size=\"12\" fill=\"{AxisColor}\">{subtitle}</text>\n");
        return svg;
    }

    private static void Grid(StringBuilder svg, Box box, double[] xTicks, double[] yTicks,
        Func<double, string> xText, Func<double, string> yText, string xLabel, string yLabel)
    {
        foreach (double y in yTicks)
        {
            svg.Append($"<line x1=\"{F(box.Left, 1)}\" y1=\"{F(box.Py(y), 1)}\" x2=\"{F(box.Left + box.Width, 1)}\" y2=\"{F(box.Py(y), 1)}\" stroke=\"{GridColor}\" stroke-width=\"1\"/>\n");
            svg.Append($"<text x=\"{F(box.Left - 8, 1)}\" y=\"{F(box.Py(y) + 4, 1)}\" font-size=\"11\" fill=\"{AxisColor}\" text-anchor=\"end\">{yText(y)}</text>\n");
        }
        foreach (double x in xTicks)
        {
            svg.Append($"<text x=\"{F(box.Px(x), 1)}\" y=\"{F(box.Top + box.Height + 18, 1)}\" font-size=\"11\" fill=\"{AxisColor}\" text-anchor=\"middle\">{xText(x)}</text>\n");
        }
        svg.Append($"<line x1=\"{F(box.Left, 1)}\" y1=\"{F(box.Top + box.Height, 1)}\" x2=\"{F(box.Left + box.Width, 1)}\" y2=\"{F(box.Top + box.Height, 1)}\" stroke=\"{AxisColor}\" stroke-width=\"1\"/>\n");
        svg.Append($"<text x=\"{F(box.Left + box.Width / 2, 1)}\" y=\"{F(box.Top + box.Height + 36, 1)}\" font-size=\"12\" fill=\"{TextColor}\" text-anchor=\"middle\">{xLabel}</text>\n");
        svg.Append($"<text x=\"16\" y=\"{F(box.Top + box.Height / 2, 1)}\" font-size=\"12\" fill=\"{TextColor}\" text-anchor=\"middle\" transform=\"rotate(-90 16 {F(box.Top + box.Height / 2, 1)})\">{yLabel}</text>\n");
    }

    private static void Line(StringBuilder svg, Box box, List<(double X, double Y)> points, string color, double width)
    {
        if (points.Count < 2) return;
        svg.Append("<path d=\"");
        for (int i = 0; i < points.Count; i++)
        {
            double y = Math.Clamp(points[i].Y, box.YMin, box.YMax);
            svg.Append($"{(i == 0 ? "M" : "L")}{F(box.Px(points[i].X), 1)} {F(box.Py(y), 1)}");
        }
        svg.Append($"\" fill=\"none\" stroke=\"{color}\" stroke-width=\"{F(width, 1)}\" stroke-linejoin=\"round\"/>\n");
    }

    private static void Legend(StringBuilder svg, double x, double y, IEnumerable<Run> runs)
    {
        double at = y;
        foreach (Run run in runs)
        {
            svg.Append($"<line x1=\"{F(x, 1)}\" y1=\"{F(at, 1)}\" x2=\"{F(x + 22, 1)}\" y2=\"{F(at, 1)}\" stroke=\"{run.Color}\" stroke-width=\"2.4\"/>\n");
            svg.Append($"<text x=\"{F(x + 30, 1)}\" y=\"{F(at + 4, 1)}\" font-size=\"12\" fill=\"{TextColor}\">{run.Label}</text>\n");
            at += 20;
        }
    }

    private static List<Row> Read(string path)
    {
        List<Row> rows = [];
        if (!File.Exists(path)) return rows;
        foreach (string line in File.ReadLines(path).Skip(1))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            string[] parts = line.Split(',');
            if (parts.Length < 6) continue;
            rows.Add(new Row
            {
                Step = Num(parts[0]),
                Tokens = Num(parts[1]),
                Loss = Num(parts[2]),
                First = Num(parts[3]),
                Second = Num(parts[4]),
                Score = Num(parts[5]),
                Extra = parts.Length > 6 ? Num(parts[6]) : 0,
                Right = parts.Length > 7 ? Num(parts[7]) : 0,
            });
        }
        return rows;
    }

    public sealed class Row
    {
        public double Step, Tokens, Loss, First, Second, Score, Extra, Right;
    }

    private static double Num(string text) =>
        double.Parse(text, NumberStyles.Float, CultureInfo.InvariantCulture);

    /// <summary>Every figure this repository has, from the runs it wrote.</summary>
    public static void WriteAll(string runsDir, string figDir)
    {
        Directory.CreateDirectory(figDir);
        Jump(runsDir, Path.Combine(figDir, "jump.svg"));
        Birth(runsDir, Path.Combine(figDir, "birth.svg"));
        Answers(runsDir, Path.Combine(figDir, "answers.svg"));
    }

    /// <summary>
    /// What the network says on day 2 of one walk, at 3 checkpoints: the start, the
    /// one closest to half of day 2 right in the test walks, and the last.
    /// </summary>
    private static void Answers(string runsDir, string path)
    {
        string source = Path.Combine(runsDir, "answers.csv");
        if (!File.Exists(source)) return;
        List<string[]> rows = File.ReadLines(source).Skip(1).Select(line => line.Split(',')).ToList();
        string[] walk = Walk.Example.Select(word => Walk.Words[word]).ToArray();

        StringBuilder svg = Canvas(530, "The same walk, at 3 moments of the training", "");
        Key(svg, 78, "#e8f0fe", "#1a73e8", "right answer");
        Key(svg, 210, "#fee2e2", "#f87171", "wrong answer");
        Key(svg, 346, "#ffffff", AxisColor, "what the network is given");
        Cards(svg, 90, "day 1", walk, _ => ("#ffffff", AxisColor));

        double top = 186;
        foreach (string step in new[] { "400", "575", rows[^1][0] })
        {
            string[] row = rows.First(r => r[0] == step);
            string[] said = [walk[0], .. row[3].Split(' ')];
            Cards(svg, top, $"day 2, after {F(Num(row[1]) / 1e6, 1)} million words (all the test walks: {F(Num(row[2]) * 100, Num(row[2]) > 0.99 ? 1 : 0)}% right)", said,
                i => i == 0 ? ("#ffffff", AxisColor)
                    : said[i] == walk[i] ? ("#e8f0fe", "#1a73e8") : ("#fee2e2", "#f87171"));
            top += 90;
        }
        Save(svg, path);
    }

    private static void Key(StringBuilder svg, double x, string fill, string stroke, string text)
    {
        svg.Append($"<rect x=\"{F(x, 0)}\" y=\"40\" width=\"14\" height=\"14\" rx=\"3\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"1.4\"/>\n");
        svg.Append($"<text x=\"{F(x + 21, 0)}\" y=\"52\" font-size=\"13\" fill=\"{TextColor}\">{text}</text>\n");
    }

    private static void Cards(StringBuilder svg, double y, string label, string[] words, Func<int, (string Fill, string Stroke)> look)
    {
        svg.Append($"<text x=\"78\" y=\"{F(y, 0)}\" font-size=\"14\" font-weight=\"600\" fill=\"{TextColor}\">{label}</text>\n");
        for (int i = 0; i < words.Length; i++)
        {
            double x = 78 + i * 99;
            (string fill, string stroke) = look(i);
            svg.Append($"<rect x=\"{F(x, 0)}\" y=\"{F(y + 10, 0)}\" width=\"92\" height=\"44\" rx=\"8\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"1.4\"/>\n");
            svg.Append($"<text x=\"{F(x + 46, 0)}\" y=\"{F(y + 37, 0)}\" font-size=\"15\" font-weight=\"600\" fill=\"#0f172a\" text-anchor=\"middle\">{words[i]}</text>\n");
        }
    }

    private static void Save(StringBuilder svg, string path)
    {
        svg.Append("</svg>\n");
        File.WriteAllText(path, svg.ToString());
        Console.WriteLine($"wrote {path}");
    }

    private static void Jump(string runsDir, string path)
    {
        List<Row> one = Read(Path.Combine(runsDir, "one-block-s0.csv"));
        List<Row> two = Read(Path.Combine(runsDir, "two-blocks-s0.csv"));
        List<Row> three = Read(Path.Combine(runsDir, "three-blocks-s0.csv"));
        if (two.Count == 0) return;

        List<Run> runs =
        [
            new() { Label = "1 block (26,752 weights)", Color = "#94a3b8", Points = one.Select(r => (r.Tokens / 1e6, r.Score)).ToList() },
            new() { Label = "2 blocks (43,200 weights)", Color = "#e8710a", Points = two.Select(r => (r.Tokens / 1e6, r.Score)).ToList(), Width = 2.6 },
            new() { Label = "3 blocks (59,648 weights)", Color = "#1a73e8", Points = three.Select(r => (r.Tokens / 1e6, r.Score)).ToList() },
        ];

        StringBuilder svg = Canvas(H, "Induction score against words read", "loss on day 2 minus the loss on day 1");
        Box box = new() { Left = 78, Top = 62, Width = 780, Height = 320, XMin = 0, XMax = 12, YMin = -4.8, YMax = 0.2 };
        Grid(svg, box, [0, 2, 4, 6, 8, 10, 12], [0, -1, -2, -3, -4], v => F(v, 0), v => F(v, 0),
            "words read (millions)", "induction score");
        svg.Append($"<line x1=\"{F(box.Left, 1)}\" y1=\"{F(box.Py(0), 1)}\" x2=\"{F(box.Left + box.Width, 1)}\" y2=\"{F(box.Py(0), 1)}\" stroke=\"#444\" stroke-width=\"1\"/>\n");
        foreach (Run run in runs) if (run.Points.Count > 0) Line(svg, box, run.Points, run.Color, run.Width);
        Legend(svg, 610, 215, runs);
        Save(svg, path);
    }

    private static void Birth(string runsDir, string path)
    {
        List<Row> rows = Read(Path.Combine(runsDir, "trace.csv"));
        if (rows.Count == 0) return;

        StringBuilder svg = Canvas(720, "Loss and attention during the training", "");
        Box top = new() { Left = 78, Top = 70, Width = 780, Height = 260, XMin = 0, XMax = 12, YMin = 0, YMax = 5.2 };
        Grid(svg, top, [0, 2, 4, 6, 8, 10, 12], [0, 1, 2, 3, 4, 5], v => F(v, 0), v => F(v, 0),
            "", "loss per word");
        Line(svg, top, rows.Select(r => (r.Tokens / 1e6, r.First)).ToList(), "#1a73e8", 2.0);
        Line(svg, top, rows.Select(r => (r.Tokens / 1e6, r.Second)).ToList(), "#e8710a", 2.0);
        Legend(svg, 640, 190, [
            new() { Label = "day 1", Color = "#1a73e8" },
            new() { Label = "day 2", Color = "#e8710a" },
        ]);

        Box bottom = new() { Left = 78, Top = 400, Width = 780, Height = 200, XMin = 0, XMax = 12, YMin = 0, YMax = 1 };
        Grid(svg, bottom, [0, 2, 4, 6, 8, 10, 12], [0, 0.2, 0.4, 0.6, 0.8, 1.0], v => F(v, 0), v => F(v, 1),
            "words read (millions)", "fraction of attention");
        // The trace uses 24-token walks. A query at p on day 2 sees p + 1
        // tokens, so uniform attention puts 1 / (p + 1) on each. Average p = 24..46.
        double chance = Enumerable.Range(24, 23).Average(p => 1.0 / (p + 1));
        svg.Append($"<line x1=\"{F(bottom.Left, 1)}\" y1=\"{F(bottom.Py(chance), 1)}\" x2=\"{F(bottom.Left + bottom.Width, 1)}\" y2=\"{F(bottom.Py(chance), 1)}\" stroke=\"#888\" stroke-dasharray=\"2 3\" stroke-width=\"1\"/>\n");
        Line(svg, bottom, rows.Select(r => (r.Tokens / 1e6, r.Extra)).ToList(), "#d93025", 2.4);
        Legend(svg, 430, 520, [
            new() { Label = "best head: attention on what came next on day 1", Color = "#d93025" },
        ]);
        Save(svg, path);
    }
}

// The Network: attention blocks and nothing else. The article uses three.
//
// Each position holds a vector of `width` numbers. One table turns a token into
// that vector, and a second table says where in the string the token sits. Each
// block rescales the vectors, lets the positions look at each other, and adds the
// result back. There is no MLP. The readout is the token table read backwards.

using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Induction;

internal sealed class Block : torch.nn.Module<Tensor, Tensor>
{
    private readonly Norm _norm;
    private readonly Linear _qkv;
    private readonly Linear _project;
    private readonly int _heads;
    private readonly int _dHead;

    /// <summary>The attention of the last forward pass, when `keep` asked for it.</summary>
    public Tensor? Attention { get; private set; }

    public int Heads => _heads;

    /// <summary>
    /// When it is set, the results of one head at positions I and J change places
    /// before they are added. The words, and the other head, stay as they are.
    /// </summary>
    public (int Head, long I, long J)? Swap { get; set; }

    private Tensor? _saved;

    public void Save() => _saved = _project.weight.detach().clone();

    /// <summary>
    /// Turn one head off. The projection reads the heads side by side, so a head is
    /// a range of its input: dimension 1 of the weight, which is [output, input].
    /// </summary>
    public void Mute(int head)
    {
        using (torch.no_grad())
            _project.weight.index_fill_(1, torch.arange(head * _dHead, (head + 1) * _dHead, dtype: ScalarType.Int64), 0);
    }

    public void MuteAll()
    {
        using (torch.no_grad()) _project.weight.zero_();
    }

    public void Restore()
    {
        using (torch.no_grad()) _project.weight.copy_(_saved!);
    }

    public Block(int width, int heads) : base(nameof(Block))
    {
        _heads = heads;
        _dHead = width / heads;
        _norm = new Norm(width);
        _qkv = torch.nn.Linear(width, 3 * width, hasBias: false);
        _project = torch.nn.Linear(width, width, hasBias: false);
        RegisterComponents();
    }

    public override Tensor forward(Tensor x) => forward(x, keep: false);

    public Tensor forward(Tensor x, bool keep)
    {
        long batch = x.shape[0], length = x.shape[1], width = x.shape[2];
        Tensor mixed = _qkv.forward(_norm.forward(x)).reshape(batch, length, 3, _heads, _dHead);

        // Split into the three questions and move the head axis next to the batch.
        Tensor q = mixed.select(2, 0).transpose(1, 2); // [batch, heads, length, dHead]
        Tensor k = mixed.select(2, 1).transpose(1, 2);
        Tensor v = mixed.select(2, 2).transpose(1, 2);

        Tensor attentionWeights = (q.matmul(k.transpose(-2, -1)) / Math.Sqrt(_dHead));
        // A position may only look at itself and at what came before it.
        Tensor ahead = torch.triu(torch.ones(length, length, dtype: ScalarType.Bool), 1);
        attentionWeights = attentionWeights.masked_fill(ahead, double.NegativeInfinity).softmax(-1);
        if (keep) Attention = attentionWeights.detach();

        Tensor result = attentionWeights.matmul(v); // [batch, heads, length, dHead]
        if (Swap is var (head, i, j))
        {
            long[] order = Enumerable.Range(0, (int)length).Select(p => (long)p).ToArray();
            (order[i], order[j]) = (j, i);
            Tensor swapped = result.select(1, head).index_select(1, torch.tensor(order));
            result = result.clone();
            result.select(1, head).copy_(swapped);
        }
        Tensor outv = result.transpose(1, 2).reshape(batch, length, width);
        return x + _project.forward(outv);
    }
}

/// <summary>Keep every vector in a stable range. One weight per entry, no bias.</summary>
internal sealed class Norm : torch.nn.Module<Tensor, Tensor>
{
    private readonly Parameter _gain;

    public Norm(int width) : base(nameof(Norm))
    {
        _gain = new Parameter(torch.ones(width));
        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        Tensor mean = x.mean(new long[] { -1 }, keepdim: true);
        Tensor variance = x.var(new long[] { -1 }, unbiased: false, keepdim: true);
        return (x - mean) / torch.sqrt(variance + 1e-5) * _gain;
    }
}

internal sealed class Network : torch.nn.Module<Tensor, Tensor>
{
    private readonly Embedding _token;
    private readonly Embedding _position;
    private readonly List<Block> _blocks;
    private readonly Norm _norm;

    public Network(int vocab, int context, int width, int heads, int blocks) : base(nameof(Network))
    {
        _token = torch.nn.Embedding(vocab, width);
        _position = torch.nn.Embedding(context, width);
        _blocks = [];
        for (int i = 0; i < blocks; i++)
        {
            var block = new Block(width, heads);
            _blocks.Add(block);
            register_module($"block{i}", block);
        }
        _norm = new Norm(width);
        RegisterComponents();
        Initialize();
    }

    /// <summary>Every table starts from one narrow normal. The framework default is wider.</summary>
    private void Initialize()
    {
        using (torch.no_grad())
        {
            foreach ((string _, Parameter p) in named_parameters()) p.normal_(0, 0.02);
        }
    }

    public override Tensor forward(Tensor index) => forward(index, keep: false);

    public int VocabSize => (int)_token.weight.shape[0];

    public Tensor forward(Tensor index, bool keep)
    {
        long length = index.shape[1];
        Tensor x = _token.forward(index)
                   + _position.forward(torch.arange(length, dtype: ScalarType.Int64));
        foreach (Block block in _blocks) x = block.forward(x, keep);
        // The readout is the token table read backwards, so one table does both jobs.
        return _norm.forward(x).matmul(_token.weight.transpose(0, 1));
    }

    public IReadOnlyList<Block> Blocks => _blocks;
}

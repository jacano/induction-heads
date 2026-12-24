// The words behind the tokens. The network only sees the numbers 0 to 95; each
// number is one thing you can pass on a walk, and this table prints it as a word.

using TorchSharp;
using static TorchSharp.torch;

namespace Induction;

internal static class Walk
{
    public static readonly string[] Things =
    [
        "tree", "bench", "bakery", "fountain", "church", "statue", "bridge", "school",
        "market", "park", "museum", "library", "bank", "hotel", "station", "pharmacy",
        "cafe", "florist", "butcher", "barber", "theater", "cinema", "gym", "hospital",
        "garage", "garden", "pond", "river", "canal", "tower", "castle", "square",
        "gate", "fence", "wall", "stairs", "tunnel", "lamp", "clock", "mailbox",
        "kiosk", "playground", "swing", "slide", "hedge", "bush", "lawn", "meadow",
        "path", "alley", "corner", "crossing", "sign", "poster", "mural", "flag",
        "bin", "hydrant", "well", "pump", "shed", "barn", "stable", "farm",
        "orchard", "mill", "workshop", "factory", "warehouse", "office", "court", "embassy",
        "arch", "column", "chapel", "cemetery", "monument", "gallery", "bookshop", "toyshop",
        "grocery", "laundry", "tailor", "jeweler", "restaurant", "pizzeria", "tavern", "terrace",
        "balcony", "porch", "doorway", "courtyard", "greenhouse", "pier", "harbor", "beach",
    ];

    /// <summary>The walk of the article: the first 8 things of the table.</summary>
    public static readonly long[] Example = [0, 1, 2, 3, 4, 5, 6, 7];

    /// <summary>
    /// The network reads the same walk on 2 days, and this is what it says on the
    /// second. The first thing of day 2 cannot be known, so the answers start at the
    /// second and there is one less than there are things.
    /// </summary>
    public static string[] Answers(Network network, long[] day)
    {
        using (torch.no_grad())
        {
            using var scope = torch.NewDisposeScope();
            Tensor seen = torch.tensor(day.Concat(day).ToArray()).unsqueeze(0);
            Tensor said = network.forward(seen).argmax(-1);
            return Enumerable.Range(day.Length, day.Length - 1)
                .Select(p => Things[said[0, p].item<long>()]).ToArray();
        }
    }

    /// <summary>One new walk, taken on 2 days, and what the network says on the second.</summary>
    public static void Show(Network network)
    {
        // Its own generator, so that showing a walk does not change any measured number.
        int[] walk = Enumerable.Range(0, Things.Length).ToArray();
        new Random(8).Shuffle(walk);
        long[] day = walk.Take(8).Select(thing => (long)thing).ToArray();

        Console.WriteLine("one new walk, on 2 days; on day 2 the network says each next thing");
        Console.WriteLine($"  day 1            {string.Join(' ', day.Select(thing => Things[thing]))}");
        Console.WriteLine($"  day 2, answers   {Things[day[0]]} -> {string.Join(' ', Answers(network, day))}");
    }
}

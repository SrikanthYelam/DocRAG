namespace DocRAG.Infrastructure;

/// <summary>
/// Splits free text into plain search terms (runs of letters and digits). Each store quotes and joins them in its own
/// query syntax, so no user text is ever interpreted as a search operator.
/// </summary>
internal static class KeywordQuery
{
    public static IReadOnlyList<string> Terms(string text)
    {
        var terms = new List<string>();
        var start = -1;
        for (var i = 0; i <= text.Length; i++)
        {
            var isTermChar = i < text.Length && char.IsLetterOrDigit(text[i]);
            if (isTermChar && start < 0) start = i;
            else if (!isTermChar && start >= 0) { terms.Add(text[start..i]); start = -1; }
        }
        return terms;
    }
}

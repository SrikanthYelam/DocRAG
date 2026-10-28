using DocRAG.Core;
using Microsoft.Extensions.Options;

namespace DocRAG.Infrastructure;

/// <summary>
/// Retrieve, then generate. With <see cref="AnswerOptions.RetryOnInsufficient"/> an InsufficientContext result gets
/// one more attempt: the question is rewritten into a search query and twice as many chunks are retrieved. The retry
/// is not a loop; if it fails too, the first result is returned.
/// </summary>
public sealed class AskService(
    IRetriever retriever, IAnswerGenerator generator, IQueryRewriter rewriter, IOptions<AnswerOptions> options)
{
    private const int MaxTopK = 20;

    public async Task<GeneratedAnswer> AskAsync(
        string question, int topK, RetrievalSource? mode, CancellationToken ct = default)
    {
        var first = await generator.GenerateAsync(question, await retriever.RetrieveAsync(question, topK, mode, ct), ct);
        if (first.Status != AnswerStatus.InsufficientContext || !options.Value.RetryOnInsufficient)
            return first;

        var query = await rewriter.RewriteAsync(question, ct);
        var retried = await generator.GenerateAsync(
            question, await retriever.RetrieveAsync(query, Math.Min(topK * 2, MaxTopK), mode, ct), ct);
        return retried.Status == AnswerStatus.Answered ? retried : first;
    }
}

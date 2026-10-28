using DocRAG.Core;
using DocRAG.Infrastructure;
using Microsoft.Extensions.Options;

namespace DocRAG.Tests;

public class AskServiceTests
{
    private sealed class StubRetriever : IRetriever
    {
        public List<(string Question, int TopK, RetrievalSource? Mode)> Calls { get; } = [];

        public Task<IReadOnlyList<RetrievedChunk>> RetrieveAsync(string question, int topK, RetrievalSource? mode = null, CancellationToken ct = default)
        {
            Calls.Add((question, topK, mode));
            return Task.FromResult<IReadOnlyList<RetrievedChunk>>([Hit($"c{Calls.Count}")]);
        }
    }

    private sealed class StubGenerator(params AnswerStatus[] statuses) : IAnswerGenerator
    {
        public List<(string Question, string FirstChunkId)> Calls { get; } = [];

        public Task<GeneratedAnswer> GenerateAsync(string question, IReadOnlyList<RetrievedChunk> context, CancellationToken ct = default)
        {
            Calls.Add((question, context[0].Chunk.Id));
            var status = statuses[Calls.Count - 1];
            return Task.FromResult(new GeneratedAnswer(status, status == AnswerStatus.Answered ? "yes" : null, [], context));
        }
    }

    private sealed class StubRewriter : IQueryRewriter
    {
        public int Calls { get; private set; }

        public Task<string> RewriteAsync(string question, CancellationToken ct = default)
        {
            Calls++;
            return Task.FromResult("rewritten query");
        }
    }

    private static RetrievedChunk Hit(string id) =>
        new(new DocumentChunk(id, "text", 1, 0, new ChunkMetadata("kb.md", null, [])), 0.5, RetrievalSource.Hybrid, 0.5);

    private static (AskService Service, StubRetriever Retriever, StubGenerator Generator, StubRewriter Rewriter) Build(
        bool retry, params AnswerStatus[] statuses)
    {
        var retriever = new StubRetriever();
        var generator = new StubGenerator(statuses);
        var rewriter = new StubRewriter();
        var service = new AskService(retriever, generator, rewriter,
            Options.Create(new AnswerOptions { RetryOnInsufficient = retry }));
        return (service, retriever, generator, rewriter);
    }

    [Fact]
    public async Task An_answered_question_is_not_retried()
    {
        var (service, retriever, _, rewriter) = Build(true, AnswerStatus.Answered);

        var answer = await service.AskAsync("q?", 5, null);

        Assert.Equal(AnswerStatus.Answered, answer.Status);
        Assert.Single(retriever.Calls);
        Assert.Equal(0, rewriter.Calls);
    }

    [Fact]
    public async Task Retry_is_off_by_default()
    {
        var (service, retriever, _, rewriter) = Build(false, AnswerStatus.InsufficientContext);

        var answer = await service.AskAsync("q?", 5, null);

        Assert.Equal(AnswerStatus.InsufficientContext, answer.Status);
        Assert.Single(retriever.Calls);
        Assert.Equal(0, rewriter.Calls);
    }

    [Fact]
    public async Task Insufficient_answer_is_retried_once_with_a_rewritten_query_and_double_the_topK()
    {
        var (service, retriever, generator, _) = Build(true, AnswerStatus.InsufficientContext, AnswerStatus.Answered);

        var answer = await service.AskAsync("q?", 5, RetrievalSource.Vector);

        Assert.Equal(AnswerStatus.Answered, answer.Status);
        Assert.Equal([("q?", 5, (RetrievalSource?)RetrievalSource.Vector), ("rewritten query", 10, RetrievalSource.Vector)], retriever.Calls);
        // The retry searches with the rewritten query but still answers the user's own question.
        Assert.Equal([("q?", "c1"), ("q?", "c2")], generator.Calls);
    }

    [Fact]
    public async Task Retry_topK_is_capped_at_20()
    {
        var (service, retriever, _, _) = Build(true, AnswerStatus.InsufficientContext, AnswerStatus.Answered);

        await service.AskAsync("q?", 15, null);

        Assert.Equal(20, retriever.Calls[1].TopK);
    }

    [Fact]
    public async Task When_the_retry_is_also_insufficient_the_first_result_is_returned()
    {
        var (service, retriever, generator, _) = Build(true, AnswerStatus.InsufficientContext, AnswerStatus.InsufficientContext);

        var answer = await service.AskAsync("q?", 5, null);

        Assert.Equal(AnswerStatus.InsufficientContext, answer.Status);
        Assert.Equal("c1", answer.RetrievedChunks[0].Chunk.Id);
        Assert.Equal(2, retriever.Calls.Count);
        Assert.Equal(2, generator.Calls.Count);
    }
}

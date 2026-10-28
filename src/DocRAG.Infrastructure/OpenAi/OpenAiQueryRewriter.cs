using DocRAG.Core;
using Microsoft.Extensions.AI;

namespace DocRAG.Infrastructure.OpenAi;

public sealed class OpenAiQueryRewriter(IChatClient chat) : IQueryRewriter
{
    internal const string SystemPrompt = """
        Rewrite the user's question as a search query for a document knowledge base.
        - Make it self-contained and specific; spell out abbreviations and implied subjects.
        - Add the exact terms a policy or technical document would likely use for the same idea (synonyms, formal names).
        - Do not answer the question and do not add facts you were not given.
        Reply with only the rewritten query on one line.
        """;

    public async Task<string> RewriteAsync(string question, CancellationToken ct = default)
    {
        var response = await chat.GetResponseAsync(
            [new ChatMessage(ChatRole.System, SystemPrompt), new ChatMessage(ChatRole.User, question)],
            new ChatOptions { Temperature = 0f },
            ct);

        // Fall back to the original question rather than searching with an empty string.
        var rewritten = response.Text.Trim();
        return rewritten.Length == 0 ? question : rewritten;
    }
}

using DocRAG.Core;
using DocRAG.Infrastructure;
using DocRAG.Infrastructure.OpenAi;
using DocRAG.Infrastructure.Postgres;
using DocRAG.Infrastructure.Sqlite;
using DocRAG.Ingestion;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.Options;
using OpenAI;

namespace DocRAG.Api;

public static class ServiceCollectionExtensions
{
    public static IServiceCollection AddDocRag(this IServiceCollection services, IConfiguration config)
    {
        services.Configure<OpenAiOptions>(config.GetSection(OpenAiOptions.SectionName));
        services.Configure<SqliteVectorStoreOptions>(config.GetSection(SqliteVectorStoreOptions.SectionName));
        services.Configure<ChunkingOptions>(config.GetSection(ChunkingOptions.SectionName));
        services.Configure<RetrievalOptions>(config.GetSection(RetrievalOptions.SectionName));
        services.Configure<AnswerOptions>(config.GetSection(AnswerOptions.SectionName));

        // The OpenAI client is created lazily so the app can start (and /documents parse errors surface)
        // without a key, but any call that needs OpenAI fails with an actionable message.
        services.AddSingleton(sp =>
        {
            // Precedence: OpenAI:ApiKey (user secrets / OpenAI__ApiKey), then the conventional OPENAI_API_KEY.
            var key = sp.GetRequiredService<IOptions<OpenAiOptions>>().Value.ApiKey;
            if (string.IsNullOrWhiteSpace(key))
                key = Environment.GetEnvironmentVariable("OPENAI_API_KEY");
            if (string.IsNullOrWhiteSpace(key))
                throw new InvalidOperationException(
                    "No OpenAI API key found. Set the OPENAI_API_KEY environment variable, or use " +
                    "'dotnet user-secrets set \"OpenAI:ApiKey\" \"sk-...\"' / the OpenAI__ApiKey environment variable.");
            return new OpenAIClient(key);
        });
        services.AddSingleton<IEmbeddingGenerator<string, Embedding<float>>>(sp =>
            sp.GetRequiredService<OpenAIClient>()
                .GetEmbeddingClient(sp.GetRequiredService<IOptions<OpenAiOptions>>().Value.EmbeddingModel)
                .AsIEmbeddingGenerator());
        services.AddSingleton<IChatClient>(sp =>
            sp.GetRequiredService<OpenAIClient>()
                .GetChatClient(sp.GetRequiredService<IOptions<OpenAiOptions>>().Value.ChatModel)
                .AsIChatClient());

        services.AddSingleton<ITokenCounter, TiktokenTokenCounter>();
        services.AddSingleton<IChunker>(sp =>
            new Chunker(sp.GetRequiredService<ITokenCounter>(), sp.GetRequiredService<IOptions<ChunkingOptions>>().Value));
        services.AddSingleton<IDocumentParser, MarkdownParser>();
        services.AddSingleton<IDocumentParser, PdfDocumentParser>();
        services.AddSingleton<IEmbedder, OpenAiEmbedder>();
        AddVectorStore(services, config);
        services.AddSingleton<IRetriever, HybridRetriever>();
        services.AddSingleton<IAnswerGenerator, OpenAiAnswerGenerator>();
        services.AddSingleton<IQueryRewriter, OpenAiQueryRewriter>();
        services.AddSingleton<AskService>();
        services.AddSingleton<IngestionService>();
        return services;
    }

    /// <summary>Registers the one store named by <c>VectorStore:Provider</c>; misconfiguration fails at startup.</summary>
    private static void AddVectorStore(IServiceCollection services, IConfiguration config)
    {
        var name = config["VectorStore:Provider"];
        var provider = VectorStoreProvider.Sqlite;
        if (!string.IsNullOrWhiteSpace(name)
            && (!Enum.TryParse(name, ignoreCase: true, out provider) || !Enum.IsDefined(provider)))
            throw new InvalidOperationException(
                $"Unknown VectorStore:Provider '{name}'. Use one of: {string.Join(", ", Enum.GetNames<VectorStoreProvider>())}.");

        switch (provider)
        {
            case VectorStoreProvider.Sqlite:
                services.AddSingleton<IVectorStore, SqliteVectorStore>();
                break;
            case VectorStoreProvider.Postgres:
                // Dimensions is shared with the SQLite store; the rest lives under VectorStore:Postgres.
                services.Configure<PgVectorStoreOptions>(config.GetSection(SqliteVectorStoreOptions.SectionName));
                services.Configure<PgVectorStoreOptions>(config.GetSection(PgVectorStoreOptions.SectionName));
                if (string.IsNullOrWhiteSpace(config[$"{PgVectorStoreOptions.SectionName}:ConnectionString"]))
                    throw new InvalidOperationException(
                        "VectorStore:Provider is 'Postgres' but VectorStore:Postgres:ConnectionString is empty. " +
                        "Set it (for example the VectorStore__Postgres__ConnectionString environment variable).");
                services.AddSingleton<IVectorStore, PgVectorStore>();
                break;
        }
    }
}

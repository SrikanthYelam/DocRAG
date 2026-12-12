using DocRAG.Api;
using DocRAG.Core;
using DocRAG.Infrastructure;
using DocRAG.Infrastructure.Postgres;
using DocRAG.Infrastructure.Sqlite;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;

namespace DocRAG.Tests;

public sealed class VectorStoreRegistrationTests
{
    private static IServiceCollection Register(params (string Key, string Value)[] settings)
    {
        var config = new ConfigurationBuilder()
            .AddInMemoryCollection(settings.ToDictionary(s => s.Key, s => (string?)s.Value))
            .Build();
        return new ServiceCollection().AddDocRag(config);
    }

    private static Type? StoreType(IServiceCollection services) =>
        services.Single(d => d.ServiceType == typeof(IVectorStore)).ImplementationType;

    [Fact]
    public void Sqlite_is_the_default_provider() =>
        Assert.Equal(typeof(SqliteVectorStore), StoreType(Register()));

    [Fact]
    public void Provider_name_is_case_insensitive() =>
        Assert.Equal(typeof(SqliteVectorStore), StoreType(Register(("VectorStore:Provider", "sqlite"))));

    [Fact]
    public void Unknown_provider_fails_at_startup_and_lists_the_valid_ones()
    {
        var ex = Assert.Throws<InvalidOperationException>(() => Register(("VectorStore:Provider", "Qdrant")));
        Assert.Contains("'Qdrant'", ex.Message);
        Assert.Contains("Sqlite, Postgres", ex.Message);
    }

    [Fact]
    public void Numeric_provider_value_is_rejected() =>
        Assert.Throws<InvalidOperationException>(() => Register(("VectorStore:Provider", "7")));

    [Fact]
    public void Postgres_without_a_connection_string_fails_at_startup()
    {
        var ex = Assert.Throws<InvalidOperationException>(() => Register(("VectorStore:Provider", "Postgres")));
        Assert.Contains("VectorStore:Postgres:ConnectionString", ex.Message);
    }

    [Fact]
    public void Postgres_provider_registers_the_pgvector_store_with_shared_dimensions()
    {
        var services = Register(
            ("VectorStore:Provider", "Postgres"),
            ("VectorStore:Dimensions", "8"),
            ("VectorStore:Postgres:ConnectionString", "Host=localhost;Database=docrag"),
            ("VectorStore:Postgres:HnswEfSearch", "100"));

        Assert.Equal(typeof(PgVectorStore), StoreType(services));
        var options = services.BuildServiceProvider().GetRequiredService<IOptions<PgVectorStoreOptions>>().Value;
        Assert.Equal(8, options.Dimensions);
        Assert.Equal("Host=localhost;Database=docrag", options.ConnectionString);
        Assert.Equal(100, options.HnswEfSearch);
        Assert.Equal(16, options.HnswM);
    }

    [Theory]
    [InlineData("error E1234: disk full", new[] { "error", "E1234", "disk", "full" })]
    [InlineData("  \"quoted\" OR (NEAR) * ", new[] { "quoted", "OR", "NEAR" })]
    [InlineData("Köszeg 1897", new[] { "Köszeg", "1897" })]
    [InlineData("?!", new string[0])]
    public void Keyword_terms_are_runs_of_letters_and_digits(string text, string[] expected) =>
        Assert.Equal(expected, KeywordQuery.Terms(text));

    [Fact]
    public void Sqlite_fts_query_quotes_every_term() =>
        Assert.Equal("\"a\" OR \"b\"", SqliteVectorStore.BuildFtsQuery("a, b"));
}

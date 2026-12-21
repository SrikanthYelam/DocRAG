using DocRAG.Core;
using DocRAG.Infrastructure.Postgres;
using Microsoft.Extensions.Options;
using Npgsql;
using Pgvector;
using Xunit.Abstractions;

namespace DocRAG.Tests;

/// <summary>
/// Runs the shared store contract, plus HNSW checks, against a real PostgreSQL with pgvector. Skipped unless the
/// DOCRAG_TEST_POSTGRES environment variable holds a connection string. Each test gets its own schema, dropped afterwards.
/// </summary>
public sealed class PgVectorStoreTests(ITestOutputHelper output) : VectorStoreContractTests, IDisposable
{
    private static readonly string? ConnectionString = Environment.GetEnvironmentVariable("DOCRAG_TEST_POSTGRES");

    private readonly string _schema = "docrag_test_" + Guid.NewGuid().ToString("N");
    private PgVectorStore? _store;

    protected override IVectorStore Store => _store ??= Create(Dims);

    private PgVectorStore Create(int dimensions, Action<PgVectorStoreOptions>? configure = null)
    {
        Skip.If(string.IsNullOrWhiteSpace(ConnectionString), "Set DOCRAG_TEST_POSTGRES to run the pgvector tests.");

        // The extension lives in public (dropping the test schema must not drop it); the table goes in the test schema.
        using (var conn = new NpgsqlConnection(ConnectionString))
        {
            conn.Open();
            using var cmd = new NpgsqlCommand($"CREATE EXTENSION IF NOT EXISTS vector; CREATE SCHEMA {_schema};", conn);
            cmd.ExecuteNonQuery();
        }

        var options = new PgVectorStoreOptions
        {
            ConnectionString = new NpgsqlConnectionStringBuilder(ConnectionString) { SearchPath = $"{_schema},public" }.ConnectionString,
            Dimensions = dimensions,
        };
        configure?.Invoke(options);
        return new PgVectorStore(Options.Create(options));
    }

    /// <summary>
    /// HNSW is approximate: its top 10 must contain at least 95% of the exact top 10, which come from the same table
    /// with index scans turned off. Uniform random vectors are HNSW's worst case (no clusters, unlike real embeddings):
    /// with pgvector's own defaults (m 16 / ef_construction 64) they reach ~93% recall at ef_search 40 and ~100% at
    /// 100, so this test pins those build settings and ef_search 100. It checks the index path and the per-query
    /// ef_search; how the defaults behave on real embeddings is measured by the evaluation, not here.
    /// </summary>
    [SkippableFact]
    public async Task Hnsw_top_10_recalls_at_least_95_percent_of_exact_search()
    {
        const int dims = 64, count = 3000, queries = 50, k = 10;
        _store = Create(dims, o => { o.HnswM = 16; o.HnswEfConstruction = 64; o.HnswEfSearch = 100; });
        var random = new Random(42);
        var chunks = Enumerable.Range(0, count)
            .Select(i => Chunk($"c{i}", $"chunk {i}", RandomVector(random, dims)))
            .ToList();
        await _store.UpsertAsync(chunks);

        await using var dataSource = PgDataSource();
        await using (var analyze = dataSource.CreateCommand("ANALYZE docrag_chunks;"))
            await analyze.ExecuteNonQueryAsync();

        var queryVector = RandomVector(random, dims);
        Assert.Contains("ix_docrag_chunks_embedding", await ExplainAsync(dataSource, queryVector, k));

        var found = 0;
        for (var q = 0; q < queries; q++)
        {
            var query = q == 0 ? queryVector : RandomVector(random, dims);
            var approximate = (await _store.SearchAsync(query, k)).Select(r => r.Chunk.Id);
            var exact = await ExactTopKAsync(dataSource, query, k);
            found += exact.Intersect(approximate).Count();
        }

        var recall = (double)found / (queries * k);
        output.WriteLine($"HNSW recall@{k} over {queries} queries, {count} vectors of {dims} dims: {recall:P1}");
        Assert.True(recall >= 0.95, $"Recall {recall:P1} is below 95%.");
    }

    private NpgsqlDataSource PgDataSource()
    {
        var builder = new NpgsqlDataSourceBuilder(
            new NpgsqlConnectionStringBuilder(ConnectionString) { SearchPath = $"{_schema},public" }.ConnectionString);
        builder.UseVector();
        return builder.Build();
    }

    private static async Task<string> ExplainAsync(NpgsqlDataSource dataSource, float[] query, int k)
    {
        await using var cmd = dataSource.CreateCommand(
            "EXPLAIN SELECT id FROM docrag_chunks ORDER BY embedding <=> $1 LIMIT $2;");
        cmd.Parameters.AddWithValue(new Vector(query));
        cmd.Parameters.AddWithValue(k);
        var plan = new List<string>();
        await using var r = await cmd.ExecuteReaderAsync();
        while (await r.ReadAsync()) plan.Add(r.GetString(0));
        return string.Join('\n', plan);
    }

    private static async Task<List<string>> ExactTopKAsync(NpgsqlDataSource dataSource, float[] query, int k)
    {
        await using var conn = await dataSource.OpenConnectionAsync();
        await using var tx = await conn.BeginTransactionAsync();
        await using (var off = new NpgsqlCommand("SET LOCAL enable_indexscan = off;", conn, tx))
            await off.ExecuteNonQueryAsync();
        await using var cmd = new NpgsqlCommand(
            "SELECT id FROM docrag_chunks ORDER BY embedding <=> $1 LIMIT $2;", conn, tx);
        cmd.Parameters.AddWithValue(new Vector(query));
        cmd.Parameters.AddWithValue(k);
        var ids = new List<string>();
        await using (var r = await cmd.ExecuteReaderAsync())
            while (await r.ReadAsync()) ids.Add(r.GetString(0));
        await tx.CommitAsync();
        return ids;
    }

    private static float[] RandomVector(Random random, int dims) =>
        Enumerable.Range(0, dims).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();

    public void Dispose()
    {
        if (_store is null) return;
        _store.Dispose();
        using var conn = new NpgsqlConnection(ConnectionString);
        conn.Open();
        using var cmd = new NpgsqlCommand($"DROP SCHEMA IF EXISTS {_schema} CASCADE;", conn);
        cmd.ExecuteNonQuery();
    }
}

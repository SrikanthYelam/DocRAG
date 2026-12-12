using System.Text.Json;
using DocRAG.Core;
using Microsoft.Extensions.Options;
using Npgsql;
using Pgvector;

namespace DocRAG.Infrastructure.Postgres;

/// <summary>
/// PostgreSQL store: one <c>docrag_chunks</c> table holding content, metadata, a pgvector embedding with an HNSW
/// cosine index (approximate nearest neighbours) and a generated <c>tsvector</c> with a GIN index for keyword search.
/// </summary>
public sealed class PgVectorStore : IVectorStore, IDisposable
{
    private const int UpsertBatchSize = 200;

    private readonly PgVectorStoreOptions _options;
    private readonly NpgsqlDataSource _dataSource;
    private readonly SemaphoreSlim _initLock = new(1, 1);
    private volatile bool _initialized;

    public PgVectorStore(IOptions<PgVectorStoreOptions> options)
    {
        _options = options.Value;
        var builder = new NpgsqlDataSourceBuilder(_options.ConnectionString);
        builder.UseVector();
        _dataSource = builder.Build();
    }

    public async Task UpsertAsync(IReadOnlyList<DocumentChunk> chunks, CancellationToken ct = default)
    {
        if (chunks.Count == 0) return;
        foreach (var c in chunks)
        {
            if (c.Embedding is not { } e) throw new ArgumentException($"Chunk {c.Id} has no embedding.");
            if (e.Length != _options.Dimensions)
                throw new ArgumentException($"Chunk {c.Id} embedding has {e.Length} dimensions, expected {_options.Dimensions}.");
        }

        await using var conn = await OpenAsync(ct);
        await using var tx = await conn.BeginTransactionAsync(ct);

        foreach (var slice in chunks.Chunk(UpsertBatchSize))
        {
            await using var batch = new NpgsqlBatch(conn, tx);
            foreach (var chunk in slice)
            {
                var cmd = new NpgsqlBatchCommand("""
                    INSERT INTO docrag_chunks (id, source_file, page_number, heading_path, chunk_index, token_count, text, embedding)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                    ON CONFLICT (id) DO UPDATE SET
                        source_file = EXCLUDED.source_file, page_number = EXCLUDED.page_number,
                        heading_path = EXCLUDED.heading_path, chunk_index = EXCLUDED.chunk_index,
                        token_count = EXCLUDED.token_count, text = EXCLUDED.text, embedding = EXCLUDED.embedding;
                    """);
                cmd.Parameters.AddWithValue(chunk.Id);
                cmd.Parameters.AddWithValue(chunk.Metadata.SourceFile);
                cmd.Parameters.AddWithValue((object?)chunk.Metadata.PageNumber ?? DBNull.Value);
                cmd.Parameters.AddWithValue(JsonSerializer.Serialize(chunk.Metadata.HeadingPath));
                cmd.Parameters.AddWithValue(chunk.ChunkIndex);
                cmd.Parameters.AddWithValue(chunk.TokenCount);
                cmd.Parameters.AddWithValue(chunk.Text);
                cmd.Parameters.AddWithValue(new Vector(chunk.Embedding!.Value));
                batch.BatchCommands.Add(cmd);
            }
            await batch.ExecuteNonQueryAsync(ct);
        }

        await tx.CommitAsync(ct);
    }

    public async Task<IReadOnlyList<RetrievedChunk>> SearchAsync(
        ReadOnlyMemory<float> query, int topK, CancellationToken ct = default)
    {
        if (query.Length != _options.Dimensions)
            throw new ArgumentException($"Query has {query.Length} dimensions, expected {_options.Dimensions}.");

        await using var conn = await OpenAsync(ct);
        // ef_search below K would return fewer than K rows, so raise it per query. set_config(..., true) is
        // transaction-local, hence the explicit transaction.
        await using var tx = await conn.BeginTransactionAsync(ct);
        await using (var set = new NpgsqlCommand("SELECT set_config('hnsw.ef_search', $1, true);", conn, tx))
        {
            set.Parameters.AddWithValue(Math.Max(_options.HnswEfSearch, topK).ToString());
            await set.ExecuteNonQueryAsync(ct);
        }

        // <=> is cosine distance = 1 - cosine similarity.
        await using var cmd = new NpgsqlCommand($"""
            SELECT {ChunkColumns}, 1 - (embedding <=> $1)
            FROM docrag_chunks
            ORDER BY embedding <=> $1
            LIMIT $2;
            """, conn, tx);
        cmd.Parameters.AddWithValue(new Vector(query));
        cmd.Parameters.AddWithValue(topK);
        var results = await ReadAsync(cmd, RetrievalSource.Vector, ct);
        await tx.CommitAsync(ct);
        return results;
    }

    public async Task<IReadOnlyList<RetrievedChunk>> KeywordSearchAsync(
        string query, int topK, CancellationToken ct = default)
    {
        // Terms are letters and digits only, so they cannot carry tsquery operators; OR them together.
        var terms = KeywordQuery.Terms(query);
        if (terms.Count == 0) return [];

        await using var conn = await OpenAsync(ct);
        await using var cmd = new NpgsqlCommand($"""
            SELECT {ChunkColumns}, ts_rank_cd(fts, q)
            FROM docrag_chunks, to_tsquery('simple', $1) q
            WHERE fts @@ q
            ORDER BY ts_rank_cd(fts, q) DESC, pk
            LIMIT $2;
            """, conn);
        cmd.Parameters.AddWithValue(string.Join(" | ", terms));
        cmd.Parameters.AddWithValue(topK);
        return await ReadAsync(cmd, RetrievalSource.Keyword, ct);
    }

    public async Task DeleteBySourceAsync(string sourceFile, CancellationToken ct = default)
    {
        await using var conn = await OpenAsync(ct);
        await using var cmd = new NpgsqlCommand("DELETE FROM docrag_chunks WHERE source_file = $1;", conn)
        {
            Parameters = { new() { Value = sourceFile } },
        };
        await cmd.ExecuteNonQueryAsync(ct);
    }

    public void Dispose()
    {
        _dataSource.Dispose();
        _initLock.Dispose();
    }

    private const string ChunkColumns = "id, source_file, page_number, heading_path, chunk_index, token_count, text";

    private static async Task<IReadOnlyList<RetrievedChunk>> ReadAsync(
        NpgsqlCommand cmd, RetrievalSource source, CancellationToken ct)
    {
        var results = new List<RetrievedChunk>();
        await using var r = await cmd.ExecuteReaderAsync(ct);
        while (await r.ReadAsync(ct))
        {
            var headings = JsonSerializer.Deserialize<string[]>(r.GetString(3)) ?? [];
            var meta = new ChunkMetadata(r.GetString(1), r.IsDBNull(2) ? null : r.GetInt32(2), headings);
            var chunk = new DocumentChunk(r.GetString(0), r.GetString(6), r.GetInt32(5), r.GetInt32(4), meta);
            var score = Convert.ToDouble(r.GetValue(7));
            results.Add(new RetrievedChunk(chunk, score, source,
                source == RetrievalSource.Vector ? score : null));
        }
        return results;
    }

    private async Task<NpgsqlConnection> OpenAsync(CancellationToken ct)
    {
        var conn = await _dataSource.OpenConnectionAsync(ct);
        try
        {
            await EnsureSchemaAsync(conn, ct);
            return conn;
        }
        catch
        {
            await conn.DisposeAsync();
            throw;
        }
    }

    private async Task EnsureSchemaAsync(NpgsqlConnection conn, CancellationToken ct)
    {
        if (_initialized) return;
        await _initLock.WaitAsync(ct);
        try
        {
            if (_initialized) return;
            await using (var ext = new NpgsqlCommand("CREATE EXTENSION IF NOT EXISTS vector;", conn))
                await ext.ExecuteNonQueryAsync(ct);
            // The vector type may have just been created; make Npgsql learn its OID.
            await conn.ReloadTypesAsync(ct);

            // 'simple' text search: lower-cased words, no stemming or stop words, like SQLite FTS5's default tokenizer.
            await using var cmd = new NpgsqlCommand($"""
                CREATE TABLE IF NOT EXISTS docrag_chunks (
                    pk bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    id text NOT NULL UNIQUE,
                    source_file text NOT NULL,
                    page_number integer,
                    heading_path text NOT NULL,
                    chunk_index integer NOT NULL,
                    token_count integer NOT NULL,
                    text text NOT NULL,
                    embedding vector({_options.Dimensions}) NOT NULL,
                    fts tsvector GENERATED ALWAYS AS (to_tsvector('simple', text || ' ' || heading_path)) STORED
                );
                CREATE INDEX IF NOT EXISTS ix_docrag_chunks_source ON docrag_chunks (source_file);
                CREATE INDEX IF NOT EXISTS ix_docrag_chunks_embedding ON docrag_chunks
                    USING hnsw (embedding vector_cosine_ops) WITH (m = {_options.HnswM}, ef_construction = {_options.HnswEfConstruction});
                CREATE INDEX IF NOT EXISTS ix_docrag_chunks_fts ON docrag_chunks USING gin (fts);
                """, conn);
            await cmd.ExecuteNonQueryAsync(ct);
            _initialized = true;
        }
        finally
        {
            _initLock.Release();
        }
    }
}

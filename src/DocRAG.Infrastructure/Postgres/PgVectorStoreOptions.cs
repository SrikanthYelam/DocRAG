namespace DocRAG.Infrastructure.Postgres;

/// <summary>
/// Settings for the pgvector store. <see cref="Dimensions"/> is bound from <c>VectorStore:Dimensions</c> (shared with
/// the SQLite store); everything else from <c>VectorStore:Postgres</c>. HNSW defaults are pgvector's own.
/// </summary>
public sealed class PgVectorStoreOptions
{
    public const string SectionName = "VectorStore:Postgres";

    /// <summary>Npgsql connection string. Required when <c>VectorStore:Provider</c> is <c>Postgres</c>.</summary>
    public string ConnectionString { get; set; } = "";

    /// <summary>Embedding size; must match the embedder (text-embedding-3-small = 1536).</summary>
    public int Dimensions { get; set; } = 1536;

    /// <summary>HNSW: max connections per node. Higher = better recall, bigger index, slower build.</summary>
    public int HnswM { get; set; } = 16;

    /// <summary>HNSW: candidate list size while building. Higher = better graph, slower build.</summary>
    public int HnswEfConstruction { get; set; } = 64;

    /// <summary>HNSW: candidate list size per query (raised to at least the requested K). Higher = better recall, slower.</summary>
    public int HnswEfSearch { get; set; } = 40;
}

namespace DocRAG.Infrastructure.Postgres;

/// <summary>
/// Settings for the pgvector store. <see cref="Dimensions"/> is bound from <c>VectorStore:Dimensions</c> (shared with
/// the SQLite store); everything else from <c>VectorStore:Postgres</c>. The HNSW defaults are denser than pgvector's own (16 / 64 / 40):
/// at 48k chunks those could not reach a small document's chunks among a large unrelated corpus, and
/// 64 / 256 / 100 matched exact search on every evaluation dataset (see the README). m and ef_construction only
/// take effect when the index is created; changing them later needs the index dropped or rebuilt.
/// </summary>
public sealed class PgVectorStoreOptions
{
    public const string SectionName = "VectorStore:Postgres";

    /// <summary>Npgsql connection string. Required when <c>VectorStore:Provider</c> is <c>Postgres</c>.</summary>
    public string ConnectionString { get; set; } = "";

    /// <summary>Embedding size; must match the embedder (text-embedding-3-small = 1536).</summary>
    public int Dimensions { get; set; } = 1536;

    /// <summary>HNSW: max connections per node. Higher = better recall, bigger index, slower build.</summary>
    public int HnswM { get; set; } = 64;

    /// <summary>HNSW: candidate list size while building. Higher = better graph, slower build.</summary>
    public int HnswEfConstruction { get; set; } = 256;

    /// <summary>HNSW: candidate list size per query (raised to at least the requested K). Higher = better recall, slower.</summary>
    public int HnswEfSearch { get; set; } = 100;
}

namespace DocRAG.Infrastructure;

/// <summary>Which <see cref="Core.IVectorStore"/> the app uses, from <c>VectorStore:Provider</c>. One store per instance.</summary>
public enum VectorStoreProvider
{
    /// <summary>SQLite file with sqlite-vec (exact cosine search) and FTS5. The default.</summary>
    Sqlite,

    /// <summary>PostgreSQL with pgvector (HNSW index) and full-text search, for large corpora.</summary>
    Postgres,
}

using DocRAG.Core;
using DocRAG.Infrastructure.Sqlite;
using Microsoft.Extensions.Options;

namespace DocRAG.Tests;

/// <summary>Runs the shared store contract against SQLite + sqlite-vec, in a temporary database file.</summary>
public sealed class SqliteVectorStoreTests : VectorStoreContractTests, IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "docrag-tests-" + Guid.NewGuid().ToString("N"));
    private readonly SqliteVectorStore _store;

    public SqliteVectorStoreTests()
    {
        _store = new SqliteVectorStore(Options.Create(new SqliteVectorStoreOptions
        {
            DatabasePath = Path.Combine(_dir, "test.db"),
            Dimensions = Dims,
        }));
    }

    protected override IVectorStore Store => _store;

    public void Dispose()
    {
        _store.Dispose();
        Microsoft.Data.Sqlite.SqliteConnection.ClearAllPools();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { /* best-effort cleanup */ }
    }
}

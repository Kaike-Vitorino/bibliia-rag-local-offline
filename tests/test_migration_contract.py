from pathlib import Path


def test_cloud_migration_enforces_vector_and_rls_contracts() -> None:
    sql = Path("supabase/migrations/202609020001_initial_cloud.sql").read_text(
        encoding="utf-8"
    ).lower()
    assert "extensions.vector(2048)" in sql
    assert "extensions.halfvec(2048)" in sql
    assert "using hnsw" in sql
    assert "alter table public.docs enable row level security" in sql
    assert "conversations_own_all" in sql
    assert "library_admin_delete" in sql
    assert "public = false" in sql

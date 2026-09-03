from __future__ import annotations

from typing import Any

from app.config import Settings
from app.db.database import Database


def create_database(settings: Settings) -> Any:
    if settings.is_cloud:
        from app.db.postgres import PostgresDatabase

        return PostgresDatabase(
            settings.database_url,
            embedding_dimensions=settings.embedding_dimensions,
        )
    return Database(settings.db_path)

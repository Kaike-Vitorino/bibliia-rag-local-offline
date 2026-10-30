from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_csv(name: str, default: str = "") -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_mode: str
    host: str
    port: int
    docs_dir: Path
    data_dir: Path
    db_path: Path
    faiss_index_path: Path
    faiss_map_path: Path
    model: str
    llm_provider: str
    llm_prefer_free: bool
    llm_free_only: bool
    llm_evidence_validation_enabled: bool
    llm_max_calls_per_question: int
    llm_timeout_seconds: int
    llm_max_fallback_models: int
    ollama_base_url: str
    opencode_zen_api_key: str
    zen_base_url: str
    zen_catalog_ttl_seconds: int
    zen_model_priority: list[str]
    temperature: float
    num_ctx: int
    topk: int
    lexical_topn: int
    vector_topn: int
    chunk_size: int
    chunk_overlap: int
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int
    embedding_document_instruction: str
    embedding_query_instruction: str
    embedding_model_path: str
    embedding_batch_size: int
    openrouter_api_key: str
    openrouter_base_url: str
    openrouter_paid_embedding_fallback: str
    openrouter_paid_embedding_budget_usd: float
    cache_ttl_seconds: int
    cache_max_items: int
    cors_origins: list[str]
    query_planner_enabled: bool
    query_planner_model: str
    query_planner_timeout: int
    upload_max_mb: int
    database_url: str
    supabase_url: str
    supabase_publishable_key: str
    supabase_secret_key: str
    supabase_storage_bucket: str
    auth_required: bool
    rate_limit_questions_per_minute: int
    rate_limit_questions_per_day: int
    rate_limit_uploads_per_day: int

    @property
    def is_cloud(self) -> bool:
        return self.app_mode == "cloud"

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(os.getenv("APP_ROOT", Path.cwd())).resolve()
        is_vercel_runtime = bool(
            os.getenv("VERCEL")
            or os.getenv("VERCEL_ENV")
            or str(root).replace("\\", "/").startswith("/var/task")
        )
        default_mode = "cloud" if is_vercel_runtime else "local"
        app_mode = os.getenv("APP_MODE", default_mode).strip().lower()
        if app_mode not in {"local", "cloud"}:
            raise ValueError("APP_MODE must be 'local' or 'cloud'.")

        runtime_root = (
            Path(os.getenv("CLOUD_RUNTIME_DIR", "/tmp/biblioai"))
            if app_mode == "cloud"
            else root
        )
        if app_mode == "cloud":
            # DATA_DIR/DOCS_DIR may exist in a developer .env, but Vercel's only
            # writable filesystem is /tmp.
            data_dir = (runtime_root / "data").resolve()
            docs_dir = (runtime_root / "docs").resolve()
        else:
            data_dir = Path(os.getenv("DATA_DIR", root / "data")).resolve()
            docs_dir = Path(os.getenv("DOCS_DIR", root / "docs")).resolve()
        data_dir.mkdir(parents=True, exist_ok=True)
        docs_dir.mkdir(parents=True, exist_ok=True)

        default_llm_provider = "zen" if app_mode == "cloud" else "ollama"
        default_embedding_provider = "openrouter" if app_mode == "cloud" else "ollama"
        if app_mode == "cloud":
            embedding_model = os.getenv(
                "EMBEDDING_MODEL", os.getenv("EMBED_MODEL", "nvidia/nemotron-3-embed-1b:free")
            )
        else:
            embedding_model = os.getenv(
                "EMBED_MODEL", os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
            )

        cors_origins = _env_csv(
            "CORS_ORIGINS",
            "http://127.0.0.1:5173,http://localhost:5173",
        )
        vercel_url = os.getenv("VERCEL_URL", "").strip()
        if vercel_url:
            vercel_origin = vercel_url if vercel_url.startswith("http") else f"https://{vercel_url}"
            if vercel_origin not in cors_origins:
                cors_origins.append(vercel_origin)

        settings = cls(
            app_name=os.getenv("APP_NAME", "Local RAG"),
            app_mode=app_mode,
            host=os.getenv("BACKEND_HOST", os.getenv("HOST", "0.0.0.0")),
            port=_env_int("BACKEND_PORT", _env_int("PORT", 8000)),
            docs_dir=docs_dir,
            data_dir=data_dir,
            db_path=Path(
                str(data_dir / "rag.db")
                if app_mode == "cloud"
                else os.getenv("DB_PATH", str(data_dir / "rag.db"))
            ).resolve(),
            faiss_index_path=Path(
                str(data_dir / "chunks.faiss")
                if app_mode == "cloud"
                else os.getenv("FAISS_INDEX_PATH", str(data_dir / "chunks.faiss"))
            ).resolve(),
            faiss_map_path=Path(
                str(data_dir / "chunks_map.json")
                if app_mode == "cloud"
                else os.getenv("FAISS_MAP_PATH", str(data_dir / "chunks_map.json"))
            ).resolve(),
            model=os.getenv("MODEL", "qwen3:8b"),
            llm_provider=os.getenv("LLM_PROVIDER", default_llm_provider).strip().lower(),
            llm_prefer_free=_env_bool("LLM_PREFER_FREE", True),
            llm_free_only=_env_bool("LLM_FREE_ONLY", True),
            llm_evidence_validation_enabled=_env_bool("LLM_EVIDENCE_VALIDATION_ENABLED", False),
            llm_max_calls_per_question=max(1, min(2, _env_int("LLM_MAX_CALLS_PER_QUESTION", 2))),
            llm_timeout_seconds=max(
                10,
                _env_int("LLM_TIMEOUT_SECONDS", 25 if app_mode == "cloud" else 120),
            ),
            llm_max_fallback_models=max(
                1,
                min(
                    4,
                    _env_int(
                        "LLM_MAX_FALLBACK_MODELS", 2 if app_mode == "cloud" else 4
                    ),
                ),
            ),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
            opencode_zen_api_key=os.getenv("OPENCODE_ZEN_API_KEY", "").strip(),
            zen_base_url=os.getenv("OPENCODE_ZEN_BASE_URL", "https://opencode.ai/zen/v1").rstrip("/"),
            zen_catalog_ttl_seconds=max(60, _env_int("ZEN_CATALOG_TTL_SECONDS", 3600)),
            zen_model_priority=_env_csv(
                "ZEN_MODEL_PRIORITY",
                "deepseek-v4-flash-free,nemotron-3-ultra-free,nemotron-3.5-lightning-free,mimo-v2.5-free,ling-3.0-flash-fin-free,laguna-s-2.1-free,big-pickle",
            ),
            temperature=_env_float("TEMPERATURE", 0.1),
            num_ctx=_env_int("NUM_CTX", 8192),
            topk=_env_int("FINAL_CHUNKS", _env_int("TOPK", 12)),
            lexical_topn=_env_int("LEXICAL_TOPN", 40),
            vector_topn=_env_int("VECTOR_TOPN", 40),
            chunk_size=_env_int("CHUNK_SIZE", 1000),
            chunk_overlap=_env_int("OVERLAP", _env_int("CHUNK_OVERLAP", 120)),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", default_embedding_provider).lower(),
            embedding_model=embedding_model,
            embedding_dimensions=max(1, _env_int("EMBEDDING_DIMENSIONS", 2048 if app_mode == "cloud" else 768)),
            embedding_document_instruction=os.getenv("EMBEDDING_DOCUMENT_INSTRUCTION", "passage").strip(),
            embedding_query_instruction=os.getenv("EMBEDDING_QUERY_INSTRUCTION", "query").strip(),
            embedding_model_path=os.getenv("EMBEDDING_MODEL_PATH", ""),
            embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", 32),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
            openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/"),
            openrouter_paid_embedding_fallback=os.getenv(
                "OPENROUTER_PAID_EMBEDDING_FALLBACK", "qwen/qwen3-embedding-8b"
            ).strip(),
            openrouter_paid_embedding_budget_usd=max(
                0.0, _env_float("OPENROUTER_PAID_EMBEDDING_BUDGET_USD", 1.0)
            ),
            cache_ttl_seconds=_env_int("CACHE_TTL_SECONDS", 900),
            cache_max_items=_env_int("CACHE_MAX_ITEMS", 512),
            cors_origins=cors_origins,
            query_planner_enabled=_env_bool("QUERY_PLANNER_ENABLED", app_mode == "local"),
            query_planner_model=os.getenv("QUERY_PLANNER_MODEL", os.getenv("MODEL", "qwen3:8b")),
            query_planner_timeout=_env_int("QUERY_PLANNER_TIMEOUT", 20),
            upload_max_mb=_env_int("UPLOAD_MAX_MB", 50),
            database_url=os.getenv("DATABASE_URL", "").strip(),
            supabase_url=os.getenv("SUPABASE_URL", "").rstrip("/"),
            supabase_publishable_key=os.getenv(
                "SUPABASE_PUBLISHABLE_KEY", os.getenv("SUPABASE_ANON_KEY", "")
            ).strip(),
            supabase_secret_key=os.getenv(
                "SUPABASE_SECRET_KEY", os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
            ).strip(),
            supabase_storage_bucket=os.getenv("SUPABASE_STORAGE_BUCKET", "library").strip(),
            auth_required=_env_bool("AUTH_REQUIRED", app_mode == "cloud"),
            rate_limit_questions_per_minute=max(1, _env_int("RATE_LIMIT_QUESTIONS_PER_MINUTE", 10)),
            rate_limit_questions_per_day=max(1, _env_int("RATE_LIMIT_QUESTIONS_PER_DAY", 200)),
            rate_limit_uploads_per_day=max(1, _env_int("RATE_LIMIT_UPLOADS_PER_DAY", 20)),
        )

        settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        settings.faiss_index_path.parent.mkdir(parents=True, exist_ok=True)
        settings.faiss_map_path.parent.mkdir(parents=True, exist_ok=True)
        return settings


settings = Settings.from_env()

from __future__ import annotations

import json
import logging
import os
import socket
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.db.factory import create_database
from app.models.schemas import (
    ChatCreateRequest,
    ChatHistoryMessage,
    ChatItem,
    ChatMessagesResponse,
    ChatRenameRequest,
    ChatRequest,
    ChatsResponse,
    DocItem,
    DocsResponse,
    DocUpdateRequest,
    DirectUploadRequest,
    DirectUploadCompleteRequest,
    DirectUploadResponse,
    HighlightResponse,
    IngestRequest,
    IngestResponse,
    IngestStatusResponse,
    PageTextResponse,
    UploadResponse,
)
from app.providers.llm import create_llm_provider
from app.services.auth import AuthService, UserContext
from app.services.cancellation import GenerationCancelled, GenerationManager
from app.services.text_utils import repair_mojibake_value
from app.services.chat import ChatService
from app.services.embedding import EmbeddingService
from app.services.highlights import HighlightService
from app.services.ingestion import IngestionService
from app.services.llm import LLMService
from app.services.query_planner import QueryPlanner
from app.services.retrieval import RetrievalService
from app.services.storage import SupabaseStorage
from app.services.upload import UploadService, UploadValidationError
from app.services.direct_upload import DirectUploadService
from app.services.validation import ResponseValidator
from app.services.vector_store import create_vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


def _detect_lan_ip() -> str | None:
    if settings.is_cloud:
        return None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip if ip and not ip.startswith("127.") else None
    except Exception:
        return None


app = FastAPI(
    title=settings.app_name,
    version="0.2.0",
    docs_url="/api-docs",
    redoc_url="/api-redoc",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = create_database(settings)
embedding_service = EmbeddingService(settings)
db.configure_embedding_profile(embedding_service.profile)
vector_store = create_vector_store(settings, db, embedding_service.profile.id)
llm_provider = create_llm_provider(settings)
query_planner = QueryPlanner(settings, provider=llm_provider)
retrieval_service = RetrievalService(
    db, settings, embedding_service, vector_store, query_planner=query_planner
)
storage = SupabaseStorage(settings) if settings.is_cloud else None
ingestion_service = IngestionService(
    db, settings, embedding_service, vector_store, storage=storage
)
llm_service = LLMService(settings, provider=llm_provider)
validator = ResponseValidator()
chat_service = ChatService(db, retrieval_service, llm_service, validator)
highlight_service = HighlightService(db)
upload_service = UploadService(settings, ingestion_service, storage=storage)
direct_upload_service = DirectUploadService(settings, db, storage) if storage else None
auth_service = AuthService(settings, db)
generation_manager = GenerationManager(db)


def current_user(authorization: str | None = Header(default=None)) -> UserContext:
    return auth_service.authenticate(authorization)


def current_admin(user: UserContext = Depends(current_user)) -> UserContext:
    return auth_service.require_admin(user)


def _check_rate_limit(user: UserContext, action: str) -> None:
    if not settings.is_cloud:
        return
    per_minute = settings.rate_limit_questions_per_minute if action == "question" else None
    per_day = (
        settings.rate_limit_questions_per_day
        if action == "question"
        else settings.rate_limit_uploads_per_day
    )
    allowed, window = db.check_rate_limit(
        user.id, action, per_minute=per_minute, per_day=per_day
    )
    if not allowed:
        retry_after = "60" if window == "minute" else "3600"
        raise HTTPException(
            status_code=429,
            detail="Limite temporario atingido. Tente novamente mais tarde.",
            headers={"Retry-After": retry_after},
        )


def _owns_chat(chat_id: str, user: UserContext) -> dict[str, Any]:
    row = db.fetchone(
        "SELECT id, title, user_id, created_at, updated_at FROM conversations WHERE id = ?",
        [chat_id],
    )
    if row is None or str(row["user_id"]) != user.id:
        raise HTTPException(status_code=404, detail="Chat nao encontrado.")
    return dict(row)


def _record_last_llm_usage(user_id: str, previous: Any) -> None:
    if not settings.is_cloud:
        return
    result = llm_provider.last_result
    if result is None or result is previous:
        return
    usage = result.usage or {}
    db.record_usage(
        provider=result.provider,
        model=result.model,
        operation="chat",
        input_units=int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        output_units=int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        estimated_cost_usd=0.0,
        user_id=user_id,
        metadata={"fallback_count": result.fallback_count, "free_only": True},
    )


def _chat_fallback(
    conversation_id: str, question: str, mode: str = "search"
) -> dict[str, Any]:
    fallback = validator.minimal_not_found()
    return {
        "conversation_id": conversation_id,
        "question": question,
        "mode": mode,
        "searched_terms": [],
        "all_references": [],
        "not_found": fallback["not_found"],
        "message": "nao encontrado nos documentos",
        "answer": fallback["answer"],
        "synopsis": fallback["synopsis"],
        "key_points": fallback["key_points"],
        "suggested_qa": fallback["suggested_qa"],
        "claims": fallback["claims"],
        "sources": fallback["sources"],
    }


@app.on_event("startup")
def startup_event() -> None:
    if settings.is_cloud:
        return
    if not vector_store.load():
        logger.info("No persisted FAISS index found. Rebuilding from SQLite embeddings.")
        vector_store.rebuild_from_db(db)


def _basic_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "mode": settings.app_mode,
        "pid": os.getpid(),
        "build_hash": os.getenv("APP_BUILD_HASH", ""),
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
        "lan_url": (
            f"http://{_detect_lan_ip()}:{settings.port}" if _detect_lan_ip() else ""
        ),
    }


@app.get("/health")
@app.get("/api/health")
def health() -> dict[str, Any]:
    return _basic_health()


@app.get("/api/health/admin")
def admin_health(_: UserContext = Depends(current_admin)) -> dict[str, Any]:
    counts = db.fetchone(
        """
        SELECT
          (SELECT count(*) FROM docs) AS docs,
          (SELECT count(*) FROM chunks) AS chunks,
          (SELECT count(*) FROM embeddings) AS embeddings
        """
    )
    return {
        **_basic_health(),
        "database": db.health(),
        "storage": storage.health() if storage else {"ok": True, "backend": "filesystem"},
        "llm": llm_service.health(),
        "embedding": embedding_service.health(),
        "embedding_profile": {
            "id": embedding_service.profile.id,
            "model": embedding_service.profile.model,
            "dimensions": embedding_service.profile.dimensions,
        },
        "counts": dict(counts) if counts else {},
    }


@app.get("/api/auth/config")
def auth_config() -> dict[str, Any]:
    return {
        "required": settings.auth_required,
        "supabase_url": settings.supabase_url if settings.is_cloud else "",
        "publishable_key": settings.supabase_publishable_key if settings.is_cloud else "",
        "email_suffix": "@biblioai.local",
        "signup_enabled": False,
        "upload_mode": "direct" if settings.is_cloud else "multipart",
        "upload_max_bytes": max(1, settings.upload_max_mb) * 1024 * 1024,
    }


@app.post("/ingest", response_model=IngestResponse)
def ingest(
    request: IngestRequest | None = None,
    _: UserContext = Depends(current_admin),
) -> IngestResponse:
    if settings.is_cloud:
        raise HTTPException(
            status_code=409,
            detail="No cloud, envie o documento por /upload para criar um job retomavel.",
        )
    job_id = ingestion_service.start_ingest(request.docs_path if request else None)
    return IngestResponse(job_id=job_id, status="queued")


@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    user: UserContext = Depends(current_user),
) -> UploadResponse:
    _check_rate_limit(user, "upload")
    try:
        result = await upload_service.save_and_trigger_ingest(file, user_id=user.id)
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:
        logger.exception("Unhandled upload failure")
        raise HTTPException(status_code=500, detail="Falha ao processar upload.") from exc
    return UploadResponse(
        ok=True,
        saved_as=result.saved_as,
        docs_dir=result.docs_dir,
        triggered_ingest=result.triggered_ingest,
        job_id=result.job_id,
    )


@app.post("/upload/prepare", response_model=DirectUploadResponse)
def prepare_direct_upload(
    request: DirectUploadRequest,
    user: UserContext = Depends(current_user),
) -> DirectUploadResponse:
    if direct_upload_service is None:
        raise HTTPException(status_code=409, detail="Use /upload no modo local.")
    _check_rate_limit(user, "upload")
    try:
        return DirectUploadResponse(**direct_upload_service.prepare(
            user.id, request.file_name, request.content_type, request.size_bytes
        ))
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:
        logger.exception("Failed to prepare direct upload")
        raise HTTPException(status_code=502, detail="Falha ao preparar upload no storage.") from exc


@app.post("/upload/complete", response_model=UploadResponse)
def complete_direct_upload(
    request: DirectUploadCompleteRequest,
    user: UserContext = Depends(current_user),
) -> UploadResponse:
    if direct_upload_service is None:
        raise HTTPException(status_code=409, detail="Use /upload no modo local.")
    try:
        return UploadResponse(**direct_upload_service.complete(user.id, request.upload_token))
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:
        logger.exception("Failed to complete direct upload")
        raise HTTPException(status_code=502, detail="Falha ao confirmar arquivo no storage.") from exc


@app.get("/ingest/status", response_model=IngestStatusResponse)
def ingest_status_latest(
    job_id: str | None = None,
    _: UserContext = Depends(current_user),
) -> IngestStatusResponse:
    status = (
        ingestion_service.get_job_status(job_id)
        if job_id
        else ingestion_service.get_latest_job_status()
    )
    if status is None:
        raise HTTPException(status_code=404, detail="Ingest job not found.")
    return IngestStatusResponse(**status)


@app.get("/ingest/{job_id}", response_model=IngestStatusResponse)
def ingest_status(
    job_id: str, _: UserContext = Depends(current_user)
) -> IngestStatusResponse:
    status = ingestion_service.get_job_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Ingest job not found.")
    return IngestStatusResponse(**status)


@app.post("/ingest/{job_id}/continue", response_model=IngestStatusResponse)
def continue_ingest(
    job_id: str, user: UserContext = Depends(current_user)
) -> IngestStatusResponse:
    if not settings.is_cloud:
        raise HTTPException(status_code=409, detail="O modo local processa jobs em background.")
    row = db.fetchone("SELECT requested_by FROM ingest_jobs WHERE id = ?", [job_id])
    if row is None or (not user.is_admin and str(row["requested_by"]) != user.id):
        raise HTTPException(status_code=404, detail="Ingest job not found.")
    try:
        return IngestStatusResponse(**ingestion_service.continue_storage_ingest(job_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Ingest job not found.") from exc


@app.post("/ingest/{job_id}/retry", response_model=IngestStatusResponse)
def retry_ingest(
    job_id: str, user: UserContext = Depends(current_user)
) -> IngestStatusResponse:
    if not settings.is_cloud:
        raise HTTPException(status_code=409, detail="O modo local gerencia retries no processo.")
    row = db.fetchone("SELECT requested_by FROM ingest_jobs WHERE id = ?", [job_id])
    if row is None or (not user.is_admin and str(row["requested_by"]) != user.id):
        raise HTTPException(status_code=404, detail="Ingest job not found.")
    try:
        return IngestStatusResponse(**ingestion_service.retry_storage_ingest(job_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Ingest job not found.") from exc


def _run_chat_request(
    request: ChatRequest,
    *,
    stream: bool,
    user: UserContext,
    persist_user_message: bool = True,
    check_rate_limit: bool = True,
):
    if check_rate_limit:
        _check_rate_limit(user, "question")
    if request.conversation_id:
        _owns_chat(request.conversation_id, user)
    generation_id = request.generation_id or f"gen_{uuid.uuid4().hex}"
    try:
        cancellation_token = (
            generation_manager.start(generation_id, request.conversation_id, user.id)
            if request.conversation_id
            else None
        )
    except GenerationCancelled as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    previous = llm_provider.last_result
    if stream:
        def event_stream() -> Generator[str, None, None]:
            try:
                yield from chat_service.answer_stream(
                    request.question,
                    request.conversation_id,
                    user_id=user.id,
                    mode=request.mode,
                    generation_id=generation_id,
                    user_message_id=request.message_id,
                    persist_user_message=persist_user_message,
                    cancellation_token=cancellation_token,
                )
                _record_last_llm_usage(user.id, previous)
            except GenerationCancelled:
                yield json.dumps(
                    {"type": "cancelled", "generation_id": generation_id}
                ) + "\n"
            finally:
                if cancellation_token is not None:
                    generation_manager.finish(cancellation_token)

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")
    try:
        result = chat_service.answer(
            request.question,
            request.conversation_id,
            user_id=user.id,
            mode=request.mode,
            generation_id=generation_id,
            user_message_id=request.message_id,
            persist_user_message=persist_user_message,
            cancellation_token=cancellation_token,
        )
        _record_last_llm_usage(user.id, previous)
        return result
    except GenerationCancelled as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception:
        logger.exception("Unhandled chat failure")
        return _chat_fallback(
            request.conversation_id or "", request.question, request.mode
        )
    finally:
        if cancellation_token is not None:
            generation_manager.finish(cancellation_token)


@app.post("/chat", response_model=None)
def chat(
    request: ChatRequest,
    stream: bool = Query(False),
    user: UserContext = Depends(current_user),
):
    return _run_chat_request(request, stream=stream, user=user)


@app.get("/chats", response_model=ChatsResponse)
def list_chats(user: UserContext = Depends(current_user)) -> ChatsResponse:
    rows = db.fetchall(
        """
        SELECT id, title, created_at, updated_at FROM conversations
        WHERE user_id = ?
        ORDER BY COALESCE(updated_at, created_at) DESC, created_at DESC
        """,
        [user.id],
    )
    return ChatsResponse(
        chats=[
            ChatItem(
                id=str(row["id"]),
                title=str(row["title"] or "Novo chat"),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"] or row["created_at"]),
            )
            for row in rows
        ]
    )


@app.post("/chats", response_model=ChatItem)
def create_chat(
    request: ChatCreateRequest | None = None,
    user: UserContext = Depends(current_user),
) -> ChatItem:
    chat_id = f"conv_{uuid.uuid4().hex}"
    title = ((request.title if request else None) or "Novo chat").strip() or "Novo chat"
    db.execute(
        "INSERT INTO conversations(id, user_id, title, updated_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP)",
        [chat_id, user.id, title[:120]],
    )
    row = _owns_chat(chat_id, user)
    return ChatItem(
        id=str(row["id"]), title=str(row["title"]),
        created_at=str(row["created_at"]), updated_at=str(row["updated_at"]),
    )


@app.patch("/chats/{chat_id}", response_model=ChatItem)
def rename_chat(
    chat_id: str,
    request: ChatRenameRequest,
    user: UserContext = Depends(current_user),
) -> ChatItem:
    _owns_chat(chat_id, user)
    title = request.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="Titulo nao pode ser vazio.")
    db.execute(
        "UPDATE conversations SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
        [title[:120], chat_id],
    )
    row = _owns_chat(chat_id, user)
    return ChatItem(
        id=str(row["id"]), title=str(row["title"]),
        created_at=str(row["created_at"]), updated_at=str(row["updated_at"]),
    )


@app.delete("/chats/{chat_id}")
def delete_chat(
    chat_id: str, user: UserContext = Depends(current_user)
) -> dict[str, bool]:
    _owns_chat(chat_id, user)
    db.execute("DELETE FROM conversations WHERE id = ?", [chat_id])
    return {"ok": True}


@app.get("/chats/{chat_id}/messages", response_model=ChatMessagesResponse)
def get_chat_messages(
    chat_id: str, user: UserContext = Depends(current_user)
) -> ChatMessagesResponse:
    _owns_chat(chat_id, user)
    order_sql = "created_at ASC, id ASC" if settings.is_cloud else "rowid ASC"
    rows = db.fetchall(
        f"""
        SELECT id, role, content_json, created_at FROM messages
        WHERE conversation_id = ? ORDER BY {order_sql}
        """,
        [chat_id],
    )
    messages: list[ChatHistoryMessage] = []
    for row in rows:
        try:
            content = json.loads(row["content_json"] or "{}")
            content = repair_mojibake_value(content) if isinstance(content, dict) else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            content = {}
        messages.append(
            ChatHistoryMessage(
                id=str(row["id"]), role=str(row["role"]), content=content,
                created_at=str(row["created_at"]),
            )
        )
    return ChatMessagesResponse(chat_id=chat_id, messages=messages)


@app.post("/chats/{chat_id}/messages", response_model=None)
def post_chat_message(
    chat_id: str,
    request: ChatRequest,
    stream: bool = Query(False),
    user: UserContext = Depends(current_user),
):
    _owns_chat(chat_id, user)
    forwarded = ChatRequest(
        question=request.question,
        conversation_id=chat_id,
        mode=request.mode,
        generation_id=request.generation_id,
        message_id=request.message_id,
    )
    return _run_chat_request(forwarded, stream=stream, user=user)


@app.post("/chats/{chat_id}/generations/{generation_id}/cancel")
def cancel_chat_generation(
    chat_id: str,
    generation_id: str,
    user: UserContext = Depends(current_user),
) -> dict[str, bool]:
    _owns_chat(chat_id, user)
    active_here = generation_manager.cancel(generation_id, chat_id, user.id)
    chat_service.remove_generation_response(chat_id, generation_id)
    return {"ok": True, "active_here": active_here}


@app.post("/chats/{chat_id}/messages/{message_id}/regenerate", response_model=None)
def regenerate_chat_message(
    chat_id: str,
    message_id: str,
    request: ChatRequest,
    stream: bool = Query(False),
    user: UserContext = Depends(current_user),
):
    _owns_chat(chat_id, user)
    # Validate quota before mutating/truncating the stored conversation.
    _check_rate_limit(user, "question")
    generation_manager.cancel_chat(chat_id, user.id)
    generation_id = request.generation_id or f"gen_{uuid.uuid4().hex}"
    try:
        chat_service.edit_user_message_and_truncate(
            chat_id,
            message_id,
            request.question,
            request.mode,
            generation_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Mensagem nao encontrada.") from exc
    forwarded = ChatRequest(
        question=request.question,
        conversation_id=chat_id,
        mode=request.mode,
        generation_id=generation_id,
        message_id=message_id,
    )
    return _run_chat_request(
        forwarded,
        stream=stream,
        user=user,
        persist_user_message=False,
        check_rate_limit=False,
    )


@app.get("/docs", response_model=DocsResponse)
def list_docs(_: UserContext = Depends(current_user)) -> DocsResponse:
    rows = db.fetchall(
        "SELECT id, file_path, file_name, sha256, page_count, is_enabled FROM docs ORDER BY file_name"
    )
    return DocsResponse(
        docs=[
            DocItem(
                id=str(row["id"]), file_path=str(row["file_path"]),
                file_name=str(row["file_name"]), sha256=str(row["sha256"]),
                page_count=int(row["page_count"]), is_enabled=bool(row["is_enabled"]),
            )
            for row in rows
        ]
    )


@app.patch("/docs/{doc_id}", response_model=DocItem)
def update_doc(
    doc_id: str,
    request: DocUpdateRequest,
    _: UserContext = Depends(current_admin),
) -> DocItem:
    if db.fetchone("SELECT id FROM docs WHERE id = ?", [doc_id]) is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    db.execute(
        "UPDATE docs SET is_enabled = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
        [request.is_enabled if settings.is_cloud else int(request.is_enabled), doc_id],
    )
    row = db.fetchone(
        "SELECT id, file_path, file_name, sha256, page_count, is_enabled FROM docs WHERE id = ?",
        [doc_id],
    )
    if row is None:
        raise HTTPException(status_code=500, detail="Failed to update document.")
    return DocItem(**dict(row))


@app.delete("/docs/{doc_id}")
def delete_doc(
    doc_id: str, _: UserContext = Depends(current_admin)
) -> dict[str, bool]:
    row = db.fetchone("SELECT id, file_path FROM docs WHERE id = ?", [doc_id])
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    with db.transaction() as cursor:
        if not settings.is_cloud:
            cursor.execute("DELETE FROM chunks_fts WHERE doc_id = ?", [doc_id])
        cursor.execute("DELETE FROM docs WHERE id = ?", [doc_id])
    if settings.is_cloud and storage:
        try:
            storage.remove(str(row["file_path"]))
        except Exception:
            logger.warning("Database row deleted but Storage cleanup failed for %s", row["file_path"])
    else:
        try:
            Path(str(row["file_path"])).unlink(missing_ok=True)
        except OSError:
            logger.warning("Failed to remove local file %s", row["file_path"])
        vector_store.rebuild_from_db(db)
    return {"ok": True}


@app.get("/docs/{doc_id}/pdf", response_model=None)
def get_doc_pdf(doc_id: str, _: UserContext = Depends(current_user)):
    row = db.fetchone("SELECT file_path, file_name FROM docs WHERE id = ?", [doc_id])
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if Path(str(row["file_name"])).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Document is not a PDF.")
    if settings.is_cloud and storage:
        return RedirectResponse(storage.create_signed_url(str(row["file_path"]), 300))
    path = Path(str(row["file_path"])).resolve()
    if not path.exists():
        raise HTTPException(status_code=404, detail="PDF file not found on disk.")
    return FileResponse(path=path, filename=str(row["file_name"]), media_type="application/pdf")


@app.get("/docs/{doc_id}/page/{page_number}/text", response_model=PageTextResponse)
def get_page_text(
    doc_id: str,
    page_number: int,
    _: UserContext = Depends(current_user),
) -> PageTextResponse:
    row = db.fetchone(
        "SELECT text FROM pages WHERE doc_id = ? AND page_number = ?",
        [doc_id, page_number],
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Page not found.")
    return PageTextResponse(doc_id=doc_id, page_number=page_number, text=str(row["text"]))


@app.get("/highlights/{source_id}", response_model=HighlightResponse)
def get_highlight(
    source_id: str,
    snippet: str | None = None,
    _: UserContext = Depends(current_user),
) -> HighlightResponse:
    result = highlight_service.get_highlight(source_id, preferred_snippet=snippet)
    if result is None:
        raise HTTPException(status_code=404, detail="Source not found.")
    return HighlightResponse(**result)


frontend_dist_dir = Path(__file__).resolve().parents[1] / "frontend" / "dist"
frontend_index_file = frontend_dist_dir / "index.html"


@app.get("/", response_model=None)
def frontend_root():
    if frontend_index_file.exists():
        return FileResponse(str(frontend_index_file))
    return {"status": "ok", "message": "Frontend build not found."}


app.mount(
    "/",
    StaticFiles(directory=str(frontend_dist_dir), html=True, check_dir=False),
    name="frontend",
)

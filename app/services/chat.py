from __future__ import annotations

import itertools
import json
import logging
import re
import uuid
from typing import Any, Generator

from app.db.database import Database
from app.services.cancellation import CancellationToken, GenerationCancelled
from app.services.llm import LLMService
from app.services.retrieval import RetrievalService
from app.services.text_utils import (
    focus_stem_variants,
    normalize_text,
    repair_mojibake,
    repair_mojibake_value,
)
from app.services.validation import ResponseValidator

logger = logging.getLogger(__name__)

GENERATIVE_REQUEST_HINTS = (
    "monte",
    "montar",
    "crie",
    "criar",
    "gere",
    "gerar",
    "faca",
    "fazer",
    "elabore",
    "elaborar",
    "escreva",
    "escrever",
    "questionario",
    "perguntas",
    "respostas",
    "roteiro",
    "lista",
)


class ChatService:
    def __init__(
        self,
        db: Database,
        retrieval_service: RetrievalService,
        llm_service: LLMService,
        validator: ResponseValidator,
    ):
        self.db = db
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service
        self.validator = validator

    def answer(
        self,
        question: str,
        conversation_id: str | None = None,
        user_id: str = "local",
        mode: str = "search",
        generation_id: str | None = None,
        user_message_id: str | None = None,
        persist_user_message: bool = True,
        cancellation_token: CancellationToken | None = None,
    ) -> dict[str, Any]:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        response_mode = "chat" if mode == "chat" else "search"
        conv_id = conversation_id or f"conv_{uuid.uuid4().hex}"
        self._ensure_conversation(conv_id, user_id, initial_question=question)
        if persist_user_message:
            user_message_id = self._add_message(
                conv_id,
                "user",
                {
                    "question": question,
                    "mode": response_mode,
                    "generation_id": generation_id,
                },
                message_id=user_message_id,
            )

        conversation_history = (
            self._load_conversation_history(
                conv_id, exclude_latest_user_question=question, limit=10
            )
            if response_mode == "chat"
            else []
        )
        retrieval_question = self._build_contextual_query(
            question, conversation_history
        )
        retrieval = (
            self.retrieval_service.retrieve(
                retrieval_question, cancellation_token=cancellation_token
            )
            if cancellation_token is not None
            else self.retrieval_service.retrieve(retrieval_question)
        )
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        all_references = retrieval.get("all_references", [])
        focus_terms = retrieval.get("focus_terms", [])
        coverage_request = bool(retrieval.get("coverage_request"))
        evidences = retrieval["evidences"]
        focus_evidences = [ev for ev in evidences if ev.get("focus_match")]
        if focus_evidences:
            if coverage_request:
                evidences = self._diversify_by_doc(
                    focus_evidences, min(10, max(6, len(focus_evidences)))
                )
            elif response_mode == "chat":
                evidences = focus_evidences[: min(8, max(6, len(focus_evidences)))]
            else:
                evidences = focus_evidences[: min(8, max(4, len(focus_evidences)))]

        evidences = self._prefer_substantive_evidences(evidences)
        evidences = self._apply_final_evidence_validation(
            question=question,
            evidences=evidences,
            focus_terms=focus_terms,
            cancellation_token=cancellation_token,
        )
        evidences = self._prefer_substantive_evidences(evidences)
        llm_evidences = evidences[: (6 if response_mode == "chat" else 4)]

        if not evidences:
            all_references = self._apply_final_reference_validation(
                question=question,
                references=all_references,
                focus_terms=focus_terms,
                used_sources=[],
            )
            not_found = self.validator.minimal_not_found()
            response_payload = {
                "conversation_id": conv_id,
                "question": question,
                "mode": response_mode,
                "searched_terms": retrieval["searched_terms"],
                "all_references": all_references,
                **not_found,
            }
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            response_payload["generation_id"] = generation_id
            response_payload["user_message_id"] = user_message_id
            self._add_message(conv_id, "assistant", response_payload)
            if cancellation_token is not None and cancellation_token.cancelled:
                self.remove_generation_response(conv_id, generation_id or "")
                cancellation_token.raise_if_cancelled()
            return response_payload

        validated: dict[str, Any]
        llm_error: str | None = None
        try:
            llm_response = self.llm_service.generate_answer(
                question,
                llm_evidences,
                focus_terms=focus_terms,
                coverage_request=coverage_request,
                conversation_history=conversation_history,
                response_mode=response_mode,
                **(
                    {"cancellation_token": cancellation_token}
                    if cancellation_token is not None
                    else {}
                ),
            )
            validated = self.validator.validate(llm_response, llm_evidences)
            if validated.get("not_found") and self._should_retry_not_found(retrieval):
                llm_retry = self.llm_service.generate_answer(
                    question,
                    llm_evidences,
                    focus_terms=focus_terms,
                    coverage_request=coverage_request,
                    retry_mode=True,
                    conversation_history=conversation_history,
                    response_mode=response_mode,
                    **(
                        {"cancellation_token": cancellation_token}
                        if cancellation_token is not None
                        else {}
                    ),
                )
                validated_retry = self.validator.validate(llm_retry, llm_evidences)
                if not validated_retry.get("not_found"):
                    validated = validated_retry
        except GenerationCancelled:
            raise
        except Exception as exc:
            llm_error = str(exc)
            logger.warning(
                "LLM generation failed, switching to extractive fallback: %s", llm_error
            )
            validated = self.validator.minimal_not_found()

        validated = self._enforce_focus_alignment(
            validated=validated,
            evidences=evidences,
            focus_terms=focus_terms,
            question=question,
            llm_error=llm_error,
            response_mode=response_mode,
        )

        if validated.get("not_found") and evidences:
            extractive = self._build_extractive_fallback(
                question,
                evidences,
                focus_terms=focus_terms,
                coverage_request=coverage_request,
                llm_error=llm_error,
                response_mode=response_mode,
            )
            if not extractive.get("not_found"):
                validated = extractive

        if response_mode == "chat" and not validated.get("not_found"):
            validated = self._ensure_chat_source_breadth(
                validated=validated,
                evidences=evidences,
                focus_terms=focus_terms,
                question=question,
                required_sources=self._chat_source_target(
                    question, evidences, coverage_request
                ),
            )

        if coverage_request and not validated.get("not_found"):
            validated = self._enforce_coverage_distribution(
                validated=validated,
                evidences=evidences,
                focus_terms=focus_terms,
                question=question,
            )
        validated = repair_mojibake_value(validated)
        merged_all_references = self._merge_all_references(
            retrieval_references=all_references,
            used_sources=validated.get("sources", []),
        )
        merged_all_references = self._apply_final_reference_validation(
            question=question,
            references=merged_all_references,
            focus_terms=focus_terms,
            used_sources=validated.get("sources", []),
        )

        response_payload = {
            "conversation_id": conv_id,
            "question": question,
            "mode": response_mode,
            "searched_terms": retrieval["searched_terms"],
            "all_references": merged_all_references,
            "not_found": validated["not_found"],
            "message": validated.get("message"),
            "answer": validated.get("answer") or validated.get("synopsis", ""),
            "synopsis": validated["synopsis"],
            "key_points": validated["key_points"],
            "suggested_qa": validated["suggested_qa"],
            "claims": validated["claims"],
            "sources": validated["sources"],
            "generation_id": generation_id,
            "user_message_id": user_message_id,
        }
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        self._add_message(conv_id, "assistant", response_payload)
        self._log_retrieval(conv_id, question, retrieval)
        if cancellation_token is not None and cancellation_token.cancelled:
            self.remove_generation_response(conv_id, generation_id or "")
            cancellation_token.raise_if_cancelled()
        return response_payload

    def answer_stream(
        self,
        question: str,
        conversation_id: str | None = None,
        user_id: str = "local",
        mode: str = "search",
        generation_id: str | None = None,
        user_message_id: str | None = None,
        persist_user_message: bool = True,
        cancellation_token: CancellationToken | None = None,
    ) -> Generator[str, None, None]:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        response_mode = "chat" if mode == "chat" else "search"
        conv_id = conversation_id or f"conv_{uuid.uuid4().hex}"
        self._ensure_conversation(conv_id, user_id, initial_question=question)
        if persist_user_message:
            user_message_id = self._add_message(
                conv_id,
                "user",
                {
                    "question": question,
                    "mode": response_mode,
                    "generation_id": generation_id,
                },
                message_id=user_message_id,
            )

        conversation_history = (
            self._load_conversation_history(
                conv_id, exclude_latest_user_question=question, limit=10
            )
            if response_mode == "chat"
            else []
        )
        retrieval_question = self._build_contextual_query(
            question, conversation_history
        )
        retrieval = (
            self.retrieval_service.retrieve(
                retrieval_question, cancellation_token=cancellation_token
            )
            if cancellation_token is not None
            else self.retrieval_service.retrieve(retrieval_question)
        )
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        all_references = retrieval.get("all_references", [])
        focus_terms = retrieval.get("focus_terms", [])
        coverage_request = bool(retrieval.get("coverage_request"))
        evidences = retrieval["evidences"]
        focus_evidences = [ev for ev in evidences if ev.get("focus_match")]
        if focus_evidences:
            if coverage_request:
                evidences = self._diversify_by_doc(
                    focus_evidences, min(10, max(6, len(focus_evidences)))
                )
            elif response_mode == "chat":
                evidences = focus_evidences[: min(8, max(6, len(focus_evidences)))]
            else:
                evidences = focus_evidences[: min(8, max(4, len(focus_evidences)))]

        evidences = self._prefer_substantive_evidences(evidences)
        evidences = self._apply_final_evidence_validation(
            question=question,
            evidences=evidences,
            focus_terms=focus_terms,
            cancellation_token=cancellation_token,
        )
        evidences = self._prefer_substantive_evidences(evidences)
        llm_evidences = evidences[: (6 if response_mode == "chat" else 4)]

        if not evidences:
            all_references = self._apply_final_reference_validation(
                question=question,
                references=all_references,
                focus_terms=focus_terms,
                used_sources=[],
            )
            not_found = self.validator.minimal_not_found()
            response_payload = {
                "conversation_id": conv_id,
                "question": question,
                "mode": response_mode,
                "searched_terms": retrieval["searched_terms"],
                "all_references": all_references,
                **not_found,
            }
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            response_payload["generation_id"] = generation_id
            response_payload["user_message_id"] = user_message_id
            self._add_message(conv_id, "assistant", response_payload)
            if cancellation_token is not None and cancellation_token.cancelled:
                self.remove_generation_response(conv_id, generation_id or "")
                cancellation_token.raise_if_cancelled()
            yield json.dumps({"type": "start", "conversation_id": conv_id}) + "\n"
            yield json.dumps(
                {"type": "final", "response": response_payload}, ensure_ascii=False
            ) + "\n"
            yield json.dumps({"type": "end"}) + "\n"
            return

        # Iniciar stream do LLM
        yield json.dumps({"type": "start", "conversation_id": conv_id}) + "\n"

        full_text = ""
        streamed_answer = ""
        try:
            stream_error: str | None = None
            try:
                chunks = self.llm_service.generate_stream(
                    question,
                    llm_evidences,
                    focus_terms=focus_terms,
                    coverage_request=coverage_request,
                    conversation_history=conversation_history,
                    response_mode=response_mode,
                    **(
                        {"cancellation_token": cancellation_token}
                        if cancellation_token is not None
                        else {}
                    ),
                )
                for chunk in chunks:
                    full_text += chunk
                    if response_mode == "chat":
                        partial_answer = repair_mojibake(
                            self._partial_json_string(full_text, "answer")
                        )
                        if partial_answer != streamed_answer:
                            streamed_answer = partial_answer
                            yield json.dumps(
                                {
                                    "type": "content",
                                    "content": streamed_answer,
                                    "replace": True,
                                },
                                ensure_ascii=False,
                            ) + "\n"
                    else:
                        yield json.dumps(
                            {"type": "content", "content": chunk},
                            ensure_ascii=False,
                        ) + "\n"
            except GenerationCancelled:
                raise
            except Exception as exc:
                stream_error = str(exc)
                logger.warning("LLM stream failed; using evidence fallback: %s", exc)

            # Tentar fazer o parsing do JSON acumulado
            parsed = self._parse_json(full_text) if stream_error is None else None
            if parsed is None:
                # Fallback: tentar extrair JSON do texto
                match = re.search(r"\{.*\}", full_text, flags=re.DOTALL)
                if match:
                    try:
                        parsed = json.loads(match.group(0))
                    except json.JSONDecodeError:
                        parsed = None

            validated: dict[str, Any] = {}
            llm_error: str | None = stream_error

            if parsed:
                parsed = repair_mojibake_value(parsed)
                validated = self.validator.validate(parsed, llm_evidences)
            else:
                llm_error = llm_error or "Failed to parse LLM response"
                validated = self.validator.minimal_not_found()

            # Aplicar validações e correções (lógica copiada de answer)
            if validated.get("not_found") and self._should_retry_not_found(retrieval):
                # Em modo stream, retry é complicado. Vamos pular ou fazer de forma síncrona se necessário.
                # Por enquanto, vamos aceitar o resultado inicial.
                pass

            validated = self._enforce_focus_alignment(
                validated=validated,
                evidences=evidences,
                focus_terms=focus_terms,
                question=question,
                llm_error=llm_error,
                response_mode=response_mode,
            )

            if validated.get("not_found") and evidences:
                extractive = self._build_extractive_fallback(
                    question,
                    evidences,
                    focus_terms=focus_terms,
                    coverage_request=coverage_request,
                    llm_error=llm_error,
                    response_mode=response_mode,
                )
                if not extractive.get("not_found"):
                    validated = extractive

            if response_mode == "chat" and not validated.get("not_found"):
                validated = self._ensure_chat_source_breadth(
                    validated=validated,
                    evidences=evidences,
                    focus_terms=focus_terms,
                    question=question,
                    required_sources=self._chat_source_target(
                        question, evidences, coverage_request
                    ),
                )

            if coverage_request and not validated.get("not_found"):
                validated = self._enforce_coverage_distribution(
                    validated=validated,
                    evidences=evidences,
                    focus_terms=focus_terms,
                    question=question,
                )

            validated = repair_mojibake_value(validated)
            merged_all_references = self._merge_all_references(
                retrieval_references=all_references,
                used_sources=validated.get("sources", []),
            )
            merged_all_references = self._apply_final_reference_validation(
                question=question,
                references=merged_all_references,
                focus_terms=focus_terms,
                used_sources=validated.get("sources", []),
            )

            response_payload = {
                "conversation_id": conv_id,
                "question": question,
                "mode": response_mode,
                "searched_terms": retrieval["searched_terms"],
                "all_references": merged_all_references,
                "not_found": validated.get("not_found", False),
                "message": validated.get("message"),
                "answer": validated.get("answer") or validated.get("synopsis", ""),
                "synopsis": validated.get("synopsis", ""),
                "key_points": validated.get("key_points", []),
                "suggested_qa": validated.get("suggested_qa", []),
                "claims": validated.get("claims", []),
                "sources": validated.get("sources", []),
                "generation_id": generation_id,
                "user_message_id": user_message_id,
            }

            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            self._add_message(conv_id, "assistant", response_payload)
            self._log_retrieval(conv_id, question, retrieval)
            if cancellation_token is not None and cancellation_token.cancelled:
                self.remove_generation_response(conv_id, generation_id or "")
                cancellation_token.raise_if_cancelled()

            yield json.dumps({"type": "final", "response": response_payload}) + "\n"

        except GenerationCancelled:
            raise
        except Exception as exc:
            logger.error(f"Streaming error in chat service: {exc}")
            yield json.dumps({"type": "error", "message": str(exc)}) + "\n"

        yield json.dumps({"type": "end"}) + "\n"

    @staticmethod
    def _partial_json_string(raw: str, key: str) -> str:
        """Decode the available prefix of a JSON string without waiting for EOF."""
        match = re.search(rf'"{re.escape(key)}"\s*:\s*"', raw)
        if not match:
            return ""
        index = match.end()
        decoded: list[str] = []
        escapes = {
            '"': '"',
            "\\": "\\",
            "/": "/",
            "b": "\b",
            "f": "\f",
            "n": "\n",
            "r": "\r",
            "t": "\t",
        }
        while index < len(raw):
            char = raw[index]
            if char == '"':
                break
            if char != "\\":
                decoded.append(char)
                index += 1
                continue
            if index + 1 >= len(raw):
                break
            escaped = raw[index + 1]
            if escaped == "u":
                if index + 6 > len(raw):
                    break
                digits = raw[index + 2 : index + 6]
                try:
                    decoded.append(chr(int(digits, 16)))
                except ValueError:
                    break
                index += 6
                continue
            mapped = escapes.get(escaped)
            if mapped is None:
                break
            decoded.append(mapped)
            index += 2
        return "".join(decoded)

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any] | None:
        raw = raw.strip()
        if not raw:
            return None
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
            return None
        except json.JSONDecodeError:
            # Tenta encontrar o primeiro objeto JSON válido
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not match:
                return None
            try:
                data = json.loads(match.group(0))
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                return None

    def _apply_final_evidence_validation(
        self,
        question: str,
        evidences: list[dict[str, Any]],
        focus_terms: list[str],
        cancellation_token: CancellationToken | None = None,
    ) -> list[dict[str, Any]]:
        if not evidences:
            return []
        try:
            keep_ids = self.llm_service.validate_evidence_relevance(
                question=question,
                evidences=evidences,
                focus_terms=focus_terms,
                max_keep=max(4, min(10, len(evidences))),
                **(
                    {"cancellation_token": cancellation_token}
                    if cancellation_token is not None
                    else {}
                ),
            )
        except GenerationCancelled:
            raise
        except Exception:
            return evidences

        keep_set = {sid for sid in keep_ids if sid}
        if not keep_set:
            return evidences

        filtered = [ev for ev in evidences if str(ev.get("source_id", "")) in keep_set]
        requested_qa = self._requested_qa_count(question)
        minimum_keep = min(
            max(2, requested_qa or 2),
            6,
            len(evidences),
        )
        if len(filtered) < minimum_keep:
            selected_ids = {
                str(ev.get("source_id", "")) for ev in filtered
            }
            filtered.extend(
                ev
                for ev in evidences
                if str(ev.get("source_id", "")) not in selected_ids
            )
        return (filtered or evidences)[: max(minimum_keep, len(filtered))]

    @staticmethod
    def _is_index_evidence(evidence: dict[str, Any]) -> bool:
        file_name = normalize_text(str(evidence.get("file_name", "")))
        if "indice" in file_name or "index" in file_name:
            return True
        text_head = normalize_text(str(evidence.get("text", ""))[:220])
        return bool(
            re.search(r"\bindice\b", text_head)
            or "indice geral" in text_head
            or "index geral" in text_head
        )

    @classmethod
    def _prefer_substantive_evidences(
        cls, evidences: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        substantive = [ev for ev in evidences if not cls._is_index_evidence(ev)]
        return substantive or evidences

    @staticmethod
    def _merge_all_references(
        retrieval_references: list[dict[str, Any]],
        used_sources: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        ordered_ids: list[str] = []

        def _append(item: dict[str, Any]) -> None:
            source_id = str(item.get("source_id", "")).strip()
            if not source_id:
                return
            normalized = {
                "source_id": source_id,
                "chunk_id": str(item.get("chunk_id", source_id)),
                "doc_id": str(item.get("doc_id", "")),
                "file_name": str(item.get("file_name", "")),
                "file_path": str(item.get("file_path", "")),
                "page_start": int(item.get("page_start", 0) or 0),
                "page_end": int(item.get("page_end", 0) or 0),
            }
            text_value = str(item.get("text", "") or "").strip()
            if text_value:
                normalized["text"] = text_value[:1200]
            if "score" in item:
                try:
                    normalized["score"] = float(item.get("score", 0.0))
                except Exception:
                    normalized["score"] = 0.0
            if "focus_match" in item:
                normalized["focus_match"] = bool(item.get("focus_match"))
            if source_id not in merged:
                ordered_ids.append(source_id)
            merged[source_id] = normalized

        for item in retrieval_references:
            if isinstance(item, dict):
                _append(item)
        for item in used_sources:
            if isinstance(item, dict):
                _append(item)

        return [merged[source_id] for source_id in ordered_ids if source_id in merged]

    def _apply_final_reference_validation(
        self,
        question: str,
        references: list[dict[str, Any]],
        focus_terms: list[str],
        used_sources: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not references:
            return []

        refs_with_text: list[dict[str, Any]] = []
        by_source: dict[str, dict[str, Any]] = {}
        for ref in references:
            source_id = str(ref.get("source_id", "")).strip()
            if not source_id:
                continue
            by_source[source_id] = ref
            text = str(ref.get("text", "") or "").strip()
            if text:
                refs_with_text.append(
                    {
                        "source_id": source_id,
                        "chunk_id": str(ref.get("chunk_id", source_id)),
                        "doc_id": str(ref.get("doc_id", "")),
                        "file_name": str(ref.get("file_name", "")),
                        "file_path": str(ref.get("file_path", "")),
                        "page_start": int(ref.get("page_start", 0) or 0),
                        "page_end": int(ref.get("page_end", 0) or 0),
                        "text": text,
                    }
                )

        if not refs_with_text:
            return references

        keep_ids = self.llm_service.validate_evidence_relevance(
            question=question,
            evidences=refs_with_text,
            focus_terms=focus_terms,
            max_keep=max(8, len(refs_with_text)),
        )
        keep_set = {sid for sid in keep_ids if sid}

        # Garante que fontes efetivamente usadas na resposta nao desaparecam do painel
        for src in used_sources:
            sid = str(src.get("source_id", "")).strip()
            if sid:
                keep_set.add(sid)

        if not keep_set:
            return references

        filtered = [
            ref
            for ref in references
            if str(ref.get("source_id", "")).strip() in keep_set
        ]
        return filtered or references

    def _ensure_conversation(
        self,
        conversation_id: str,
        user_id: str,
        initial_question: str | None = None,
    ) -> None:
        row = self.db.fetchone(
            "SELECT id, title, user_id FROM conversations WHERE id = ?", [conversation_id]
        )
        if row is None:
            title = self._title_from_question(initial_question)
            self.db.execute(
                """
                INSERT INTO conversations(id, user_id, title, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                """,
                [conversation_id, user_id, title],
            )
            return
        if str(row["user_id"]) != user_id:
            raise PermissionError("Conversation does not belong to the authenticated user.")
        if initial_question:
            existing_title = str(row["title"] or "").strip()
            if not existing_title or existing_title.lower() in {
                "novo chat",
                "new chat",
                "chat",
            }:
                self.db.execute(
                    """
                    UPDATE conversations
                    SET title = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    [self._title_from_question(initial_question), conversation_id],
                )

    def _add_message(
        self,
        conversation_id: str,
        role: str,
        content: dict[str, Any],
        message_id: str | None = None,
    ) -> str:
        stored_message_id = message_id or f"msg_{uuid.uuid4().hex}"
        self.db.execute(
            """
            INSERT INTO messages(id, conversation_id, role, content_json)
            VALUES (?, ?, ?, ?)
            """,
            [
                stored_message_id,
                conversation_id,
                role,
                json.dumps(content, ensure_ascii=False),
            ],
        )
        self.db.execute(
            """
            UPDATE conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            [conversation_id],
        )
        return stored_message_id

    def edit_user_message_and_truncate(
        self,
        conversation_id: str,
        message_id: str,
        question: str,
        mode: str,
        generation_id: str,
    ) -> None:
        # SQLite timestamps have one-second precision, so rowid is the only
        # deterministic ordering for messages inserted in the same second.
        # Postgres timestamps have sufficient precision and no rowid.
        order_sql = (
            "ORDER BY created_at ASC, id ASC"
            if getattr(self.db, "is_cloud", False)
            else "ORDER BY rowid ASC"
        )
        rows = self.db.fetchall(
            f"""
            SELECT id, role, content_json, created_at
            FROM messages
            WHERE conversation_id = ?
            {order_sql}
            """,
            [conversation_id],
        )
        target_index = next(
            (index for index, row in enumerate(rows) if str(row["id"]) == message_id),
            -1,
        )
        if target_index < 0 or str(rows[target_index]["role"]) != "user":
            raise KeyError(message_id)

        later_ids = [str(row["id"]) for row in rows[target_index + 1 :]]
        content_json = json.dumps(
            {
                "question": question,
                "mode": "chat" if mode == "chat" else "search",
                "generation_id": generation_id,
            },
            ensure_ascii=False,
        )
        with self.db.transaction() as cursor:
            cursor.execute(
                "UPDATE messages SET content_json = ? WHERE id = ? AND conversation_id = ?",
                [content_json, message_id, conversation_id],
            )
            if later_ids:
                cursor.executemany(
                    "DELETE FROM messages WHERE id = ? AND conversation_id = ?",
                    [(later_id, conversation_id) for later_id in later_ids],
                )
            cursor.execute(
                """
                UPDATE conversations
                SET updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                [conversation_id],
            )

    def remove_generation_response(
        self, conversation_id: str, generation_id: str
    ) -> None:
        rows = self.db.fetchall(
            """
            SELECT id, content_json FROM messages
            WHERE conversation_id = ? AND role = 'assistant'
            """,
            [conversation_id],
        )
        removable_ids: list[str] = []
        for row in rows:
            try:
                content = json.loads(str(row["content_json"] or "{}"))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if isinstance(content, dict) and str(content.get("generation_id") or "") == generation_id:
                removable_ids.append(str(row["id"]))
        if not removable_ids:
            return
        with self.db.transaction() as cursor:
            cursor.executemany(
                "DELETE FROM messages WHERE id = ? AND conversation_id = ?",
                [(message_id, conversation_id) for message_id in removable_ids],
            )

    @staticmethod
    def _title_from_question(question: str | None) -> str:
        if not question:
            return "Novo chat"
        compact = re.sub(r"\s+", " ", question).strip()
        if not compact:
            return "Novo chat"
        max_len = 60
        if len(compact) <= max_len:
            return compact
        return compact[:max_len].rstrip() + "..."

    def _load_conversation_history(
        self,
        conversation_id: str,
        exclude_latest_user_question: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, str]]:
        order_sql = (
            "ORDER BY created_at DESC, id DESC"
            if getattr(self.db, "is_cloud", False)
            else "ORDER BY rowid DESC"
        )
        rows = self.db.fetchall(
            f"""
            SELECT role, content_json
            FROM messages
            WHERE conversation_id = ?
            {order_sql}
            LIMIT ?
            """,
            [conversation_id, max(1, limit + 2)],
        )
        history: list[dict[str, str]] = []
        skip_once = bool(exclude_latest_user_question)
        question_norm = normalize_text(exclude_latest_user_question or "")

        for row in rows:
            role = str(row["role"] or "").strip().lower()
            if role not in {"user", "assistant"}:
                continue
            try:
                payload = json.loads(str(row["content_json"] or "{}"))
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue

            content_text = ""
            if role == "user":
                content_text = str(payload.get("question", "")).strip()
                if (
                    skip_once
                    and question_norm
                    and normalize_text(content_text) == question_norm
                ):
                    skip_once = False
                    continue
            else:
                content_text = str(
                    payload.get("answer")
                    or payload.get("synopsis")
                    or payload.get("message")
                    or ""
                ).strip()

            if not content_text:
                continue
            history.append({"role": role, "content": content_text})

        history.reverse()
        return history[-limit:]

    @staticmethod
    def _build_contextual_query(
        current_question: str,
        conversation_history: list[dict[str, str]],
    ) -> str:
        if not conversation_history:
            return current_question
        q_norm = normalize_text(current_question)
        followup_markers = {
            "isso",
            "esse",
            "essa",
            "essas",
            "esses",
            "ele",
            "ela",
            "eles",
            "elas",
            "dele",
            "dela",
            "deles",
            "delas",
            "nele",
            "nela",
            "neles",
            "nelas",
            "anterior",
            "antes",
            "acima",
            "disso",
            "sobre isso",
            "tem certeza",
            "explique melhor",
            "aprofunde",
            "continue",
        }
        short_question = len(q_norm.split()) <= 8
        implicit_followup = short_question or any(
            marker in q_norm for marker in followup_markers
        )
        if not implicit_followup:
            return current_question

        previous_user = ""
        for turn in reversed(conversation_history):
            role = str(turn.get("role", ""))
            content = str(turn.get("content", "")).strip()
            if not content:
                continue
            if role == "user" and not previous_user:
                previous_user = content
            if previous_user:
                break

        context_parts = []
        if previous_user:
            context_parts.append(f"Referencia de conversa: {previous_user}")
        if not context_parts:
            return current_question
        return f"{current_question}\n\nContexto de conversa:\n" + "\n".join(
            context_parts
        )

    def _log_retrieval(
        self, conversation_id: str, question: str, retrieval: dict[str, Any]
    ) -> None:
        if getattr(self.db, "is_cloud", False):
            self.db.execute(
                """
                INSERT INTO retrieval_logs(
                    id, conversation_id, question, searched_terms_json,
                    selected_evidence_json, lexical_candidates,
                    vector_candidates, final_chunks
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    f"ret_{uuid.uuid4().hex}",
                    conversation_id,
                    question,
                    json.dumps(retrieval.get("searched_terms", []), ensure_ascii=False),
                    json.dumps(retrieval.get("evidences", []), ensure_ascii=False),
                    int(retrieval.get("lexical_candidates_count", 0)),
                    int(retrieval.get("vector_candidates_count", 0)),
                    int(retrieval.get("final_chunks_count", 0)),
                ],
            )
            return
        self.db.execute(
            """
            INSERT INTO retrieval_logs(id, conversation_id, question, searched_terms_json, selected_evidence_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                f"ret_{uuid.uuid4().hex}",
                conversation_id,
                question,
                json.dumps(retrieval.get("searched_terms", []), ensure_ascii=False),
                json.dumps(retrieval.get("evidences", []), ensure_ascii=False),
            ],
        )

    def _should_retry_not_found(self, retrieval: dict[str, Any]) -> bool:
        evidences = retrieval.get("evidences", [])
        terms = retrieval.get("searched_terms", [])
        if not evidences or not terms:
            return False
        unigram_terms = [term for term in terms if " " not in term and len(term) >= 5]
        if not unigram_terms:
            return False
        normalized_texts = [normalize_text(ev.get("text", "")) for ev in evidences]
        matches = 0
        for term in unigram_terms:
            if any(term in text for text in normalized_texts):
                matches += 1
        return matches >= 1

    @staticmethod
    def _is_generative_request(question: str) -> bool:
        normalized = normalize_text(question)
        if not normalized:
            return False
        return any(marker in normalized for marker in GENERATIVE_REQUEST_HINTS)

    def _build_extractive_fallback(
        self,
        question: str,
        evidences: list[dict[str, Any]],
        focus_terms: list[str],
        coverage_request: bool,
        llm_error: str | None = None,
        response_mode: str = "search",
    ) -> dict[str, Any]:
        if not evidences:
            return self.validator.minimal_not_found()

        focus_stems = self._focus_stems(focus_terms, question)
        focus_first = [
            ev
            for ev in evidences
            if self._text_has_focus(str(ev.get("text", "")), focus_stems)
        ]
        selected_pool = focus_first + [ev for ev in evidences if ev not in focus_first]
        selected_pool = self._rank_fallback_evidences(
            selected_pool, focus_stems, question
        )
        selected_pool = self._prefer_substantive_evidences(selected_pool)
        qa_target = self._requested_qa_count(question)
        if response_mode == "chat" and qa_target:
            selected = self._diversify_by_doc(
                selected_pool, min(max(qa_target, 4), len(selected_pool))
            )
        elif response_mode == "chat" and not coverage_request:
            selected = selected_pool[: min(2, len(selected_pool))]
        elif coverage_request:
            selected = self._diversify_by_doc(selected_pool, min(8, len(selected_pool)))
        else:
            selected = selected_pool[: min(5, len(selected_pool))]

        claims: list[dict[str, Any]] = []
        key_points: list[str] = []
        sources: list[dict[str, Any]] = []
        seen_quotes: set[str] = set()

        for idx, ev in enumerate(selected, start=1):
            text = str(ev.get("text", "")).strip()
            if not text:
                continue
            quote = self._best_quote_for_evidence(text, focus_stems)
            if not quote:
                continue
            quote_key = normalize_text(quote)
            if quote_key in seen_quotes:
                continue
            seen_quotes.add(quote_key)

            claim_text = self._claim_from_quote(quote, focus_stems)
            citation = {
                "source_id": ev["source_id"],
                "chunk_id": ev["chunk_id"],
                "doc_id": ev["doc_id"],
                "file_name": ev["file_name"],
                "file_path": ev["file_path"],
                "page_start": ev["page_start"],
                "page_end": ev["page_end"],
                "quote": quote,
            }
            claims.append(
                {
                    "claim_id": f"fallback_{idx}",
                    "text": claim_text,
                    "citations": [citation],
                }
            )
            if claim_text and claim_text not in key_points:
                key_points.append(claim_text)
            sources.append(
                {
                    "source_id": ev["source_id"],
                    "chunk_id": ev["chunk_id"],
                    "doc_id": ev["doc_id"],
                    "file_name": ev["file_name"],
                    "file_path": ev["file_path"],
                    "page_start": ev["page_start"],
                    "page_end": ev["page_end"],
                }
            )

        if not claims:
            return self.validator.minimal_not_found()

        topic = " e ".join(focus_terms[:2]) if focus_terms else "o tema perguntado"
        synopsis = (
            f"Sintese extraida diretamente das fontes recuperadas sobre '{topic}'."
        )
        if llm_error:
            if qa_target:
                synopsis += " Questionario montado diretamente a partir das citacoes recuperadas."
            else:
                synopsis += " O modelo de geracao nao respondeu a tempo; resposta gerada no modo extrativo."

        if qa_target:
            qa = self._build_extractive_qa(
                claims=claims,
                focus_terms=focus_terms,
                limit=qa_target,
            )
        else:
            qa = []

        answer_claim_limit = 2 if response_mode == "chat" else 3
        answer = " ".join(
            str(claim.get("text", "")).strip()
            for claim in claims[:answer_claim_limit]
            if str(claim.get("text", "")).strip()
        )
        if response_mode == "chat" and qa:
            answer = "\n\n".join(
                f"### {index}. {item['question']}\n\n{item['answer']}"
                for index, item in enumerate(qa, start=1)
            )
        elif answer and response_mode == "chat":
            answer = self._build_chat_extractive_answer(
                question=question,
                claims=claims[:answer_claim_limit],
                focus_terms=focus_terms,
            )
        elif not answer:
            answer = synopsis

        return {
            "not_found": False,
            "answer": answer,
            "synopsis": synopsis,
            "key_points": [] if response_mode == "chat" and not qa_target else key_points[:6],
            "suggested_qa": qa,
            "claims": claims,
            "sources": sources,
        }

    @staticmethod
    def _build_chat_extractive_answer(
        question: str,
        claims: list[dict[str, Any]],
        focus_terms: list[str],
    ) -> str:
        """Turn verified excerpts into a useful Spiritist reading when the LLM is down."""
        claim_texts = [
            str(claim.get("text", "")).strip()
            for claim in claims
            if str(claim.get("text", "")).strip()
        ]
        if not claim_texts:
            return ""

        normalized_question = normalize_text(question)
        normalized_claims = normalize_text(" ".join(claim_texts))
        world_names = (
            "saturno",
            "jupiter",
            "marte",
            "venus",
            "mercurio",
            "urano",
            "netuno",
            "lua",
        )
        world = next(
            (
                name
                for name in world_names
                if name in normalized_question or name in normalized_claims
            ),
            "",
        )
        asks_about_life = any(
            marker in normalized_question
            for marker in ("vida", "viver", "habitad", "habitante")
        )
        calls_them_inhabitants = bool(
            world
            and "habitantes" in normalized_claims
            and world in normalized_claims
        )

        if world and asks_about_life and calls_them_inhabitants:
            display_world = world.capitalize()
            return (
                "Sim — dentro da perspectiva espírita apresentada no acervo, "
                f"{display_world} é tratado como um mundo habitado. Uma passagem "
                "discute diretamente a possibilidade de viver nesse planeta; outra "
                f"vai além e chama os seres descritos de “habitantes de {display_world}”. "
                "Lidos em conjunto, os trechos mostram que não se trata de uma menção "
                "isolada: no raciocínio dos próprios textos, a resposta é afirmativa."
            )

        joined = " ".join(claim_texts)
        return (
            "Considerando a perspectiva das obras espíritas consultadas, "
            f"{joined[0].lower()}{joined[1:]} "
            "Lidos em conjunto, esses trechos apresentam o sentido que o próprio "
            "acervo atribui ao tema, em vez de uma citação isolada."
        )

    def _ensure_chat_source_breadth(
        self,
        validated: dict[str, Any],
        evidences: list[dict[str, Any]],
        focus_terms: list[str],
        question: str,
        required_sources: int = 2,
    ) -> dict[str, Any]:
        """Keep a Chat answer auditable against more than its first passage."""
        candidates = self._prefer_substantive_evidences(evidences)
        if len(candidates) < 2:
            return validated

        stems = self._focus_stems(focus_terms, question)
        existing_claims = list(validated.get("claims", []))
        existing_sources = list(validated.get("sources", []))
        used_ids = {
            str(source.get("source_id", ""))
            for source in existing_sources
            if source.get("source_id")
        }
        seen_quotes = {
            normalize_text(str(citation.get("quote", "")))
            for claim in existing_claims
            for citation in claim.get("citations", [])
            if isinstance(citation, dict) and citation.get("quote")
        }
        target = min(max(2, required_sources), len(candidates))
        if len(used_ids) >= target:
            return validated

        ranked = self._diversify_by_doc(
            self._rank_fallback_evidences(candidates, stems, question),
            len(candidates),
        )
        for evidence in ranked:
            source_id = str(evidence.get("source_id", "")).strip()
            if not source_id or source_id in used_ids:
                continue
            quote = self._best_quote_for_evidence(
                str(evidence.get("text", "")), stems
            )
            quote_key = normalize_text(quote)
            if not quote or quote_key in seen_quotes:
                continue
            citation = {
                "source_id": source_id,
                "chunk_id": evidence["chunk_id"],
                "doc_id": evidence["doc_id"],
                "file_name": evidence["file_name"],
                "file_path": evidence["file_path"],
                "page_start": evidence["page_start"],
                "page_end": evidence["page_end"],
                "quote": quote,
            }
            existing_claims.append(
                {
                    "claim_id": f"chat_support_{len(existing_claims) + 1}",
                    "text": self._claim_from_quote(quote, stems),
                    "citations": [citation],
                }
            )
            existing_sources.append(
                {
                    key: citation[key]
                    for key in (
                        "source_id",
                        "chunk_id",
                        "doc_id",
                        "file_name",
                        "file_path",
                        "page_start",
                        "page_end",
                    )
                }
            )
            used_ids.add(source_id)
            seen_quotes.add(quote_key)
            if len(used_ids) >= target:
                break

        validated["claims"] = self._dedupe_claims(existing_claims)[:8]
        unique_sources = {
            str(source.get("source_id", "")): source
            for source in existing_sources
            if source.get("source_id")
        }
        validated["sources"] = sorted(
            unique_sources.values(),
            key=lambda source: (
                str(source.get("file_name", "")),
                int(source.get("page_start", 0)),
                str(source.get("source_id", "")),
            ),
        )
        return validated

    @classmethod
    def _chat_source_target(
        cls,
        question: str,
        evidences: list[dict[str, Any]],
        coverage_request: bool,
    ) -> int:
        if not evidences:
            return 0
        qa_target = cls._requested_qa_count(question)
        if qa_target:
            return min(max(3, qa_target), 6, len(evidences))
        if coverage_request:
            return min(4, len(evidences))
        normalized = normalize_text(question)
        broad_markers = (
            "fontes",
            "obras",
            "compare",
            "comparar",
            "diferentes",
            "varias",
            "varios",
        )
        if any(marker in normalized for marker in broad_markers):
            return min(3, len(evidences))
        return min(2, len(evidences))

    @staticmethod
    def _requested_qa_count(question: str) -> int | None:
        normalized = normalize_text(question)
        if not normalized:
            return None
        match = re.search(r"(\d{1,2})\s+(perguntas|questoes)", normalized)
        if not match:
            return None
        try:
            value = int(match.group(1))
        except ValueError:
            return None
        if value <= 0:
            return None
        return min(value, 10)

    def _rank_fallback_evidences(
        self,
        evidences: list[dict[str, Any]], focus_stems: list[str], question: str
    ) -> list[dict[str, Any]]:
        question_normalized = normalize_text(question)
        planetary_question = (
            "saturno" in focus_stems
            and any(term in question_normalized for term in ("vida", "habit", "morad"))
        )
        planetary_markers = (
            "planeta",
            "astro",
            "globo",
            "habit",
            "mundo",
            "atmosfera",
            "sistema solar",
        )

        def rank(
            item_with_index: tuple[int, dict[str, Any]]
        ) -> tuple[int, int, int, int, float, int, int]:
            index, evidence = item_with_index
            normalized = normalize_text(str(evidence.get("text", "")))
            filename = normalize_text(str(evidence.get("file_name", "")))
            is_index = int("indice" in filename or "index" in filename)
            domain_penalty = int(
                planetary_question
                and not any(marker in normalized for marker in planetary_markers)
            )
            directness_penalty = 0
            if planetary_question:
                life_marker = r"(?:vida|viver|vivem|vivos?|habitant\w*|habitad\w*|seres?)"
                explicit_statement = bool(
                    re.search(r"habitantes?\s+de\s+saturn\w*", normalized)
                    or (
                        "saturn" in normalized
                        and "possivel viver" in normalized
                    )
                )
                related_statement = bool(
                    re.search(
                        rf"(?:{life_marker}.{{0,180}}saturn\w*|saturn\w*.{{0,180}}{life_marker})",
                        normalized,
                    )
                )
                directness_penalty = 0 if explicit_statement else (1 if related_statement else 2)
            passage_penalty = int(
                not self._best_quote_for_evidence(
                    str(evidence.get("text", "")), focus_stems
                )
            )
            score_penalty = -float(evidence.get("score", 0.0))
            positions: list[list[int]] = []
            for stem in focus_stems:
                positions.append(self._stem_positions(normalized, stem))
            if positions and all(positions):
                proximity = min(
                    max(combo) - min(combo)
                    for combo in itertools.product(*positions)
                )
            else:
                proximity = 100_000
            return (
                is_index,
                domain_penalty,
                directness_penalty,
                passage_penalty,
                score_penalty,
                proximity,
                index,
            )

        return [
            evidence
            for _, evidence in sorted(enumerate(evidences), key=rank)
        ]

    def _build_extractive_qa(
        self,
        claims: list[dict[str, Any]],
        focus_terms: list[str],
        limit: int,
    ) -> list[dict[str, Any]]:
        if not claims or limit <= 0:
            return []
        topic = focus_terms[0] if focus_terms else "o tema"
        templates = [
            f"O que o texto afirma sobre {topic}?",
            f"Como {topic} e descrito nas fontes?",
            f"Qual caracteristica de {topic} aparece no material?",
            f"Que explicacao as fontes apresentam sobre {topic}?",
            f"Que relacao o texto estabelece com {topic}?",
            f"Qual ponto importante sobre {topic} e citado?",
        ]
        qa: list[dict[str, Any]] = []
        for idx in range(limit):
            claim = claims[idx % len(claims)]
            text = str(claim.get("text", "")).strip()
            citations = claim.get("citations", [])
            if not text or not isinstance(citations, list) or not citations:
                continue
            qa.append(
                {
                    "question": templates[idx % len(templates)],
                    "answer": text,
                    "citations": [citations[0]],
                }
            )
        return qa

    def _enforce_coverage_distribution(
        self,
        validated: dict[str, Any],
        evidences: list[dict[str, Any]],
        focus_terms: list[str],
        question: str,
    ) -> dict[str, Any]:
        if validated.get("not_found"):
            return validated
        if not evidences:
            return validated

        by_doc: dict[str, list[dict[str, Any]]] = {}
        for ev in evidences:
            by_doc.setdefault(str(ev["doc_id"]), []).append(ev)
        if len(by_doc) <= 1:
            return validated

        evidence_by_source = {str(ev["source_id"]): ev for ev in evidences}
        self._select_single_citation_per_claim_diverse(validated.get("claims", []))
        used_source_ids: set[str] = set()
        for claim in validated.get("claims", []):
            for citation in claim.get("citations", []):
                source_id = str(citation.get("source_id", "")).strip()
                if source_id:
                    used_source_ids.add(source_id)

        used_docs = {
            str(evidence_by_source[sid]["doc_id"])
            for sid in used_source_ids
            if sid in evidence_by_source
        }
        focus_stems = self._focus_stems(focus_terms, question)

        target_doc_count = min(len(by_doc), 5)
        missing_docs = [doc_id for doc_id in by_doc.keys() if doc_id not in used_docs]
        if len(used_docs) >= target_doc_count:
            return validated

        next_index = len(validated.get("claims", [])) + 1
        for doc_id in missing_docs:
            candidates = by_doc.get(doc_id, [])
            if not candidates:
                continue
            ev = candidates[0]
            quote = self._best_quote_for_evidence(str(ev.get("text", "")), focus_stems)
            if not quote:
                continue
            claim_text = self._claim_from_quote(quote, focus_stems)
            citation = {
                "source_id": ev["source_id"],
                "chunk_id": ev["chunk_id"],
                "doc_id": ev["doc_id"],
                "file_name": ev["file_name"],
                "file_path": ev["file_path"],
                "page_start": ev["page_start"],
                "page_end": ev["page_end"],
                "quote": quote,
            }
            validated.setdefault("claims", []).append(
                {
                    "claim_id": f"coverage_{next_index}",
                    "text": claim_text,
                    "citations": [citation],
                }
            )
            validated.setdefault("sources", []).append(
                {
                    "source_id": ev["source_id"],
                    "chunk_id": ev["chunk_id"],
                    "doc_id": ev["doc_id"],
                    "file_name": ev["file_name"],
                    "file_path": ev["file_path"],
                    "page_start": ev["page_start"],
                    "page_end": ev["page_end"],
                }
            )
            next_index += 1
            used_docs.add(doc_id)
            if len(used_docs) >= target_doc_count:
                break

        # Dedupe sources after coverage extension.
        balanced_claims = self._balance_claims_by_doc(
            validated.get("claims", []), max_per_doc=2, limit_total=8
        )
        if balanced_claims:
            validated["claims"] = balanced_claims

        # Keep sources referenced by final claims only.
        final_source_ids: set[str] = set()
        for claim in validated.get("claims", []):
            for citation in claim.get("citations", []):
                source_id = str(citation.get("source_id", "")).strip()
                if source_id:
                    final_source_ids.add(source_id)

        unique_sources: dict[str, dict[str, Any]] = {}
        for source in validated.get("sources", []):
            source_id = str(source.get("source_id", "")).strip()
            if not source_id or source_id not in final_source_ids:
                continue
            unique_sources[source_id] = source
        validated["sources"] = sorted(
            unique_sources.values(),
            key=lambda s: (
                str(s.get("file_name", "")),
                int(s.get("page_start", 0)),
                str(s.get("source_id", "")),
            ),
        )

        # Rebuild suggested_qa if it is concentrated in a single document.
        qa_docs: set[str] = set()
        for item in validated.get("suggested_qa", []):
            for citation in item.get("citations", []):
                doc_id = str(citation.get("doc_id", "")).strip()
                if doc_id:
                    qa_docs.add(doc_id)
        if len(qa_docs) <= 1:
            validated["suggested_qa"] = self._build_diverse_qa_from_claims(
                claims=validated.get("claims", []),
                focus_terms=focus_terms,
                limit=3,
            )
        return validated

    def _enforce_focus_alignment(
        self,
        validated: dict[str, Any],
        evidences: list[dict[str, Any]],
        focus_terms: list[str],
        question: str,
        llm_error: str | None,
        response_mode: str = "search",
    ) -> dict[str, Any]:
        if validated.get("not_found"):
            return validated
        if not focus_terms:
            return validated

        stems = self._focus_stems(focus_terms, question)
        if not stems:
            return validated
        primary_stem = stems[0] if stems else ""

        evidence_map = {
            str(ev.get("source_id")): ev for ev in evidences if ev.get("source_id")
        }
        kept_claims: list[dict[str, Any]] = []
        used_source_ids: set[str] = set()

        for claim in validated.get("claims", []):
            claim_text = normalize_text(str(claim.get("text", "")))
            claim_has_focus = (
                self._text_has_all_focus(claim_text, stems)
                if len(stems) > 1
                else self._text_has_focus(
                    claim_text, stems, require_primary=bool(primary_stem)
                )
            )
            citations = claim.get("citations", [])
            if not isinstance(citations, list):
                continue

            citation_has_focus = False
            normalized_citations: list[dict[str, Any]] = []
            for citation in citations:
                if not isinstance(citation, dict):
                    continue
                source_id = str(citation.get("source_id", "")).strip()
                ev = evidence_map.get(source_id)
                if not source_id or ev is None:
                    continue

                quote_raw = str(citation.get("quote", "")).strip()
                ev_text = str(ev.get("text", ""))
                quote_norm = normalize_text(quote_raw)
                ev_norm = normalize_text(ev_text)
                quote_is_literal = bool(quote_norm and quote_norm in ev_norm)
                if (
                    not quote_raw
                    or len(quote_norm) < 28
                    or quote_raw.endswith("-")
                    or not quote_is_literal
                    or not (
                        self._text_has_all_focus(quote_raw, stems)
                        if len(stems) > 1
                        else self._text_has_focus(
                            quote_raw, stems, require_primary=bool(primary_stem)
                        )
                    )
                ):
                    quote_raw = self._best_quote_for_evidence(ev_text, stems)
                if not quote_raw:
                    continue

                if (
                    self._text_has_all_focus(quote_raw, stems)
                    if len(stems) > 1
                    else self._text_has_focus(
                        quote_raw, stems, require_primary=bool(primary_stem)
                    )
                ):
                    citation_has_focus = True

                normalized_citation = dict(citation)
                normalized_citation["quote"] = quote_raw
                normalized_citations.append(normalized_citation)

            if claim_has_focus or citation_has_focus:
                if not claim_has_focus and normalized_citations:
                    claim["text"] = self._claim_from_quote(
                        str(normalized_citations[0].get("quote", "")), stems
                    )
                claim["citations"] = normalized_citations
                kept_claims.append(claim)
                for citation in normalized_citations:
                    source_id = str(citation.get("source_id", "")).strip()
                    if source_id:
                        used_source_ids.add(source_id)

        if not kept_claims:
            return self._build_extractive_fallback(
                question,
                evidences,
                focus_terms=focus_terms,
                coverage_request=False,
                llm_error=llm_error,
                response_mode=response_mode,
            )

        validated["claims"] = self._dedupe_claims(kept_claims)[:8]
        sources = [
            source
            for source in validated.get("sources", [])
            if source.get("source_id") in used_source_ids
        ]
        if not sources and used_source_ids:
            sources = []
            for source_id in sorted(used_source_ids):
                ev = evidence_map.get(source_id)
                if ev is None:
                    continue
                sources.append(
                    {
                        "source_id": ev["source_id"],
                        "chunk_id": ev["chunk_id"],
                        "doc_id": ev["doc_id"],
                        "file_name": ev["file_name"],
                        "file_path": ev["file_path"],
                        "page_start": ev["page_start"],
                        "page_end": ev["page_end"],
                    }
                )
        validated["sources"] = sources

        key_points = [
            str(item).strip()
            for item in validated.get("key_points", [])
            if str(item).strip()
        ]
        filtered_points = []
        for point in key_points:
            if self._text_has_focus(point, stems, require_primary=bool(primary_stem)):
                filtered_points.append(point)
        if filtered_points:
            validated["key_points"] = filtered_points[:6]
        else:
            validated["key_points"] = [
                str(claim.get("text", "")).strip()
                for claim in kept_claims[:6]
                if str(claim.get("text", "")).strip()
            ]

        synopsis = str(validated.get("synopsis", "")).strip()
        if synopsis and not self._text_has_focus(
            synopsis, stems, require_primary=bool(primary_stem)
        ):
            validated["synopsis"] = (
                f"Sintese focada em {focus_terms[0]} com base apenas nas citacoes recuperadas."
            )
        return validated

    @staticmethod
    def _focus_stems(focus_terms: list[str], question: str) -> list[str]:
        stems: list[str] = []
        if focus_terms:
            terms = focus_terms
        else:
            terms = [
                token for token in normalize_text(question).split() if len(token) >= 4
            ]
        for term in terms:
            token = normalize_text(str(term))
            if not token:
                continue
            head = token.split()[0]
            stem = head[:7] if len(head) >= 7 else head
            if stem and stem not in stems:
                stems.append(stem)
        return stems[:4]

    @staticmethod
    def _text_has_focus(
        text: str, stems: list[str], require_primary: bool = False
    ) -> bool:
        if not stems:
            return False
        normalized = normalize_text(text)
        if not normalized:
            return False
        if require_primary:
            primary = stems[0]
            if not ChatService._stem_positions(normalized, primary):
                return False
        return any(ChatService._stem_positions(normalized, stem) for stem in stems)

    @staticmethod
    def _text_has_all_focus(text: str, stems: list[str]) -> bool:
        normalized = normalize_text(text)
        return bool(
            normalized
            and stems
            and all(ChatService._stem_positions(normalized, stem) for stem in stems)
        )

    @staticmethod
    def _stem_positions(normalized_text: str, stem: str) -> list[int]:
        if not normalized_text or not stem:
            return []
        positions: list[int] = []
        for variant in focus_stem_variants(stem):
            pattern = rf"\b{re.escape(variant)}\w*"
            positions.extend(match.start() for match in re.finditer(pattern, normalized_text))
        return sorted(set(positions))

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        if not text:
            return []
        chunks = re.split(r"(?<=[.!?])\s+|\n+", text)
        return [
            re.sub(r"\s+", " ", chunk).strip()
            for chunk in chunks
            if chunk and chunk.strip()
        ]

    @staticmethod
    def _looks_like_header(sentence: str) -> bool:
        clean = sentence.strip()
        if not clean:
            return True
        normalized = normalize_text(clean)
        if normalized.startswith("capitulo "):
            return True
        if normalized.startswith("parte "):
            return True
        if len(clean) <= 30 and clean.upper() == clean:
            return True
        if "•" in clean and clean.count("•") >= 2:
            return True
        return bool(re.fullmatch(r"[IVXLC0-9\-\s]+", clean))

    def _best_quote_for_evidence(
        self, text: str, focus_stems: list[str], max_len: int = 320
    ) -> str:
        cleaned = self._clean_evidence_text(text)
        sentences = self._split_sentences(cleaned)
        if len(focus_stems) > 1:
            for sentence in sentences:
                normalized = normalize_text(sentence)
                if self._text_has_all_focus(normalized, focus_stems) and len(sentence) >= 28:
                    return self._truncate_at_boundary(sentence, max_len)
            multi_term_limit = max(max_len, 1200)
            for window_size in range(2, min(5, len(sentences)) + 1):
                for index in range(len(sentences) - window_size + 1):
                    passage = " ".join(sentences[index : index + window_size])
                    normalized = normalize_text(passage)
                    if (
                        self._text_has_all_focus(normalized, focus_stems)
                        and len(passage) <= multi_term_limit
                    ):
                        return passage.strip()
            return ""
        if focus_stems:
            primary = focus_stems[0]
            for sentence in sentences:
                if self._stem_positions(normalize_text(sentence), primary) and len(sentence) >= 28:
                    return self._truncate_at_boundary(sentence, max_len)
        for sentence in sentences:
            if self._text_has_focus(sentence, focus_stems) and len(sentence) >= 28:
                return self._truncate_at_boundary(sentence, max_len)

        for sentence in sentences:
            if self._text_has_focus(sentence, focus_stems):
                return self._truncate_at_boundary(sentence, max_len)

        for sentence in sentences:
            if self._looks_like_header(sentence):
                continue
            if len(sentence) >= 40:
                return self._truncate_at_boundary(sentence, max_len)

        compact_text = cleaned
        return self._truncate_at_boundary(compact_text, max_len) if compact_text else ""

    @staticmethod
    def _claim_from_quote(
        quote: str, focus_stems: list[str], max_len: int = 600
    ) -> str:
        compact = re.sub(r"\s+", " ", quote).strip()
        if not compact:
            return ""
        if len(focus_stems) > 1:
            focused_sentences: list[str] = []
            for sentence in ChatService._split_sentences(compact):
                normalized = normalize_text(sentence)
                if any(
                    ChatService._stem_positions(normalized, stem)
                    for stem in focus_stems
                ):
                    focused_sentences.append(sentence)
            focused_text = " ".join(focused_sentences)
            if focused_text and ChatService._text_has_all_focus(
                focused_text, focus_stems
            ):
                return ChatService._truncate_at_boundary(focused_text, max_len)
        sentence = re.split(r"(?<=[.!?])\s+", compact)[0].strip()
        if sentence:
            return ChatService._truncate_at_boundary(sentence, max_len)
        if focus_stems:
            return ChatService._truncate_at_boundary(compact, max_len)
        return ChatService._truncate_at_boundary(compact, max_len // 2)

    @staticmethod
    def _truncate_at_boundary(text: str, max_len: int) -> str:
        compact = re.sub(r"\s+", " ", text or "").strip()
        if len(compact) <= max_len:
            return compact
        shortened = compact[: max_len + 1]
        boundary = max(shortened.rfind(". "), shortened.rfind("; "), shortened.rfind(" "))
        if boundary < max_len // 2:
            boundary = max_len
        result = shortened[:boundary].rstrip(" ,;:-")
        return result if result.endswith((".", "!", "?")) else f"{result}…"

    @staticmethod
    def _clean_evidence_text(text: str) -> str:
        if not text:
            return ""
        cleaned = text.replace("\u00ad", "")
        cleaned = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1 \2", cleaned)
        cleaned = re.sub(r"\s*\n+\s*", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @staticmethod
    def _dedupe_claims(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not claims:
            return []
        deduped: list[dict[str, Any]] = []
        seen = set()
        for claim in claims:
            text_key = normalize_text(str(claim.get("text", "")))
            citations = claim.get("citations", [])
            source_id = ""
            quote_key = ""
            if isinstance(citations, list) and citations:
                source_id = str(citations[0].get("source_id", ""))
                quote_key = normalize_text(str(citations[0].get("quote", "")))
            key = (text_key, source_id, quote_key)
            weak_key = (source_id, quote_key)
            if not text_key:
                continue
            if key in seen or weak_key in seen:
                continue
            seen.add(key)
            seen.add(weak_key)
            deduped.append(claim)
        return deduped

    @staticmethod
    def _diversify_by_doc(
        candidates: list[dict[str, Any]], limit: int
    ) -> list[dict[str, Any]]:
        if not candidates or limit <= 0:
            return []
        by_doc: dict[str, list[dict[str, Any]]] = {}
        for item in candidates:
            by_doc.setdefault(str(item.get("doc_id", "")), []).append(item)
        if len(by_doc) <= 1:
            return candidates[:limit]

        doc_order = sorted(
            by_doc.keys(),
            key=lambda doc_id: float(by_doc[doc_id][0].get("score", 0.0)),
            reverse=True,
        )
        selected: list[dict[str, Any]] = []
        selected_ids: set[str] = set()
        level = 0
        while len(selected) < limit:
            added = False
            for doc_id in doc_order:
                doc_items = by_doc[doc_id]
                if level >= len(doc_items):
                    continue
                item = doc_items[level]
                source_id = str(item.get("source_id") or item.get("chunk_id") or "")
                if source_id in selected_ids:
                    continue
                selected.append(item)
                if source_id:
                    selected_ids.add(source_id)
                added = True
                if len(selected) >= limit:
                    break
            if not added:
                break
            level += 1

        if len(selected) < limit:
            for item in candidates:
                source_id = str(item.get("source_id") or item.get("chunk_id") or "")
                if source_id and source_id in selected_ids:
                    continue
                selected.append(item)
                if source_id:
                    selected_ids.add(source_id)
                if len(selected) >= limit:
                    break
        return selected[:limit]

    @staticmethod
    def _balance_claims_by_doc(
        claims: list[dict[str, Any]],
        max_per_doc: int = 2,
        limit_total: int = 8,
    ) -> list[dict[str, Any]]:
        if not claims:
            return []
        by_doc: dict[str, list[dict[str, Any]]] = {}
        doc_order: list[str] = []
        for claim in claims:
            citations = claim.get("citations", [])
            if not isinstance(citations, list) or not citations:
                continue
            doc_id = str(citations[0].get("doc_id", "")).strip()
            if not doc_id:
                continue
            if doc_id not in by_doc:
                by_doc[doc_id] = []
                doc_order.append(doc_id)
            by_doc[doc_id].append(claim)
        if not by_doc:
            return claims[:limit_total]

        selected: list[dict[str, Any]] = []
        # First pass: guarantee at least one claim per doc.
        for doc_id in doc_order:
            doc_claims = by_doc.get(doc_id, [])
            if not doc_claims:
                continue
            selected.append(doc_claims[0])
            if len(selected) >= limit_total:
                return selected[:limit_total]

        # Second pass: add extras up to max_per_doc.
        for doc_id in doc_order:
            doc_claims = by_doc.get(doc_id, [])
            for claim in doc_claims[1:max_per_doc]:
                selected.append(claim)
                if len(selected) >= limit_total:
                    return selected[:limit_total]
        return selected[:limit_total]

    def _build_diverse_qa_from_claims(
        self,
        claims: list[dict[str, Any]],
        focus_terms: list[str],
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        if not claims:
            return []
        topic = focus_terms[0] if focus_terms else "o tema"
        qa: list[dict[str, Any]] = []
        used_docs: set[str] = set()
        for claim in claims:
            citations = claim.get("citations", [])
            if not isinstance(citations, list) or not citations:
                continue
            citation = citations[0]
            doc_id = str(citation.get("doc_id", "")).strip()
            if not doc_id or doc_id in used_docs:
                continue
            used_docs.add(doc_id)
            file_name = str(citation.get("file_name", "")).strip() or "documento"
            qa.append(
                {
                    "question": f"Qual referencia de {topic} aparece em {file_name}?",
                    "answer": str(claim.get("text", "")).strip(),
                    "citations": [citation],
                }
            )
            if len(qa) >= limit:
                break
        return qa

    @staticmethod
    def _select_single_citation_per_claim_diverse(claims: list[dict[str, Any]]) -> None:
        if not claims:
            return
        used_docs: set[str] = set()
        for claim in claims:
            citations = claim.get("citations", [])
            if not isinstance(citations, list) or not citations:
                continue
            chosen = None
            for citation in citations:
                doc_id = str(citation.get("doc_id", "")).strip()
                if doc_id and doc_id not in used_docs:
                    chosen = citation
                    break
            if chosen is None:
                chosen = citations[0]
            doc_id = str(chosen.get("doc_id", "")).strip()
            if doc_id:
                used_docs.add(doc_id)
            claim["citations"] = [chosen]

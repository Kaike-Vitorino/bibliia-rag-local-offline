from __future__ import annotations

import itertools
import copy
import hashlib
import json
import logging
import re
import sqlite3
from contextvars import ContextVar
from typing import Any

from app.config import Settings
from app.db.database import Database
from app.services.cache import TTLCache
from app.services.cancellation import CancellationToken
from app.services.embedding import EmbeddingService
from app.services.query_planner import QueryPlanner
from app.services.text_utils import (
    STOPWORDS_PT,
    build_fts_query,
    expand_query_terms,
    focus_stem_variants,
    normalize_text,
)
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)
_corpus_context: ContextVar[str] = ContextVar("retrieval_corpus", default="")


class RetrievalService:
    def __init__(
        self,
        db: Database,
        settings: Settings,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        query_planner: QueryPlanner | None = None,
    ):
        self.db = db
        self.settings = settings
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.query_planner = query_planner
        self._result_cache: TTLCache[dict[str, Any]] = TTLCache(
            max_items=settings.cache_max_items,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        self._term_freq_cache: TTLCache[int] = TTLCache(
            max_items=settings.cache_max_items,
            ttl_seconds=settings.cache_ttl_seconds,
        )

    def retrieve(
        self,
        question: str,
        topk: int | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> dict[str, Any]:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        # Cache identity comes from shared data, so every Vercel instance notices
        # uploads, deletions, enable/disable changes and embedding progress.
        rows = self.db.fetchall(
            """
            SELECT d.id, d.sha256, d.is_enabled, e.embedding_count
            FROM docs d
            CROSS JOIN (SELECT count(*) AS embedding_count FROM embeddings) e
            ORDER BY d.id
            """
        )
        fingerprint = hashlib.sha256(json.dumps(
            [(str(row["id"]), str(row["sha256"]), bool(row["is_enabled"]),
              int(row["embedding_count"])) for row in rows],
            separators=(",", ":"),
        ).encode()).hexdigest()
        context = _corpus_context.set(fingerprint)
        try:
            return self._retrieve(question, topk, cancellation_token)
        finally:
            _corpus_context.reset(context)

    def _retrieve(
        self,
        question: str,
        topk: int | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> dict[str, Any]:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        topk = topk or self.settings.topk
        cache_key = f"retr::{_corpus_context.get()}::{normalize_text(question)}::{topk}"
        cached = self._result_cache.get(cache_key)
        if cached is not None:
            return copy.deepcopy(cached)

        coverage_request = self._wants_broad_coverage(question)
        heuristic_terms = expand_query_terms(question)
        planned_terms: list[str] = []
        if self.query_planner is not None:
            planned_terms = self.query_planner.plan(question, cancellation_token)
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        terms = planned_terms + [
            term for term in heuristic_terms if term not in planned_terms
        ]
        terms = self._dedupe_terms(terms)
        if not terms:
            terms = heuristic_terms
        focus_terms = self._determine_focus_terms(planned_terms, terms, question)
        fts_query = build_fts_query(terms, question)
        lexical_candidates = self._lexical_search(
            fts_query,
            self.settings.lexical_topn,
        )
        core_terms = self._select_core_terms(terms)
        if core_terms:
            core_query = build_fts_query(core_terms, question)
            core_candidates = self._lexical_search(
                core_query,
                max(8, self.settings.lexical_topn // 2),
                lexical_boost=0.25,
                query_text=" ".join(core_terms),
            )
            lexical_candidates.extend(core_candidates)
        lexical_candidates.extend(
            self._focused_cloud_search(focus_terms, terms, max(8, topk))
        )
        lexical_preview = self._merge_candidates(
            lexical_candidates, [], focus_terms=focus_terms
        )
        if self._can_skip_cloud_vector_search(lexical_preview, focus_terms):
            vector_candidates = []
        else:
            vector_candidates = self._vector_search(
                question, self.settings.vector_topn, cancellation_token
            )
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        merged = self._merge_candidates(
            lexical_candidates, vector_candidates, focus_terms=focus_terms
        )
        merged = self._expand_index_references(merged, focus_terms)
        final_chunks = self._select_final_chunks(
            merged, topk, coverage_request=coverage_request
        )
        all_references = self._build_all_references(
            merged=merged,
            selected_chunks=final_chunks,
            focus_terms=focus_terms,
            coverage_request=coverage_request,
        )

        evidences = []
        for item in final_chunks:
            evidences.append(
                {
                    "source_id": item["chunk_id"],
                    "chunk_id": item["chunk_id"],
                    "doc_id": item["doc_id"],
                    "file_name": item["file_name"],
                    "file_path": item["file_path"],
                    "page_start": item["page_start"],
                    "page_end": item["page_end"],
                    "text": item["text"],
                    "offsets": item.get("offsets"),
                    "score": item["score"],
                    "focus_match": bool(item.get("focus_match")),
                }
            )

        result = {
            "searched_terms": terms,
            "planned_terms": planned_terms,
            "core_terms": core_terms,
            "focus_terms": focus_terms,
            "fts_query": fts_query,
            "coverage_request": coverage_request,
            "evidence_docs_count": len({ev["doc_id"] for ev in evidences}),
            "evidences": evidences,
            "all_references": all_references,
            "candidates_count": len(merged),
            "lexical_candidates_count": len(lexical_candidates),
            "vector_candidates_count": len(vector_candidates),
            "final_chunks_count": len(final_chunks),
        }
        self._result_cache.set(cache_key, copy.deepcopy(result))
        return result

    def _lexical_search(
        self,
        fts_query: str,
        top_n: int,
        lexical_boost: float = 0.0,
        query_text: str | None = None,
    ) -> list[dict[str, Any]]:
        if not fts_query.strip() or fts_query.strip() == '""':
            return []
        try:
            if getattr(self.db, "is_cloud", False):
                # A busca ampla preserva o OR de ``build_fts_query``. A segunda
                # passagem, de termos centrais, fornece ``query_text`` sem OR e
                # usa o AND do ``websearch_to_tsquery`` para garantir precisao.
                rows = self.db.lexical_search(query_text or fts_query, top_n)
            else:
                rows = self.db.fetchall(
                    """
                    SELECT
                        c.chunk_id,
                        c.doc_id,
                        c.page_start,
                        c.page_end,
                        c.text,
                        c.offsets_json,
                        d.file_name,
                        d.file_path,
                        bm25(chunks_fts) AS bm25_score
                    FROM chunks_fts
                    JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                    JOIN docs d ON d.id = c.doc_id
                    WHERE chunks_fts MATCH ? AND d.is_enabled = 1
                    ORDER BY bm25_score
                    LIMIT ?
                    """,
                    [fts_query, top_n],
                )
        except (sqlite3.OperationalError, ValueError):
            logger.warning("Invalid FTS query generated: %s", fts_query)
            return []
        results: list[dict[str, Any]] = []
        for rank, row in enumerate(rows):
            base_rank_score = 1.0 / (rank + 1)
            if getattr(self.db, "is_cloud", False):
                bm25_component = max(0.0, float(row.get("lexical_rank") or 0.0))
            else:
                bm25_score = (
                    float(row["bm25_score"])
                    if row["bm25_score"] is not None
                    else 0.0
                )
                bm25_component = 1.0 / (1.0 + max(0.0, -bm25_score))
            lexical_score = max(base_rank_score, bm25_component) + lexical_boost
            results.append(
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "page_start": row["page_start"],
                    "page_end": row["page_end"],
                    "text": row["text"],
                    "offsets": self._parse_offsets(row["offsets_json"]),
                    "file_name": row["file_name"],
                    "file_path": row["file_path"],
                    "lexical_score": lexical_score,
                    "vector_score": 0.0,
                }
            )
        return results

    def _vector_search(
        self,
        question: str,
        top_n: int,
        cancellation_token: CancellationToken | None = None,
    ) -> list[dict[str, Any]]:
        vector = self.embedding_service.embed_query(question, cancellation_token)
        matches = self.vector_store.search(vector, top_n)
        if not matches:
            return []
        chunk_ids = [chunk_id for chunk_id, _ in matches]
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self.db.fetchall(
            f"""
            SELECT
                c.chunk_id,
                c.doc_id,
                c.page_start,
                c.page_end,
                c.text,
                c.offsets_json,
                d.file_name,
                d.file_path
            FROM chunks c
            JOIN docs d ON d.id = c.doc_id
            WHERE c.chunk_id IN ({placeholders}) AND d.is_enabled
            """,
            chunk_ids,
        )
        by_chunk_id = {row["chunk_id"]: row for row in rows}
        results: list[dict[str, Any]] = []
        for chunk_id, raw_score in matches:
            row = by_chunk_id.get(chunk_id)
            if row is None:
                continue
            norm_score = max(0.0, min(1.0, (raw_score + 1.0) / 2.0))
            results.append(
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "page_start": row["page_start"],
                    "page_end": row["page_end"],
                    "text": row["text"],
                    "offsets": self._parse_offsets(row["offsets_json"]),
                    "file_name": row["file_name"],
                    "file_path": row["file_path"],
                    "lexical_score": 0.0,
                    "vector_score": norm_score,
                }
            )
        return results

    def _focused_cloud_search(
        self,
        focus_terms: list[str],
        expanded_terms: list[str],
        top_n: int,
    ) -> list[dict[str, Any]]:
        search = getattr(self.db, "lexical_search_focused", None)
        if not getattr(self.db, "is_cloud", False) or not callable(search):
            return []
        if len(focus_terms) < 2:
            return []

        anchor = min(focus_terms, key=self._term_doc_freq)
        normalized_anchor = normalize_text(anchor)
        companions = [
            term
            for term in expanded_terms
            if term != anchor
            and normalized_anchor not in normalize_text(term).split()
            and " " not in term
        ][:8]
        if not companions:
            companions = [term for term in focus_terms if term != anchor]
        companion_query = " OR ".join(f'"{term}"' for term in companions)
        try:
            rows = search(anchor, companion_query, top_n)
        except Exception as exc:
            logger.warning("Focused cloud lexical search failed: %s", exc)
            return []

        results: list[dict[str, Any]] = []
        for rank, row in enumerate(rows):
            lexical_rank = max(0.0, float(row.get("lexical_rank") or 0.0))
            results.append(
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "page_start": row["page_start"],
                    "page_end": row["page_end"],
                    "text": row["text"],
                    "offsets": self._parse_offsets(row["offsets_json"]),
                    "file_name": row["file_name"],
                    "file_path": row["file_path"],
                    "lexical_score": max(1.0 / (rank + 1), lexical_rank) + 0.35,
                    "vector_score": 0.0,
                }
            )
        return results

    def _can_skip_cloud_vector_search(
        self,
        lexical_candidates: list[dict[str, Any]],
        focus_terms: list[str],
    ) -> bool:
        """Avoid a slow remote embedding call when lexical proof is sufficient."""
        if not getattr(self.db, "is_cloud", False) or len(focus_terms) < 2:
            return False
        strong = [
            item
            for item in lexical_candidates
            if item.get("focus_match")
            and float(item.get("score", 0.0)) >= 0.7
            and not self._is_index_like(
                str(item.get("text", "")), str(item.get("file_name", ""))
            )
        ]
        return len(strong) >= 2

    def _merge_candidates(
        self,
        lexical_candidates: list[dict[str, Any]],
        vector_candidates: list[dict[str, Any]],
        focus_terms: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}

        for item in lexical_candidates:
            merged[item["chunk_id"]] = dict(item)

        for item in vector_candidates:
            existing = merged.get(item["chunk_id"])
            if existing is None:
                merged[item["chunk_id"]] = dict(item)
            else:
                existing["vector_score"] = max(
                    existing["vector_score"], item["vector_score"]
                )

        final = []
        focus_terms = focus_terms or []
        for candidate in merged.values():
            score = 0.55 * float(candidate.get("lexical_score", 0.0)) + 0.45 * float(
                candidate.get("vector_score", 0.0)
            )
            if self._is_index_like(
                candidate.get("text", ""), candidate.get("file_name", "")
            ):
                score *= 0.3
            focus_signal = self._focus_signal(candidate.get("text", ""), focus_terms)
            focus_match = focus_signal["matched"]
            primary_match = bool(focus_signal.get("primary_matched", False))
            candidate["focus_match"] = focus_match
            if focus_terms:
                if focus_match:
                    score += 0.22
                    score += 0.18 * float(focus_signal["density"])
                    score += 0.1 * float(focus_signal["earlyness"])
                    score += 0.25 * float(focus_signal.get("cohesion", 0.0))
                    if len(focus_terms) > 1:
                        score -= 0.18 * (
                            1.0 - float(focus_signal.get("cohesion", 0.0))
                        )
                    if primary_match:
                        score += 0.12
                    else:
                        score -= 0.1
                else:
                    score -= 0.25
            if self._is_low_information(candidate.get("text", "")):
                score -= 0.15
            candidate["score"] = score
            final.append(candidate)
        final.sort(key=lambda x: x["score"], reverse=True)
        return final

    @staticmethod
    def _parse_offsets(offsets_json: str | None) -> dict[str, Any] | None:
        if not offsets_json:
            return None
        try:
            return json.loads(offsets_json)
        except json.JSONDecodeError:
            return None

    def _select_core_terms(self, terms: list[str]) -> list[str]:
        unigrams = [term for term in terms if " " not in term]
        scored: list[tuple[float, str]] = []
        for term in unigrams:
            if len(term) < 4:
                continue
            freq = self._term_doc_freq(term)
            if freq <= 0:
                continue
            specificity = (min(len(term), 18) / 18.0) * (1.0 / (freq + 1))
            scored.append((specificity, term))
        scored.sort(reverse=True)
        selected = [term for _, term in scored[:2]]
        return selected

    def _term_doc_freq(self, term: str) -> int:
        cache_key = f"df::{_corpus_context.get()}::{term}"
        cached = self._term_freq_cache.get(cache_key)
        if cached is not None:
            return cached
        query = f'"{term.replace(chr(34), " ")}"'
        try:
            if getattr(self.db, "is_cloud", False):
                value = int(self.db.term_doc_freq(term))
            else:
                row = self.db.fetchone(
                    "SELECT count(*) AS n FROM chunks_fts WHERE chunks_fts MATCH ?",
                    [query],
                )
                value = int(row["n"]) if row else 0
        except (sqlite3.OperationalError, ValueError):
            value = 0
        self._term_freq_cache.set(cache_key, value)
        return value

    @staticmethod
    def _is_index_like(text: str, file_name: str = "") -> bool:
        normalized_name = normalize_text(file_name)
        if "indice" in normalized_name or "index" in normalized_name:
            return True
        if not text:
            return False
        head = normalize_text(text[:220])
        if not head:
            return False
        return bool(
            re.search(r"\bindice\b", head)
            or "index geral" in head
            or "indice geral" in head
        )

    def _expand_index_references(
        self,
        merged: list[dict[str, Any]],
        focus_terms: list[str],
    ) -> list[dict[str, Any]]:
        """Resolve referencias de indice para as paginas integrais apontadas.

        O indice continua disponivel em ``all_references``, mas uma entrada como
        ``mar. 1858, p. 109`` passa a trazer tambem os chunks da Revista daquele
        ano. Isso evita que um verbete remissivo seja tratado como se fosse a
        propria evidencia doutrinaria.
        """
        if not merged:
            return []

        reference_pattern = re.compile(
            r"\b(?:jan|fev|mar|abr|mai|jun|jul|ago|set|out|nov|dez)\.?\s*"
            r"((?:18|19|20)\d{2})\s*,?\s*p\.\s*(\d{1,4})\b",
            flags=re.IGNORECASE,
        )
        references: list[tuple[str, int, float]] = []
        seen_references: set[tuple[str, int]] = set()
        for item in merged:
            if not self._is_index_like(
                str(item.get("text", "")), str(item.get("file_name", ""))
            ):
                continue
            for year, page_text in reference_pattern.findall(
                str(item.get("text", ""))
            ):
                key = (year, int(page_text))
                if key in seen_references:
                    continue
                seen_references.add(key)
                references.append((year, key[1], float(item.get("score", 0.0))))
                if len(references) >= 12:
                    break
            if len(references) >= 12:
                break

        if not references:
            return merged

        by_chunk_id = {
            str(item.get("chunk_id", "")): item
            for item in merged
            if item.get("chunk_id")
        }
        clauses: list[str] = []
        params: list[Any] = ["%indice%", "%index%"]
        for year, printed_page, _index_score in references:
            clauses.append(
                "(lower(d.file_name) LIKE ? AND c.page_start BETWEEN ? AND ?)"
            )
            params.extend(
                [f"%{year}%", max(1, printed_page - 1), printed_page + 2]
            )
        params.append(min(144, max(12, len(references) * 12)))
        try:
            rows = self.db.fetchall(
                f"""
                SELECT
                    c.chunk_id, c.doc_id, c.page_start, c.page_end, c.text,
                    c.offsets_json, d.file_name, d.file_path
                FROM chunks c
                JOIN docs d ON d.id = c.doc_id
                WHERE d.is_enabled
                  AND lower(d.file_name) NOT LIKE ?
                  AND lower(d.file_name) NOT LIKE ?
                  AND ({' OR '.join(clauses)})
                ORDER BY c.page_start
                LIMIT ?
                """,
                params,
            )
        except Exception as exc:
            logger.warning("Could not resolve index references: %s", exc)
            return merged

        for row in rows:
            chunk_id = str(row["chunk_id"])
            if not chunk_id or chunk_id in by_chunk_id:
                continue
            text = str(row["text"] or "")
            focus_signal = self._focus_signal(text, focus_terms)
            if focus_terms and not focus_signal["matched"]:
                continue
            file_name = str(row["file_name"] or "")
            page_start = int(row["page_start"])
            matching_scores = [
                score
                for year, page, score in references
                if year in file_name and max(1, page - 1) <= page_start <= page + 2
            ]
            index_score = max(matching_scores, default=0.0)
            resolved = {
                "chunk_id": chunk_id,
                "doc_id": row["doc_id"],
                "page_start": row["page_start"],
                "page_end": row["page_end"],
                "text": text,
                "offsets": self._parse_offsets(row["offsets_json"]),
                "file_name": row["file_name"],
                "file_path": row["file_path"],
                "lexical_score": 0.0,
                "vector_score": 0.0,
                "focus_match": bool(focus_signal["matched"]),
                "score": max(index_score + 0.45, 0.85)
                + 0.2 * float(focus_signal.get("cohesion", 0.0)),
                "resolved_from_index": True,
            }
            by_chunk_id[chunk_id] = resolved

        expanded = list(by_chunk_id.values())
        expanded.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        return expanded

    @staticmethod
    def _term_stems(terms: list[str]) -> list[str]:
        stems: list[str] = []
        for term in terms:
            normalized = normalize_text(term)
            if not normalized:
                continue
            token = normalized.split()[0]
            if len(token) >= 5:
                stems.append(token[:6])
            elif len(token) >= 3:
                stems.append(token)
        return list(dict.fromkeys(stems))

    def _matches_focus(self, text: str, focus_terms: list[str]) -> bool:
        return self._focus_signal(text, focus_terms)["matched"]

    def _determine_focus_terms(
        self, planned_terms: list[str], terms: list[str], question: str
    ) -> list[str]:
        question_terms = [
            tok
            for tok in normalize_text(question).split()
            if tok and tok not in STOPWORDS_PT and len(tok) >= 4
        ]
        if planned_terms:
            planned_clean = [
                term
                for term in planned_terms
                if " " not in term and len(term) >= 4 and term not in STOPWORDS_PT
            ]
            planned_selected = self._rank_focus_terms(
                planned_clean + question_terms, question
            )
            planned_selected = self._prioritize_question_terms(
                planned_selected, question_terms
            )
            if planned_selected:
                return planned_selected[:2]
            if planned_clean:
                return planned_clean[:2]
        candidate_pool = self._select_core_terms(terms) + [
            term
            for term in terms
            if " " not in term and len(term) >= 4 and term not in STOPWORDS_PT
        ]
        selected = self._rank_focus_terms(candidate_pool + question_terms, question)
        selected = self._prioritize_question_terms(selected, question_terms)
        if selected:
            return selected[:2]
        # Fallback: prioritize informative unigrams from expanded terms.
        tokens = [
            term
            for term in terms
            if " " not in term and len(term) >= 5 and term not in STOPWORDS_PT
        ]
        tokens = self._rank_focus_terms(tokens, question)
        if tokens:
            return tokens[:2]
        normalized_question = normalize_text(question)
        for token in normalized_question.split():
            if len(token) >= 4 and token not in STOPWORDS_PT:
                return [token]
        return []

    @staticmethod
    def _dedupe_terms(terms: list[str]) -> list[str]:
        unique: list[str] = []
        seen = set()
        for term in terms:
            normalized = normalize_text(term)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            unique.append(normalized)
        return unique

    def _focus_signal(
        self, text: str, focus_terms: list[str]
    ) -> dict[str, float | bool]:
        normalized = normalize_text(text)
        if not normalized:
            return {
                "matched": False,
                "primary_matched": False,
                "density": 0.0,
                "earlyness": 0.0,
                "cohesion": 0.0,
            }
        stems = self._term_stems(focus_terms)
        if not stems:
            return {
                "matched": False,
                "primary_matched": False,
                "density": 0.0,
                "earlyness": 0.0,
                "cohesion": 0.0,
            }

        if "vida" in stems and any(stem.startswith("saturn") for stem in stems):
            mythological_saturn = (
                "saturno o deus" in normalized
                or "saturno era outrora" in normalized
                or "personificacao do tempo" in normalized
            )
            planetary_context = any(
                marker in normalized
                for marker in (
                    "planeta",
                    "astro",
                    "globo",
                    "habit",
                    "mundo",
                    "atmosfera",
                    "sistema solar",
                )
            )
            if mythological_saturn and not planetary_context:
                return {
                    "matched": False,
                    "primary_matched": False,
                    "density": 0.0,
                    "earlyness": 0.0,
                    "cohesion": 0.0,
                }

        # Verificar se TODOS os stems principais estão presentes para multi-termo
        stems_present = [
            stem for stem in stems if self._stem_matches(normalized, stem)
        ]

        # Se houver mais de um stem focal, exigimos que todos estejam presentes
        if len(stems) > 1 and len(stems_present) < len(stems):
            return {
                "matched": False,
                "primary_matched": False,
                "density": 0.0,
                "earlyness": 0.0,
                "cohesion": 0.0,
            }

        total_hits = 0
        primary_hits = 0
        first_position: int | None = None
        positions_by_stem: list[list[int]] = []
        for idx, stem in enumerate(stems):
            matches = self._stem_matches(normalized, stem)
            positions_by_stem.append([match.start() for match in matches])
            if matches:
                total_hits += len(matches)
                if idx == 0:
                    primary_hits += len(matches)
                if first_position is None or matches[0].start() < first_position:
                    first_position = matches[0].start()

        if total_hits <= 0:
            return {
                "matched": False,
                "primary_matched": False,
                "density": 0.0,
                "earlyness": 0.0,
                "cohesion": 0.0,
            }

        primary_matched = primary_hits > 0

        density = min(1.0, total_hits / max(2, len(stems) * 2))
        if first_position is None:
            earlyness = 0.0
        else:
            earlyness = max(0.0, 1.0 - (first_position / max(1, len(normalized))))
        cohesion = 1.0
        if len(positions_by_stem) > 1 and all(positions_by_stem):
            closest_span = min(
                max(combo) - min(combo)
                for combo in itertools.product(*positions_by_stem)
            )
            cohesion = max(0.0, 1.0 - closest_span / 600.0)
        return {
            "matched": True,
            "primary_matched": primary_matched,
            "density": density,
            "earlyness": earlyness,
            "cohesion": cohesion,
        }

    @staticmethod
    def _stem_matches(normalized_text: str, stem: str) -> list[re.Match[str]]:
        if not normalized_text or not stem:
            return []
        matches: list[re.Match[str]] = []
        for variant in focus_stem_variants(stem):
            matches.extend(
                re.finditer(rf"\b{re.escape(variant)}\w*", normalized_text)
            )
        return sorted(matches, key=lambda match: match.start())

    @staticmethod
    def _is_low_information(text: str) -> bool:
        normalized = normalize_text(text)
        if not normalized:
            return True
        tokens = normalized.split()
        if len(tokens) < 12:
            return True
        letters = sum(ch.isalpha() for ch in normalized)
        digits = sum(ch.isdigit() for ch in normalized)
        if letters <= 0:
            return True
        return digits > letters * 0.35

    @staticmethod
    def _wants_broad_coverage(question: str) -> bool:
        normalized = normalize_text(question)
        if not normalized:
            return False
        broad_patterns = [
            "todos os livros",
            "de todos os livros",
            "em todos os livros",
            "de cada livro",
            "cada livro",
            "todas as referencias",
            "todas referencias",
            "todas as citacoes",
            "todas citacoes",
            "todas as obras",
            "todos os documentos",
        ]
        return any(pattern in normalized for pattern in broad_patterns)

    def _select_final_chunks(
        self,
        merged: list[dict[str, Any]],
        topk: int,
        coverage_request: bool,
    ) -> list[dict[str, Any]]:
        if not merged or topk <= 0:
            return []
        substantive = [
            item
            for item in merged
            if not self._is_index_like(
                str(item.get("text", "")), str(item.get("file_name", ""))
            )
        ]
        # Indices servem para localizar o texto, nao para sustentar a resposta.
        # So os usamos como ultimo recurso quando nenhuma pagina integral foi achada.
        candidates = substantive or merged
        if not coverage_request:
            return candidates[:topk]

        by_doc: dict[str, list[dict[str, Any]]] = {}
        for item in candidates:
            by_doc.setdefault(item["doc_id"], []).append(item)
        if len(by_doc) <= 1:
            return candidates[:topk]

        doc_order = sorted(
            by_doc.keys(),
            key=lambda doc_id: float(by_doc[doc_id][0].get("score", 0.0)),
            reverse=True,
        )
        selected: list[dict[str, Any]] = []
        selected_ids: set[str] = set()
        level = 0
        while len(selected) < topk:
            added = False
            for doc_id in doc_order:
                doc_items = by_doc[doc_id]
                if level >= len(doc_items):
                    continue
                candidate = doc_items[level]
                chunk_id = str(candidate.get("chunk_id"))
                if chunk_id in selected_ids:
                    continue
                selected.append(candidate)
                selected_ids.add(chunk_id)
                added = True
                if len(selected) >= topk:
                    break
            if not added:
                break
            level += 1

        if len(selected) < topk:
            for candidate in candidates:
                chunk_id = str(candidate.get("chunk_id"))
                if chunk_id in selected_ids:
                    continue
                selected.append(candidate)
                selected_ids.add(chunk_id)
                if len(selected) >= topk:
                    break
        return selected[:topk]

    def _build_all_references(
        self,
        merged: list[dict[str, Any]],
        selected_chunks: list[dict[str, Any]],
        focus_terms: list[str],
        coverage_request: bool,
    ) -> list[dict[str, Any]]:
        if not merged:
            return []

        selected_ids = {str(item.get("chunk_id", "")) for item in selected_chunks}
        ordered = [
            item for item in merged if str(item.get("chunk_id", "")) in selected_ids
        ] + merged
        all_refs: list[dict[str, Any]] = []
        seen: set[str] = set()

        max_items = 1200 if coverage_request else 600
        for item in ordered:
            chunk_id = str(item.get("chunk_id", "")).strip()
            if not chunk_id or chunk_id in seen:
                continue
            if chunk_id not in selected_ids and not self._is_related_candidate(
                item, focus_terms
            ):
                continue
            seen.add(chunk_id)
            all_refs.append(
                {
                    "source_id": chunk_id,
                    "chunk_id": chunk_id,
                    "doc_id": item["doc_id"],
                    "file_name": item["file_name"],
                    "file_path": item["file_path"],
                    "page_start": item["page_start"],
                    "page_end": item["page_end"],
                    "text": str(item.get("text", ""))[:1200],
                    "score": float(item.get("score", 0.0)),
                    "focus_match": bool(item.get("focus_match")),
                }
            )
            if len(all_refs) >= max_items:
                break
        return all_refs

    def _is_related_candidate(
        self, candidate: dict[str, Any], focus_terms: list[str]
    ) -> bool:
        text = str(candidate.get("text", ""))
        if self._is_low_information(text):
            return False

        if focus_terms:
            if bool(candidate.get("focus_match")):
                return True
            signal = self._focus_signal(text, focus_terms)
            if not bool(signal.get("matched")):
                return False
            return float(signal.get("density", 0.0)) >= 0.15

        lexical_score = float(candidate.get("lexical_score", 0.0))
        vector_score = float(candidate.get("vector_score", 0.0))
        combined_score = float(candidate.get("score", 0.0))
        return combined_score >= 0.0 or lexical_score >= 0.15 or vector_score >= 0.45

    def _rank_focus_terms(self, candidates: list[str], question: str) -> list[str]:
        if not candidates:
            return []
        normalized_question = normalize_text(question)
        question_tokens = [
            tok
            for tok in normalized_question.split()
            if tok and tok not in STOPWORDS_PT
        ]
        position_map: dict[str, int] = {}
        for idx, tok in enumerate(question_tokens):
            if tok not in position_map:
                position_map[tok] = idx

        unique = []
        seen = set()
        for term in candidates:
            t = normalize_text(term).split()[0] if normalize_text(term) else ""
            if not t or t in seen:
                continue
            seen.add(t)
            unique.append(t)

        def _sort_key(term: str) -> tuple[int, int, float]:
            pos = position_map.get(term, 10_000)
            freq = self._term_doc_freq(term)
            specificity = (min(len(term), 18) / 18.0) * (1.0 / (freq + 1))
            return (pos, freq, -specificity)

        unique.sort(key=_sort_key)
        return unique

    @staticmethod
    def _prioritize_question_terms(
        ranked_terms: list[str], question_terms: list[str]
    ) -> list[str]:
        if not ranked_terms:
            return []
        if not question_terms:
            return ranked_terms
        primary = next((tok for tok in question_terms if tok in ranked_terms), None)
        if primary is None or primary == ranked_terms[0]:
            return ranked_terms
        return [primary] + [term for term in ranked_terms if term != primary]

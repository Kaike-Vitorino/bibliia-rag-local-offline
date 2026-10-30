from __future__ import annotations

from app.models.schemas import ChatRequest
from app.services.chat import ChatService
from app.services.llm import LLMService
from app.services.query_planner import QueryPlanner
from app.services.retrieval import RetrievalService
from app.services.text_utils import expand_query_terms, repair_mojibake, repair_mojibake_value
from app.services.validation import ResponseValidator


def _evidence(
    text: str,
    *,
    source_id: str = "src_1",
    doc_id: str = "doc_1",
    file_name: str = "revista.pdf",
    page: int = 109,
) -> dict[str, object]:
    return {
        "source_id": source_id,
        "chunk_id": source_id.replace("src_", "chunk_"),
        "doc_id": doc_id,
        "file_name": file_name,
        "file_path": f"docs/{file_name}",
        "page_start": page,
        "page_end": page,
        "text": text,
        "focus_match": True,
    }


def test_chat_request_defaults_to_search_and_accepts_chat() -> None:
    assert ChatRequest(question="Saturno").mode == "search"
    assert ChatRequest(question="Saturno", mode="chat").mode == "chat"


def test_repairs_mojibake_without_touching_valid_portuguese_or_markdown() -> None:
    broken = "**Perguntas sobre a famÃ­lia espÃ­rita**\n\nA obrigaÃ§Ã£o Ã© recÃ­proca."
    assert repair_mojibake(broken) == (
        "**Perguntas sobre a família espírita**\n\nA obrigação é recíproca."
    )
    valid = "**Família espírita**\n\nA obrigação é recíproca."
    assert repair_mojibake(valid) == valid
    assert repair_mojibake_value({"answer": broken, "claims": [broken]}) == {
        "answer": repair_mojibake(broken),
        "claims": [repair_mojibake(broken)],
    }


def test_partial_json_answer_supports_streaming_markdown_and_unicode_escapes() -> None:
    raw = '{"not_found":false,"answer":"## Fam\\u00edlia\\n\\n1. **Pergunta**'
    assert ChatService._partial_json_string(raw, "answer") == (
        "## Família\n\n1. **Pergunta**"
    )


def test_existence_verb_is_not_a_search_focus() -> None:
    terms = expand_query_terms("Existe vida em Saturno?")
    assert terms[:2] == ["vida", "saturno"]
    assert "habitantes" in terms
    planner = object.__new__(QueryPlanner)
    assert planner._fallback_terms("existe vida em saturno") == ["vida", "saturno"]


def test_life_focus_matches_inhabitants_but_not_duvidar_substring() -> None:
    retrieval = object.__new__(RetrievalService)
    assert retrieval._focus_signal(
        "Esses seres sao os habitantes de Saturno.", ["vida", "saturno"]
    )["matched"] is True
    assert retrieval._focus_signal(
        "Pode-se duvidar; Saturno e citado em outra frase.", ["vida", "saturno"]
    )["matched"] is False
    assert retrieval._focus_signal(
        "A arvore da vida aparece na alegoria de Saturno, o deus do tempo.",
        ["vida", "saturno"],
    )["matched"] is False


def test_chat_fallback_is_conversational_and_has_no_tautological_qa() -> None:
    service = ChatService(None, None, None, ResponseValidator())  # type: ignore[arg-type]
    result = service._build_extractive_fallback(
        "Existe vida em Saturno?",
        [
            _evidence(
                "Segundo o relato, a vida em Saturno seria diferente da vida terrestre. "
                "O texto continua descrevendo os habitantes desse planeta."
            )
        ],
        focus_terms=["vida", "saturno"],
        coverage_request=False,
        llm_error="timeout",
        response_mode="chat",
    )

    assert result["not_found"] is False
    assert result["answer"].startswith(
        "Considerando a perspectiva das obras espíritas consultadas,"
    )
    assert result["suggested_qa"] == []
    assert result["key_points"] == []


def test_multi_term_quote_rejects_unrelated_sentence_and_does_not_cut_words() -> None:
    service = ChatService(None, None, None, ResponseValidator())  # type: ignore[arg-type]
    quote = service._best_quote_for_evidence(
        "A vida e apresentada como um principio universal. "
        "Saturno e citado muito depois, em outro assunto sem relacao.",
        ["vida", "saturno"],
    )

    assert "vida" in quote.lower()
    assert "saturno" in quote.lower()
    truncated = service._truncate_at_boundary("Uma frase longa que nao deve terminar no meio de uma palavra", 35)
    assert not truncated.endswith(" palav…")


def test_planetary_fallback_prefers_planet_context_over_mythology() -> None:
    service = ChatService(None, None, None, ResponseValidator())  # type: ignore[arg-type]
    myth = _evidence(
        "A arvore da vida aparece na alegoria. Saturno, o deus do tempo, devorava seus filhos."
    )
    planet = {
        **_evidence(
            "A fonte discute a possibilidade de vida nos astros. "
            "Em Saturno, o planeta e descrito como muito frio e distante do Sol."
        ),
        "source_id": "src_planet",
        "chunk_id": "chunk_planet",
    }

    ranked = service._rank_fallback_evidences(
        [myth, planet], ["vida", "saturno"], "Existe vida em Saturno?"
    )

    assert ranked[0]["source_id"] == "src_planet"


def test_index_file_is_navigation_not_primary_evidence() -> None:
    retrieval = object.__new__(RetrievalService)
    index = _evidence(
        "SATURNO, PLANETA informacoes sobre o - mar. 1860, p. 111; "
        "vida no - mar. 1858, p. 109",
        source_id="src_index",
        doc_id="doc_index",
        file_name="indiceGeraldaRevistaEspirita.pdf",
        page=516,
    )
    full_text = _evidence(
        "Em Saturno pergunta-se se seria possivel viver; os seres podem ser "
        "constituidos de maneira apropriada a outros globos.",
        source_id="src_full",
        doc_id="doc_1858",
        file_name="Revista1858.pdf",
        page=109,
    )

    assert retrieval._is_index_like(str(index["text"]), str(index["file_name"]))
    selected = retrieval._select_final_chunks(  # type: ignore[arg-type]
        [{**index, "score": 2.0}, {**full_text, "score": 1.0}],
        topk=4,
        coverage_request=False,
    )

    assert [item["source_id"] for item in selected] == ["src_full"]


def test_index_reference_is_resolved_to_full_page() -> None:
    class FakeDB:
        def fetchall(self, _sql: str, params: list[object]) -> list[dict[str, object]]:
            assert params[2] == "%1858%"
            return [
                {
                    "chunk_id": "chunk_full",
                    "doc_id": "doc_1858",
                    "page_start": 109,
                    "page_end": 109,
                    "text": "Em Saturno pergunta-se se seria possivel viver. "
                    "A obra admite habitantes adaptados ao planeta.",
                    "offsets_json": None,
                    "file_name": "Revista1858.pdf",
                    "file_path": "docs/Revista1858.pdf",
                }
            ]

    retrieval = object.__new__(RetrievalService)
    retrieval.db = FakeDB()  # type: ignore[assignment]
    merged = [
        {
            **_evidence(
                "SATURNO, PLANETA vida no - mar. 1858, p. 109",
                source_id="src_index",
                doc_id="doc_index",
                file_name="indiceGeraldaRevistaEspirita.pdf",
                page=516,
            ),
            "score": 0.7,
        }
    ]

    expanded = retrieval._expand_index_references(  # type: ignore[arg-type]
        merged, ["vida", "saturno"]
    )

    resolved = next(item for item in expanded if item["chunk_id"] == "chunk_full")
    assert resolved["resolved_from_index"] is True
    assert resolved["file_name"] == "Revista1858.pdf"


def test_cloud_lexical_search_preserves_or_query() -> None:
    class FakeCloudDB:
        is_cloud = True

        def __init__(self) -> None:
            self.query = ""

        def lexical_search(self, query: str, _top_n: int) -> list[dict[str, object]]:
            self.query = query
            return []

    db = FakeCloudDB()
    retrieval = object.__new__(RetrievalService)
    retrieval.db = db  # type: ignore[assignment]

    retrieval._lexical_search(
        '"vida" OR "saturno" OR "habitantes"',
        20,
    )

    assert db.query == '"vida" OR "saturno" OR "habitantes"'

    retrieval._lexical_search(
        '"vida" OR "saturno"',
        10,
        query_text="vida saturno",
    )
    assert db.query == "vida saturno"


def test_cloud_skips_remote_embedding_when_two_strong_passages_exist() -> None:
    class FakeCloudDB:
        is_cloud = True

    retrieval = object.__new__(RetrievalService)
    retrieval.db = FakeCloudDB()  # type: ignore[assignment]
    candidates = [
        {
            **_evidence(
                "Saturno e apresentado como mundo com vida.",
                source_id="src_1858",
                doc_id="doc_1858",
                file_name="Revista1858.pdf",
            ),
            "score": 1.1,
        },
        {
            **_evidence(
                "O relato chama esses seres de habitantes de Saturno.",
                source_id="src_1869",
                doc_id="doc_1869",
                file_name="WEB-Revista-Espirita-1869.pdf",
            ),
            "score": 0.9,
        },
    ]

    assert retrieval._can_skip_cloud_vector_search(  # type: ignore[arg-type]
        candidates, ["vida", "saturno"]
    )


def test_chat_fallback_uses_multiple_full_passages_and_skips_index() -> None:
    service = ChatService(None, None, None, ResponseValidator())  # type: ignore[arg-type]
    evidences = [
        _evidence(
            "SATURNO, PLANETA vida no - mar. 1858, p. 109",
            source_id="src_index",
            doc_id="doc_index",
            file_name="indiceGeraldaRevistaEspirita.pdf",
            page=516,
        ),
        _evidence(
            "Em Saturno pergunta-se se seria possivel viver. O texto admite "
            "seres organizados para as condicoes de outros globos.",
            source_id="src_1858",
            doc_id="doc_1858",
            file_name="Revista1858.pdf",
            page=109,
        ),
        _evidence(
            "Esses seres diante de ti sao os habitantes de Saturno e vivem "
            "na atmosfera do planeta.",
            source_id="src_1869",
            doc_id="doc_1869",
            file_name="WEB-Revista-Espirita-1869.pdf",
            page=287,
        ),
    ]

    result = service._build_extractive_fallback(
        "Existe vida em Saturno?",
        evidences,  # type: ignore[arg-type]
        focus_terms=["vida", "saturno"],
        coverage_request=False,
        response_mode="chat",
    )

    assert len(result["sources"]) == 2
    assert all("indice" not in source["file_name"].lower() for source in result["sources"])
    assert "habitantes de Saturno" in result["answer"]
    assert "não se trata de uma menção isolada" in result["answer"]
    assert "resposta é afirmativa" in result["answer"]
    assert "cient" not in result["answer"].lower()


def test_chat_prompt_uses_spiritist_reading_and_multiple_passages() -> None:
    service = object.__new__(LLMService)
    evidences = [
        _evidence(
            "Em Saturno pergunta-se se seria possivel viver.",
            source_id="src_1858",
            doc_id="doc_1858",
            file_name="Revista1858.pdf",
        ),
        _evidence(
            "Esses seres sao os habitantes de Saturno.",
            source_id="src_1869",
            doc_id="doc_1869",
            file_name="WEB-Revista-Espirita-1869.pdf",
            page=287,
        ),
    ]

    prompt = service._build_user_prompt(  # type: ignore[arg-type]
        "Existe vida em Saturno?",
        evidences,
        focus_terms=["vida", "saturno"],
        coverage_request=False,
        response_mode="chat",
    )

    assert "perspectiva das obras espiritas" in prompt
    assert "Nao introduza ressalvas sobre comprovacao cientifica" in prompt
    assert "pelo menos 2 passagens" in prompt
    assert "nao pare na primeira citacao" in prompt


def test_chat_qa_uses_markdown_and_expands_source_target() -> None:
    service = ChatService(None, None, None, ResponseValidator())  # type: ignore[arg-type]
    evidences = [
        _evidence(
            f"A familia e tratada no aspecto {index} da doutrina espirita.",
            source_id=f"src_{index}",
            doc_id=f"doc_{index}",
            file_name=f"obra-{index}.pdf",
            page=index,
        )
        for index in range(1, 7)
    ]

    result = service._build_extractive_fallback(
        "Crie 5 perguntas e respostas sobre familia de acordo com as fontes",
        evidences,  # type: ignore[arg-type]
        focus_terms=["familia"],
        coverage_request=False,
        response_mode="chat",
    )

    assert len(result["sources"]) == 5
    assert len(result["suggested_qa"]) == 5
    assert result["answer"].startswith("### 1.")
    assert "\n\n### 5." in result["answer"]
    assert service._chat_source_target(
        "Crie 5 perguntas e respostas sobre familia", evidences, False
    ) == 5


def test_chat_qa_prompt_requires_more_than_two_passages_and_markdown() -> None:
    service = object.__new__(LLMService)
    evidences = [
        _evidence(
            f"Trecho {index} sobre familia.",
            source_id=f"src_{index}",
            doc_id=f"doc_{index}",
        )
        for index in range(1, 7)
    ]
    prompt = service._build_user_prompt(  # type: ignore[arg-type]
        "Crie 5 perguntas e respostas sobre familia",
        evidences,
        focus_terms=["familia"],
        coverage_request=False,
        response_mode="chat",
    )

    assert "Markdown legivel" in prompt
    assert "pelo menos 5 passagens" in prompt


def test_validator_preserves_conversational_answer() -> None:
    validator = ResponseValidator()
    evidence = _evidence("O texto menciona vida em Saturno.")
    result = validator.validate(
        {
            "not_found": False,
            "answer": "A fonte consultada menciona vida em Saturno.",
            "synopsis": "Vida em Saturno.",
            "claims": [
                {
                    "claim_id": "c1",
                    "text": "O texto menciona vida em Saturno.",
                    "citations": [
                        {"source_id": "src_1", "quote": "O texto menciona vida em Saturno."}
                    ],
                }
            ],
        },
        [evidence],
    )

    assert result["answer"] == "A fonte consultada menciona vida em Saturno."

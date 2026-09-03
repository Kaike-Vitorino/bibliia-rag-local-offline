from app.services.validation import ResponseValidator


def test_validator_discards_unknown_citations() -> None:
    validator = ResponseValidator()
    evidences = [
        {
            "source_id": "known",
            "chunk_id": "known",
            "doc_id": "doc",
            "file_name": "book.pdf",
            "file_path": "documents/book.pdf",
            "page_start": 1,
            "page_end": 1,
            "text": "Trecho comprovado e verificavel.",
        }
    ]
    result = validator.validate(
        {
            "not_found": False,
            "synopsis": "Resumo",
            "key_points": [],
            "suggested_qa": [],
            "claims": [
                {
                    "claim_id": "c1",
                    "text": "Claim sem fonte real",
                    "citations": [{"source_id": "invented", "quote": "x"}],
                }
            ],
        },
        evidences,
    )
    assert result["not_found"] is True
    assert result["claims"] == []

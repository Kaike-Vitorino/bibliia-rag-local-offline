from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import retrieval_service


def main() -> None:
    cases = json.loads(
        (Path(__file__).with_name("queries.json")).read_text(encoding="utf-8")
    )
    for case in cases:
        started = time.perf_counter()
        result = retrieval_service.retrieve(case["question"])
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(
            json.dumps(
                {
                    "question": case["question"],
                    "elapsed_ms": round(elapsed_ms, 2),
                    "lexical_candidates": result["lexical_candidates_count"],
                    "vector_candidates": result["vector_candidates_count"],
                    "final_chunks": result["final_chunks_count"],
                    "documents": sorted(
                        {item["file_name"] for item in result["evidences"]}
                    ),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()

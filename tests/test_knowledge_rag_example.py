from __future__ import annotations

from examples.knowledge_rag.demo import run_demo


def test_knowledge_rag_example_ingests_searches_evaluates_and_traces() -> None:
    result = run_demo()
    assert result["embedder"].startswith("hash:")
    assert result["ingest"]["documents"] == 3
    assert result["ingest"]["chunks"] >= 5
    assert result["hits"]
    assert "docs/refund.md" in {hit["source_uri"] for hit in result["hit_list"]}
    assert any(hit["kind"] == "rrf" for hit in result["hit_list"])
    assert "[1]" in result["context"]
    assert "docs/refund.md" in result["context"]
    assert "Refund Policy" in result["tool_output"]
    assert result["eval"]["metrics"]["hit_rate"] == 1.0
    assert result["eval"]["metrics"]["mrr"] == 1.0
    assert "retrieval" in result["eval_text"]
    assert result["trace_id"]
    assert {"retriever", "embedding", "index"} <= set(result["span_kinds"])
    assert "knowledge.query" in result["span_names"]
    assert "knowledge.ingest" in result["span_names"]

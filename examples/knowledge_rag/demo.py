"""Offline RAG demo: ingest, hybrid retrieval, tracing and retrieval evals.

Run:
    .venv/bin/python -m examples.knowledge_rag
    .venv/bin/python -m examples.knowledge_rag --embedder openai:text-embedding-3-small
"""

from __future__ import annotations

import argparse
from typing import Any

from fast_assistant import (
    Tracer,
    TraceStore,
    format_context,
    init_embedder,
)
from fast_assistant.knowledge import (
    Document,
    HashEmbedder,
    KnowledgeBase,
    MemoryIndex,
    RetrievalCase,
    SectionsChunker,
    embedder_signature,
    evaluate_kb,
)

from .corpus import DEMO_DOCUMENTS

QUESTION = "How long do I have to request a refund for a delivered order?"


def run_demo(embedder: Any | None = None) -> dict[str, Any]:
    """Ingest example docs, run hybrid RAG queries and evaluate retrieval."""
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    kb = KnowledgeBase(
        index=MemoryIndex(),
        embedder=embedder or HashEmbedder(dimensions=128),
        chunker=SectionsChunker(max_tokens=80, overlap=10),
        source="handbook",
    )
    try:
        with tracer.trace(
            "knowledge-rag", {"corpus": sorted(DEMO_DOCUMENTS)}
        ) as active:
            report = kb.ingest(
                [
                    Document.from_markdown(
                        uri=uri,
                        text=text,
                        metadata={"product": "northstar"},
                    )
                    for uri, text in DEMO_DOCUMENTS.items()
                ],
                source_id="handbook",
                replace=True,
            )
            hits = kb.search(QUESTION, top_k=3, hybrid=True)
            context = format_context(hits, max_chars=900)
            tool = kb.as_tool(
                name="search_handbook",
                description="Search the handbook and return passages with sources.",
                top_k=2,
                hybrid=True,
            )
            tool_output = tool.invoke({"query": "manager approval refund"})
            active.set_output({"hits": len(hits)})
        trace_summary = store.list_traces(limit=1)[0]
        detail = store.get_trace(trace_summary["id"])
        assert detail is not None
        span_kinds = sorted({str(span["kind"]) for span in detail["spans"]})
        span_names = sorted({str(span["name"]) for span in detail["spans"]})
        eval_report = evaluate_kb(
            kb,
            [
                RetrievalCase(
                    "refund days delivered",
                    ("docs/refund.md",),
                    name="refund",
                ),
                RetrievalCase(
                    "pods CrashLoopBackOff",
                    ("docs/runbook.md",),
                    name="kubernetes",
                ),
                RetrievalCase(
                    "GitLab merge request review",
                    ("docs/onboarding.md",),
                    name="gitlab",
                ),
            ],
            k=4,
            hybrid=True,
        )
        return {
            "embedder": embedder_signature(kb.embedder),
            "ingest": report.to_dict(),
            "documents": report.documents,
            "chunks": report.chunks,
            "hits": len(hits),
            "hit_list": [
                {
                    "source_uri": hit.source_uri,
                    "title": hit.title,
                    "heading": hit.heading,
                    "score": round(hit.score, 4),
                    "kind": hit.score_kind,
                }
                for hit in hits
            ],
            "top_source": hits[0].source_uri if hits else "",
            "context": context,
            "tool_output": str(tool_output),
            "trace_id": trace_summary["id"],
            "span_kinds": span_kinds,
            "span_names": span_names,
            "eval_hit_rate": eval_report.hit_rate,
            "eval": eval_report.to_dict(),
            "eval_text": eval_report.render(),
            "eval_report": eval_report.render(),
        }
    finally:
        kb.close()
        store.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="fast_assistant knowledge RAG demo")
    parser.add_argument(
        "--embedder",
        default=None,
        help=(
            "LangChain init_embeddings spec, e.g. "
            "openai:text-embedding-3-small (default: offline HashEmbedder)"
        ),
    )
    args = parser.parse_args(argv)
    embedder = init_embedder(args.embedder) if args.embedder else None
    result = run_demo(embedder)
    print(f"embedder: {result['embedder']}")
    print(f"ingest: {result['ingest']}")
    print("--- retrieved hits ---")
    for hit in result["hit_list"]:
        print(
            f"  - {hit['source_uri']} · {hit['heading'] or hit['title']} "
            f"({hit['kind']} {hit['score']})"
        )
    print("--- RAG context ---")
    print(result["context"])
    print("--- LangChain tool output (truncated) ---")
    print("  " + result["tool_output"][:300].replace("\n", "\n  "))
    print("--- retrieval evaluation ---")
    print(result["eval_text"])
    print("--- trace ---")
    print(
        f"trace={result['trace_id']} kinds={result['span_kinds']} "
        f"spans={result['span_names']}"
    )


if __name__ == "__main__":
    main()

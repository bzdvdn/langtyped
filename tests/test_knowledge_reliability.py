from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from fast_assistant import (
    CachingEmbedder,
    ConfigError,
    Document,
    HashEmbedder,
    InMemoryConnector,
    KnowledgeBase,
    KnowledgeIndexError,
    MemoryIndex,
    RawDocument,
    SectionsChunker,
    SourceError,
    SqliteEmbeddingCache,
    SqliteIndex,
    SyncJob,
    extract_document,
)
from fast_assistant.knowledge import cache_key


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_index_signature_guard_reset_and_deleted_documents(
    backend: str, tmp_path: Path
) -> None:
    index: Any
    if backend == "memory":
        index = MemoryIndex()
    else:
        index = SqliteIndex(tmp_path / "knowledge.db")
    chunker = SectionsChunker(max_tokens=50, overlap=5)
    kb = KnowledgeBase(index, HashEmbedder(32), chunker=chunker)
    assert kb.index.metadata()["embedder"] == "hash:32"
    kb.ingest(
        [
            Document.from_markdown(uri="a.md", text="# A\n\nRefund 30 days."),
            Document.from_markdown(uri="b.md", text="# B\n\nPods restart."),
        ],
        source_id="docs",
    )
    assert "chunker" in kb.index.metadata()

    # Same embedder with a different chunker cannot silently mix chunks.
    other_chunker = SectionsChunker(max_tokens=70, overlap=5)
    mismatched = KnowledgeBase(index, HashEmbedder(32), chunker=other_chunker)
    with pytest.raises(ConfigError, match="chunker"):
        mismatched.add_markdown("# C\n\nMore text.", uri="c.md")

    # Query-only construction with default chunker is fine.
    query_kb = KnowledgeBase(index, HashEmbedder(32))
    assert query_kb.search("refund", top_k=1, source_id="docs")

    # A different embedder is rejected until reset=True clears the index.
    with pytest.raises(ConfigError, match="embedder"):
        KnowledgeBase(index, HashEmbedder(64), chunker=chunker)
    reset_kb = KnowledgeBase(
        index,
        HashEmbedder(64),
        chunker=SectionsChunker(max_tokens=40, overlap=5),
        reset=True,
    )
    assert reset_kb.count() == 0
    assert reset_kb.index.metadata()["embedder"] == "hash:64"
    assert "chunker" not in reset_kb.index.metadata()
    reset_kb.add_markdown("# Refund\n\nWithin 30 days.", uri="refund.md")
    assert reset_kb.search("refund 30 days", top_k=1, source_id="default")

    removed = reset_kb.ingest([], source_id="default", replace=True)
    assert removed.deleted >= 1
    assert removed.deleted_documents == 1
    assert reset_kb.count() == 0


def test_sqlite_embedding_cache_persists_and_reuses_vectors(tmp_path: Path) -> None:
    class CountingEmbedder:
        signature = "counting"

        def __init__(self) -> None:
            self.calls = 0

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            return [[float(len(text))] for text in texts]

        def embed_query(self, text: str) -> list[float]:
            return [float(len(text))]

    cache_path = tmp_path / "embeddings.db"
    first = CountingEmbedder()
    with SqliteEmbeddingCache(cache_path) as cache:
        cached = CachingEmbedder(first, cache=cache)
        assert cached.embed_documents(["aa", "bbb"]) == [[2.0], [3.0]]
        assert first.calls == 1
        assert cache.count() == 2
        assert cached.embed_query("aa") == [2.0]
        assert cached.cache_hits == 1
        assert cache.get(cache_key("counting", "bbb")) == [3.0]
        assert cache.delete(cache_key("counting", "bbb")) is True
        assert cache.delete(cache_key("counting", "bbb")) is False
        assert cache.count() == 1

    second = CountingEmbedder()
    with SqliteEmbeddingCache(cache_path) as cache2:
        cached2 = CachingEmbedder(second, cache=cache2)
        # "aa" survived in SQLite; "bbb" was deleted and is recomputed.
        assert cached2.embed_documents(["aa", "bbb"]) == [[2.0], [3.0]]
        assert second.calls == 1
        assert cached2.cache_hits == 1
        assert cached2.cache_misses == 1
        cache2.clear()
        assert cache2.count() == 0
        cache2.close()
        with pytest.raises(KnowledgeIndexError, match="closed"):
            cache2.get("x")


def test_pdf_docx_xlsx_pptx_extraction() -> None:
    import docx
    import openpyxl
    import pptx
    from pypdf import PdfWriter
    from pypdf.generic import (
        DecodedStreamObject,
        DictionaryObject,
        NameObject,
    )

    # DOCX with heading, paragraph and table.
    doc = docx.Document()
    doc.add_heading("Refund Policy", level=1)
    doc.add_paragraph("Refunds within 30 days of delivery.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Limit"
    table.rows[0].cells[1].text = "200 USD"
    docx_buf = io.BytesIO()
    doc.save(docx_buf)
    docx_doc = extract_document(
        RawDocument(
            uri="docs/policy.docx",
            content_type=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
            data=docx_buf.getvalue(),
            metadata={"title": "Policy"},
        )
    )
    assert docx_doc.title == "Policy"
    assert any(section.heading == "Refund Policy" for section in docx_doc.sections)
    docx_text = docx_doc.to_text()
    assert "Refunds within 30 days" in docx_text
    assert "Limit | 200 USD" in docx_text

    # XLSX sheet rows become a section per worksheet.
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "Orders"
    sheet.append(["order", "status"])
    sheet.append([42, "refunded"])
    xlsx_buf = io.BytesIO()
    workbook.save(xlsx_buf)
    workbook.close()
    xlsx_doc = extract_document(
        RawDocument(
            uri="data/orders.xlsx",
            content_type=(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            ),
            data=xlsx_buf.getvalue(),
        )
    )
    assert xlsx_doc.sections[0].heading == "Orders"
    assert "42\trefunded" in xlsx_doc.sections[0].body

    # PPTX slides keep title as section heading and text frames as body.
    presentation = pptx.Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    assert slide.shapes.title is not None
    slide.shapes.title.text = "Pricing"
    body = slide.placeholders[1]
    body.text = "Refund within 30 days"
    pptx_buf = io.BytesIO()
    presentation.save(pptx_buf)
    pptx_doc = extract_document(
        RawDocument(
            uri="decks/pricing.pptx",
            content_type=(
                "application/vnd.openxmlformats-officedocument."
                "presentationml.presentation"
            ),
            data=pptx_buf.getvalue(),
        )
    )
    assert pptx_doc.sections[0].heading == "Pricing"
    assert "Refund within 30 days" in pptx_doc.sections[0].body

    # Minimal PDF with a real text content stream.
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 100 Td (Hello PDF refunds) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    pdf_buf = io.BytesIO()
    writer.write(pdf_buf)
    pdf_doc = extract_document(
        RawDocument(
            uri="docs/refund.pdf",
            content_type="application/pdf",
            data=pdf_buf.getvalue(),
        )
    )
    assert pdf_doc.title == "refund"
    assert pdf_doc.sections[0].heading == "Page 1"
    assert "Hello PDF refunds" in pdf_doc.sections[0].body
    assert pdf_doc.metadata["pages"] == 1


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_sync_job_ledger_records_success_failure_and_clears(
    backend: str, tmp_path: Path
) -> None:
    index: Any = (
        MemoryIndex() if backend == "memory" else SqliteIndex(tmp_path / "jobs.db")
    )
    kb = KnowledgeBase(
        index, HashEmbedder(32), chunker=SectionsChunker(max_tokens=50, overlap=5)
    )
    connector = InMemoryConnector(
        {"a.md": "# A\n\nbody for jobs", "b.md": "# B\n\nmore"},
        source_id="jobs",
    )
    report = kb.ingest_connector(connector)
    jobs = kb.sync_jobs("jobs")
    assert len(jobs) == 1
    job = jobs[0]
    assert isinstance(job, SyncJob)
    assert job.source_id == "jobs"
    assert job.connector == "InMemoryConnector"
    assert job.status == "success"
    assert job.documents == report.documents
    assert job.chunks == report.chunks
    assert job.changed == 2
    assert job.error is None
    assert job.started_at and job.finished_at and job.duration_ms >= 0
    payload = job.to_dict()
    assert payload["job_id"] == job.job_id
    assert payload["status"] == "success"

    class FailingConnector:
        source_id = "broken"

        async def fetch(self) -> list[Any]:
            raise SourceError("upstream down")

    with pytest.raises(SourceError, match="upstream down"):
        kb.ingest_connector(FailingConnector())
    failed = kb.sync_jobs("broken")
    assert len(failed) == 1
    assert failed[0].status == "error"
    assert "upstream down" in str(failed[0].error)
    assert kb.sync_jobs(limit=1) == kb.sync_jobs(limit=1)  # newest first
    assert len(kb.sync_jobs(limit=1)) == 1
    assert kb.sync_jobs("missing") == []
    with pytest.raises(ConfigError, match="limit"):
        kb.sync_jobs(limit=0)

    # Deleting a source clears its job history; reset clears everything.
    kb.delete_source("broken")
    assert kb.sync_jobs("broken") == []
    assert len(kb.sync_jobs("jobs")) == 1
    kb.index.reset()
    assert kb.sync_jobs() == []

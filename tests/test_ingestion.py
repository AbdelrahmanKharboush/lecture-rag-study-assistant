"""
اختبارات وحدة الاستخراج والتقسيم - Ingestion Tests (Member 10).

يتحقق هذا الملف من:
1. استخراج النص من PDF مع الحفاظ الصحيح على أرقام الصفحات واسم الملف.
2. تجاهل الصفحات الفارغة وتنظيف المسافات الزائدة.
3. عمل TextChunker بدقة مع التداخل (Overlap) والحفاظ على Metadata.
"""

from __future__ import annotations

import fitz  # PyMuPDF
import pytest

from src.config.models import PageDocument
from src.ingestion.chunker import TextChunker
from src.ingestion.pdf_extractor import PDFExtractor


def _create_sample_pdf_bytes(page_texts: list[str]) -> bytes:
    """دالة مساعدة لإنشاء ملف PDF حقيقي في الذاكرة لأغراض الاختبار."""
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_pdf_extractor_preserves_page_numbers_and_skips_empty_pages() -> None:
    """التأكد من حفظ رقم الصفحة الدقيق وتجاهل الصفحات الفارغة."""
    pdf_bytes = _create_sample_pdf_bytes(
        [
            "Lecture 1: Introduction to Information Retrieval and Vector Search.",
            "",  # صفحة فارغة يجب تجاهلها
            "Page 3 explains cosine similarity and document metadata tracking.",
        ]
    )

    extractor = PDFExtractor(min_page_chars=15)
    pages = extractor.extract_from_bytes(pdf_bytes, source_file="ir_lecture.pdf")

    assert len(pages) == 2
    assert pages[0].source_file == "ir_lecture.pdf"
    assert pages[0].page_number == 1
    assert pages[1].page_number == 3  # حافظ على رقم الصفحة الفعلي (3 وليس 2)
    assert pages[0].file_hash == pages[1].file_hash


def test_text_chunker_preserves_metadata_and_bounds(sample_pages: list[PageDocument]) -> None:
    """التأكد من أن المقاطع تحافظ على رقم الصفحة واسم الملف وتلتزم بالحد الأقصى."""
    chunker = TextChunker(chunk_size=90, chunk_overlap=20)
    chunks = chunker.chunk_pages(sample_pages)

    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.source_file == "ai_lecture_01.pdf"
        assert chunk.page_number in {1, 2}
        assert len(chunk.text) <= 90
        assert chunk.chunk_id


def test_text_chunker_rejects_invalid_overlap() -> None:
    """التأكد من رفض إعدادات overlap غير منطقية."""
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)

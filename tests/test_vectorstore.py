"""
اختبارات التضمين وقاعدة البيانات المتجهة - Vector Store Tests (Member 10).
"""

from __future__ import annotations

from unittest.mock import MagicMock

from src.config.models import TextChunk
from src.config.settings import Settings
from src.vectorstore.chroma_store import ChromaVectorStore
from src.vectorstore.embeddings import GeminiEmbeddingService


def test_embedding_service_batches_and_query(
    test_settings: Settings,
    mock_gemini_client: MagicMock,
) -> None:
    """التأكد من توليد Embeddings لدفعات المستندات وللسؤال باستخدام Mock Client."""
    service = GeminiEmbeddingService(
        settings=test_settings,
        client=mock_gemini_client,
        batch_size=2,
    )

    doc_vectors = service.embed_documents(["نص أول", "نص ثانٍ", "نص ثالث"])
    assert len(doc_vectors) == 3
    assert len(doc_vectors[0]) == 8

    query_vector = service.embed_query("ما هي آلية الانتباه الذاتي؟")
    assert len(query_vector) == 8


def test_chroma_store_upsert_search_list_and_delete(
    test_settings: Settings,
    sample_chunks: list[TextChunk],
) -> None:
    """اختبار دورة الحياة الكاملة داخل ChromaDB: تخزين، بحث، استعراض، وحذف."""
    store = ChromaVectorStore(settings=test_settings)
    vectors = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]

    added = store.add_chunks(sample_chunks, vectors)
    assert added == 2
    assert store.file_exists("hash_nlp") is True

    # البحث بمتجه مطابق للمقطع الأول
    results = store.search(
        query_embedding=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        top_k=1,
        source_files=["nlp_lec3.pdf"],
        min_score=0.8,
    )
    assert len(results) == 1
    assert results[0].chunk.page_number == 4
    assert results[0].similarity_score >= 0.99

    # التحقق من قائمة الملفات المفهرسة ثم الحذف
    indexed = store.list_indexed_files()
    assert len(indexed) == 1
    assert indexed[0].source_file == "nlp_lec3.pdf"
    assert indexed[0].pages == [4, 7]

    store.delete_source_file("nlp_lec3.pdf")
    assert store.list_indexed_files() == []

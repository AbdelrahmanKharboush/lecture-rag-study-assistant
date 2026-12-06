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


def test_per_session_isolation_and_cleanup(
    test_settings: Settings,
    sample_chunks: list[TextChunk],
    tmp_path,
) -> None:
    """التأكد من عزل بيانات كل مستخدم في جلسته الخاصة وتنظيف الملفات المؤقتة عند المسح."""
    session_a_dir = tmp_path / "session_a"
    session_b_dir = tmp_path / "session_b"

    store_a = ChromaVectorStore(
        collection_name="askme_session_user_a",
        settings=test_settings,
        use_ephemeral=True,
        session_temp_dir=session_a_dir,
    )
    store_b = ChromaVectorStore(
        collection_name="askme_session_user_b",
        settings=test_settings,
        use_ephemeral=True,
        session_temp_dir=session_b_dir,
    )

    vectors = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]

    # المستخدم A يرفع ملفاته في جلسته
    store_a.add_chunks(sample_chunks, vectors)
    temp_file_a = session_a_dir / "nlp_lec3.pdf"
    temp_file_a.write_bytes(b"%PDF-1.4 dummy")

    # المستخدم B يجب أن يبدأ بمساحة فارغة تماماً ولا يرى ملفات A
    assert len(store_a.list_indexed_files()) == 1
    assert store_b.list_indexed_files() == []
    assert store_b.search(query_embedding=vectors[0], top_k=3) == []

    # المستخدم B يرفع ملفه الخاص
    chunk_b = TextChunk(
        chunk_id="b_only_p1_c0",
        text="محاضرة خاصة بالمستخدم الثاني فقط.",
        source_file="user_b_lec.pdf",
        page_number=1,
        chunk_index=0,
        file_hash="hash_b",
    )
    store_b.add_chunks([chunk_b], [vectors[0]])

    # مسح جلسة A ينظف بياناته وملفاته المؤقتة دون المساس بجلسة B
    store_a.clear_session()
    assert store_a.list_indexed_files() == []
    assert not temp_file_a.exists()
    assert len(store_b.list_indexed_files()) == 1
    assert store_b.list_indexed_files()[0].source_file == "user_b_lec.pdf"

    # تنظيف جلسة B في نهاية الاختبار
    store_b.clear_session()
    assert store_b.list_indexed_files() == []

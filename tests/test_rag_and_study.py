"""
اختبارات محرك RAG ومنع الهلوسة وأدوات المذاكرة - RAG & Study Tools Tests (Member 10).
"""

from __future__ import annotations

from unittest.mock import MagicMock

from src.config.models import SummaryMode, TextChunk
from src.config.settings import Settings
from src.rag.prompts import NO_ANSWER_MESSAGE
from src.rag.rag_engine import RAGEngine
from src.study_tools.mcq_generator import MCQGenerator
from src.study_tools.summarizer import LectureSummarizer
from src.vectorstore.chroma_store import ChromaVectorStore
from src.vectorstore.embeddings import GeminiEmbeddingService


def test_rag_engine_returns_grounded_answer_with_citations(
    test_settings: Settings,
    sample_chunks: list[TextChunk],
    mock_gemini_client: MagicMock,
) -> None:
    """التأكد من إرجاع إجابة موثّقة مع المصادر وأرقام الصفحات عند وجود مقاطع متشابهة."""
    store = ChromaVectorStore(settings=test_settings)
    emb_service = GeminiEmbeddingService(settings=test_settings, client=mock_gemini_client)

    vectors = emb_service.embed_documents([c.text for c in sample_chunks])
    store.add_chunks(sample_chunks, vectors)

    rag = RAGEngine(
        embedding_service=emb_service,
        vector_store=store,
        settings=test_settings,
        client=mock_gemini_client,
    )
    result = rag.answer_question("ما الآلية التي يعتمد عليها Transformer؟")

    assert result.is_grounded is True
    assert len(result.citations) >= 1
    assert result.citations[0].source_file == "nlp_lec3.pdf"


def test_rag_engine_refuses_when_no_relevant_chunks(
    test_settings: Settings,
    mock_gemini_client: MagicMock,
) -> None:
    """اختبار منع الهلوسة: عندما لا توجد مقاطع مطابقة يجب رفض الإجابة بدون استدعاء التوليد."""
    empty_store = ChromaVectorStore(settings=test_settings)
    emb_service = GeminiEmbeddingService(settings=test_settings, client=mock_gemini_client)

    rag = RAGEngine(
        embedding_service=emb_service,
        vector_store=empty_store,
        settings=test_settings,
        client=mock_gemini_client,
    )
    result = rag.answer_question("ما هي عاصمة المريخ في سنة 3000؟")

    assert result.is_grounded is False
    assert result.citations == []
    assert result.answer == NO_ANSWER_MESSAGE
    mock_gemini_client.models.generate_content.assert_not_called()


def test_mcq_generator_and_summarizer(
    test_settings: Settings,
    sample_chunks: list[TextChunk],
    mock_gemini_client: MagicMock,
) -> None:
    """التأكد من عمل مولّد الأسئلة والملخصات بشكل متكامل مع ChromaDB."""
    store = ChromaVectorStore(settings=test_settings)
    emb_service = GeminiEmbeddingService(settings=test_settings, client=mock_gemini_client)
    store.add_chunks(sample_chunks, emb_service.embed_documents([c.text for c in sample_chunks]))

    mcq_gen = MCQGenerator(
        embedding_service=emb_service,
        vector_store=store,
        settings=test_settings,
        client=mock_gemini_client,
    )
    mcq_set = mcq_gen.generate_mcqs(source_file="nlp_lec3.pdf", num_questions=1)
    assert len(mcq_set.questions) == 1
    assert len(mcq_set.questions[0].options) == 4
    assert mcq_set.questions[0].page_number == 4

    summarizer = LectureSummarizer(
        vector_store=store,
        client=mock_gemini_client,
        settings=test_settings,
    )
    summary = summarizer.summarize_lecture("nlp_lec3.pdf", mode=SummaryMode.KEY_POINTS)
    assert summary.source_files == ["nlp_lec3.pdf"]
    assert summary.covered_pages == [4, 7]
    assert summary.content_markdown


def test_load_streamlit_secrets_fallback(monkeypatch, tmp_path) -> None:
    """التأكد من قراءة GEMINI_API_KEY و GEMINI_CHAT_MODEL من st.secrets عند غياب .env."""
    import os
    import sys
    from types import SimpleNamespace

    from src.config.settings import load_streamlit_secrets_into_env

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_CHAT_MODEL", raising=False)

    fake_st = SimpleNamespace(
        secrets={
            "GEMINI_API_KEY": "cloud-secret-key",
            "GEMINI_CHAT_MODEL": "gemini-3.5-flash-lite",
        }
    )
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)

    load_streamlit_secrets_into_env(env_file=tmp_path / "nonexistent.env")

    assert os.environ.get("GEMINI_API_KEY") == "cloud-secret-key"
    assert os.environ.get("GEMINI_CHAT_MODEL") == "gemini-3.5-flash-lite"

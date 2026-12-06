"""
نقطة الدخول الرئيسية لتطبيق Streamlit (Member 9).

طريقة التشغيل من مجلد المشروع الرئيسي:
    streamlit run src/ui/app.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

# ضمان توافق sqlite3 مع ChromaDB على Linux (Streamlit Community Cloud) قبل أي استيراد
if sys.platform.startswith("linux") and sqlite3.sqlite_version_info < (3, 35, 0):
    try:
        __import__("pysqlite3")
        sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
    except ImportError:
        pass

import streamlit as st

# ضمان إضافة جذر المشروع إلى PYTHONPATH عند التشغيل المباشر عبر Streamlit
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import Settings, get_settings  # noqa: E402
from src.rag.rag_engine import RAGEngine  # noqa: E402
from src.study_tools.mcq_generator import MCQGenerator  # noqa: E402
from src.study_tools.summarizer import LectureSummarizer  # noqa: E402
from src.ui.components.chat_tab import render_chat_tab  # noqa: E402
from src.ui.components.sidebar import render_sidebar  # noqa: E402
from src.ui.components.study_tabs import render_mcq_tab, render_summary_tab  # noqa: E402
from src.vectorstore.chroma_store import ChromaVectorStore  # noqa: E402
from src.vectorstore.embeddings import GeminiEmbeddingService  # noqa: E402


@st.cache_resource
def init_services(
    _settings: Settings,
) -> tuple[GeminiEmbeddingService, ChromaVectorStore, RAGEngine, MCQGenerator, LectureSummarizer]:
    """تهيئة الخدمات المشتركة مرة واحدة وحفظها في الذاكرة لتسريع الواجهة."""
    embedding_service = GeminiEmbeddingService(settings=_settings)
    vector_store = ChromaVectorStore(settings=_settings)
    rag_engine = RAGEngine(
        embedding_service=embedding_service,
        vector_store=vector_store,
        settings=_settings,
    )
    mcq_generator = MCQGenerator(
        embedding_service=embedding_service,
        vector_store=vector_store,
        settings=_settings,
    )
    summarizer = LectureSummarizer(
        vector_store=vector_store,
        client=embedding_service.client,
        settings=_settings,
    )
    return embedding_service, vector_store, rag_engine, mcq_generator, summarizer


def inject_rtl_styles() -> None:
    """تنسيق مريح للقراءة باللغة العربية (RTL) داخل Streamlit."""
    st.markdown(
        """
        <style>
            .stApp { direction: rtl; text-align: right; }
            .stChatMessage { direction: rtl; text-align: right; }
            .stMarkdown, .stTextInput, .stSelectbox { direction: rtl; text-align: right; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """الدالة الرئيسية لتشغيل واجهة المساعد الدراسي الذكي."""
    st.set_page_config(
        page_title="المساعد الدراسي الذكي للمحاضرات | Lecture RAG",
        page_icon="🎓",
        layout="wide",
    )
    inject_rtl_styles()

    st.title("🎓 المساعد الدراسي الذكي للمحاضرات (Lecture RAG Study Assistant)")
    st.caption("اسأل محاضراتك بدقة، احصل على أرقام الصفحات، تدرّب على MCQs، ولخّص دروسك بسهولة.")

    settings = get_settings()
    if not settings.gemini_api_key:
        st.error(
            "⚠️ مفتاح `GEMINI_API_KEY` غير مضبوط! "
            "أضفه في ملف `.env` محلياً أو داخل **Settings → Secrets** على Streamlit Community Cloud ثم أعد تشغيل التطبيق."
        )
        st.stop()

    embedding_service, vector_store, rag_engine, mcq_generator, summarizer = init_services(settings)
    selected_files = render_sidebar(settings, embedding_service, vector_store)
    all_indexed_names = [f.source_file for f in vector_store.list_indexed_files()]

    tab_chat, tab_mcq, tab_summary = st.tabs(
        ["💬 المحادثة والمصادر", "📝 أسئلة تدريبية (MCQs)", "📑 ملخصات المذاكرة"]
    )

    with tab_chat:
        render_chat_tab(rag_engine=rag_engine, selected_files=selected_files)

    with tab_mcq:
        render_mcq_tab(mcq_generator=mcq_generator, available_files=all_indexed_names)

    with tab_summary:
        render_summary_tab(summarizer=summarizer, available_files=all_indexed_names)


if __name__ == "__main__":
    main()

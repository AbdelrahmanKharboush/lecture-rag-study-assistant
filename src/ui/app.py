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
    """تنسيق مريح للقراءة باللغة العربية (RTL) ومتجاوب بالكامل مع شاشات الهاتف (Portrait Mode)."""
    st.markdown(
        """
        <style>
            /* --- تنسيق RTL العام ومنع التمرير الأفقي --- */
            html, body, .stApp, [data-testid="stAppViewContainer"] {
                overflow-x: hidden !important;
            }
            .stApp {
                direction: rtl;
                text-align: right;
            }
            .stChatMessage,
            .stMarkdown,
            .stTextInput,
            .stSelectbox,
            .stMultiSelect,
            .stRadio,
            [data-testid="stExpander"] {
                direction: rtl;
                text-align: right;
                overflow-wrap: anywhere;
                word-break: break-word;
            }
            .stMarkdown table {
                display: block;
                max-width: 100%;
                overflow-x: auto;
            }

            /* --- تحسين تجاوب الواجهة للهواتف في الوضع الطولي (Portrait Mode) --- */
            @media (max-width: 768px) {
                /* تقليل الهوامش الجانبية وضبط الهامش العلوي لمنع التداخل مع شريط Streamlit */
                .block-container,
                [data-testid="stMainBlockContainer"] {
                    padding-top: 3.25rem !important;
                    padding-bottom: 4.5rem !important;
                    padding-left: 0.75rem !important;
                    padding-right: 0.75rem !important;
                    max-width: 100% !important;
                }

                /* تصغير العناوين تلقائياً ومنع قصّها أو تداخلها مع الأيقونات */
                h1 {
                    font-size: 1.5rem !important;
                    line-height: 1.35 !important;
                    margin-bottom: 0.35rem !important;
                    word-break: break-word !important;
                }
                h2 {
                    font-size: 1.2rem !important;
                    line-height: 1.35 !important;
                }
                h3 {
                    font-size: 1.05rem !important;
                    line-height: 1.35 !important;
                }

                /* التفاف الأعمدة رأسياً بعرض 100% في المحتوى الرئيسي بدلاً من انضغاطها */
                [data-testid="stMain"] [data-testid="stHorizontalBlock"],
                .main [data-testid="stHorizontalBlock"] {
                    flex-direction: column !important;
                    flex-wrap: wrap !important;
                    gap: 0.65rem !important;
                }
                [data-testid="stMain"] [data-testid="stColumn"],
                [data-testid="stMain"] [data-testid="column"],
                .main [data-testid="stColumn"],
                .main [data-testid="column"] {
                    width: 100% !important;
                    flex: 1 1 100% !important;
                    min-width: 100% !important;
                }

                /* إبقاء صفوف ملفات الشريط الجانبي متراصفة بأناقة */
                [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
                    flex-direction: row !important;
                    align-items: center !important;
                    gap: 0.4rem !important;
                }

                /* جعل الأزرار بعرض كامل ومناسبة للضغط باللمس */
                [data-testid="stMain"] .stButton > button,
                [data-testid="stMain"] .stDownloadButton > button {
                    width: 100% !important;
                    min-height: 2.75rem !important;
                    font-size: 0.95rem !important;
                    padding: 0.5rem 0.75rem !important;
                }

                /* ضبط التبويبات لتناسب عرض الهاتف بدون تمرير أفقي */
                [data-baseweb="tab-list"] {
                    gap: 0.25rem !important;
                    flex-wrap: wrap !important;
                    justify-content: space-between !important;
                }
                [data-baseweb="tab"] {
                    flex: 1 1 auto !important;
                    padding: 0.45rem 0.55rem !important;
                    font-size: 0.85rem !important;
                    min-height: 2.4rem !important;
                    justify-content: center !important;
                }
                [data-baseweb="tab"] p {
                    font-size: 0.85rem !important;
                    white-space: nowrap !important;
                }

                /* ضبط رسائل المحادثة وحقل الإدخال */
                [data-testid="stChatMessage"] {
                    padding: 0.65rem 0.75rem !important;
                    gap: 0.5rem !important;
                    font-size: 0.94rem !important;
                    max-width: 100% !important;
                }
                [data-testid="stChatInput"] {
                    padding-left: 0.25rem !important;
                    padding-right: 0.25rem !important;
                }

                /* ضبط مقاييس النتائج وبطاقات المصادر */
                [data-testid="stMetricValue"] {
                    font-size: 1.5rem !important;
                }
                [data-testid="stExpander"] summary {
                    font-size: 0.9rem !important;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """الدالة الرئيسية لتشغيل واجهة تطبيق AskMe."""
    st.set_page_config(
        page_title="AskMe — مساعدك الدراسي الذكي",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="auto",
    )
    inject_rtl_styles()

    settings = get_settings()
    st.title(f"🎓 {settings.app_title}")
    st.caption(
        "اسأل محاضراتك بدقة، احصل على أرقام الصفحات والمصادر، تدرّب على أسئلة MCQs، ولخّص دروسك في ثوانٍ."
    )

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
        ["💬 المحادثة", "📝 أسئلة (MCQs)", "📑 الملخصات"]
    )

    with tab_chat:
        render_chat_tab(rag_engine=rag_engine, selected_files=selected_files)

    with tab_mcq:
        render_mcq_tab(mcq_generator=mcq_generator, available_files=all_indexed_names)

    with tab_summary:
        render_summary_tab(summarizer=summarizer, available_files=all_indexed_names)


if __name__ == "__main__":
    main()

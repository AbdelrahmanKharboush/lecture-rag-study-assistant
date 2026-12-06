"""
مكوّن الشريط الجانبي - Sidebar (Member 9).

المسؤوليات:
1. رفع ملف واحد أو عدة ملفات PDF للمحاضرات.
2. تنفيذ خط المعالجة: PDFExtractor -> TextChunker -> GeminiEmbeddingService -> ChromaVectorStore.
3. عرض قائمة الملفات المفهرسة مع عدد الصفحات والمقاطع، وزر حذف ملف، وفلتر اختيار المحاضرات للبحث.
"""

from __future__ import annotations

import streamlit as st

from src.config.settings import Settings
from src.ingestion.chunker import TextChunker
from src.ingestion.pdf_extractor import PDFExtractor
from src.vectorstore.chroma_store import ChromaVectorStore
from src.vectorstore.embeddings import GeminiEmbeddingService


def _clear_store_safely(vector_store: ChromaVectorStore) -> None:
    """تنظيف الجلسة بأمان مع دعم التوافق الخلفي."""
    if hasattr(vector_store, "clear_session"):
        vector_store.clear_session()
    else:
        for indexed in vector_store.list_indexed_files():
            vector_store.delete_source_file(indexed.source_file)


def render_sidebar(
    settings: Settings,
    embedding_service: GeminiEmbeddingService,
    vector_store: ChromaVectorStore,
) -> list[str]:
    """
    عرض الشريط الجانبي وإرجاع قائمة أسماء الملفات المختارة لفلترة البحث.

    Returns:
        قائمة أسماء ملفات المحاضرات المحددة (فارغة تعني البحث في جميع المحاضرات).
    """
    with st.sidebar:
        st.header("📚 مكتبة AskMe")
        st.caption("🔒 جلستك معزولة وخاصة بك فقط — لا يرى أي مستخدم آخر ملفاتك.")

        uploader_version = st.session_state.get("uploader_version", 0)
        uploaded_files = st.file_uploader(
            "ارفع ملفات المحاضرات (PDF)",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{uploader_version}",
            help="يتم استخراج النصوص وحفظ أرقام الصفحات في جلستك الخاصة فقط.",
        )

        if uploaded_files and st.button("🚀 معالجة وفهرسة الملفات", use_container_width=True):
            extractor = PDFExtractor()
            chunker = TextChunker(
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )

            progress = st.progress(0.0)
            for idx, uploaded in enumerate(uploaded_files, start=1):
                try:
                    file_bytes = uploaded.getvalue()
                    file_hash = extractor.compute_file_hash(file_bytes)

                    if vector_store.file_exists(file_hash):
                        st.info(f"الملف '{uploaded.name}' مفهرس مسبقاً.")
                    else:
                        with st.spinner(f"جاري معالجة {uploaded.name}..."):
                            pages = extractor.extract_from_bytes(
                                file_bytes, source_file=uploaded.name
                            )
                            if not pages:
                                st.warning(
                                    f"لم يتم استخراج نص كافٍ من '{uploaded.name}' (قد يكون ملف صور)."
                                )
                            else:
                                chunks = chunker.chunk_pages(pages)
                                vectors = embedding_service.embed_documents([c.text for c in chunks])
                                count = vector_store.add_chunks(chunks, vectors)
                                st.success(
                                    f"تمت فهرسة '{uploaded.name}' ({len(pages)} صفحة، {count} مقطع)."
                                )
                except Exception as exc:  # noqa: BLE001
                    st.error(
                        f"❌ تعذّرت معالجة أو فهرسة الملف '{uploaded.name}'. "
                        f"تفاصيل الخطأ: {exc}"
                    )
                progress.progress(idx / len(uploaded_files))

        st.divider()
        st.subheader("🗂️ الملفات المفهرسة")
        indexed_files = vector_store.list_indexed_files()

        if not indexed_files:
            st.caption("لا توجد محاضرات مفهرسة بعد. ارفع ملف PDF للبدء.")
            return []

        all_names = [info.source_file for info in indexed_files]
        selected_files = st.multiselect(
            "فلترة البحث حسب المحاضرة:",
            options=all_names,
            default=all_names,
        )

        # عرض إحصائيات كل ملف وزر حذفه
        for info in indexed_files:
            col1, col2 = st.columns([4, 1], vertical_alignment="center")
            with col1:
                st.caption(
                    f"📄 **{info.source_file}** — {len(info.pages)} صفحة ({info.total_chunks} مقطع)"
                )
            with col2:
                if st.button(
                    "🗑️",
                    key=f"del_{info.source_file}",
                    help="حذف المحاضرة",
                    use_container_width=True,
                ):
                    vector_store.delete_source_file(info.source_file)
                    if not vector_store.list_indexed_files():
                        _clear_store_safely(vector_store)
                        st.session_state["chat_messages"] = []
                        st.session_state.pop("current_mcq_set", None)
                        st.session_state.pop("current_summary", None)
                    st.rerun()

        st.divider()
        if st.button(
            "🧹 مسح جميع ملفات الجلسة",
            use_container_width=True,
            help="حذف جميع المحاضرات المفهرسة والملفات المؤقتة في جلستك الحالية.",
        ):
            _clear_store_safely(vector_store)
            st.session_state["chat_messages"] = []
            st.session_state.pop("current_mcq_set", None)
            st.session_state.pop("current_summary", None)
            st.session_state["uploader_version"] = uploader_version + 1
            st.rerun()

        return selected_files

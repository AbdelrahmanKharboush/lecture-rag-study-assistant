"""
مكوّن تبويب المحادثة الذكية وعرض المصادر - Chat Tab (Member 9).

المسؤوليات:
1. عرض سجل المحادثة بين الطالب والمساعد باستخدام `st.chat_message`.
2. إرسال السؤال إلى `RAGEngine` مع قائمة الملفات المفلترة.
3. عرض المصادر وأرقام الصفحات والمقتطفات الداعمة بشكل أنيق وقابل للطي (`st.expander`).
"""

from __future__ import annotations

import streamlit as st

from src.rag.rag_engine import RAGEngine


def render_chat_tab(rag_engine: RAGEngine, selected_files: list[str]) -> None:
    """عرض تبويب المحادثة الدراسية الموثّقة بالمصادر."""
    st.subheader("💬 اسأل AskMe من محاضراتك")

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    col_info, col_clear = st.columns([4, 1], vertical_alignment="center")
    with col_info:
        if selected_files:
            st.caption(f"نطاق البحث الحالي: {', '.join(selected_files)}")
        else:
            st.caption("ارفع محاضرة واحدة على الأقل من الشريط الجانبي للبدء.")
    with col_clear:
        if st.button("مسح المحادثة", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    # عرض الرسائل السابقة
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            citations = message.get("citations", [])
            if citations:
                with st.expander(f"📌 المصادر وأرقام الصفحات ({len(citations)})"):
                    for cite in citations:
                        st.markdown(
                            f"- **{cite['source_file']}** — صفحة **{cite['page_number']}**\n"
                            f"  > {cite['excerpt']}"
                        )

    # استقبال سؤال جديد من الطالب
    if prompt := st.chat_input("اسأل AskMe أي سؤال من محتوى محاضراتك..."):
        if not selected_files:
            st.warning("يرجى رفع وفهرسة محاضرة واحدة على الأقل قبل طرح الأسئلة.")
            return

        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("جاري البحث في المحاضرات وصياغة الإجابة..."):
                history_payload = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.chat_messages[:-1]
                ]
                result = rag_engine.answer_question(
                    question=prompt,
                    source_files=selected_files,
                    chat_history=history_payload,
                )

            st.markdown(result.answer)

            serialized_citations = [c.model_dump() for c in result.citations]
            if serialized_citations:
                with st.expander(f"📌 المصادر وأرقام الصفحات ({len(serialized_citations)})"):
                    for cite in serialized_citations:
                        st.markdown(
                            f"- **{cite['source_file']}** — صفحة **{cite['page_number']}**\n"
                            f"  > {cite['excerpt']}"
                        )

        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "citations": serialized_citations,
            }
        )

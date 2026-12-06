"""
مكوّن تبويبات المذاكرة التفاعلية: الأسئلة التدريبية (MCQs) والملخصات (Member 9).

TODO (Member 9):
- إضافة زر تصدير الملخص والأسئلة كملف Markdown جاهز للطباعة أو المراجعة.
- تحسين عرض الدرجة النهائية للاختبار مع مؤشر أداء مرئي.
"""

from __future__ import annotations

import streamlit as st

from src.config.models import MCQSet, SummaryMode
from src.study_tools.mcq_generator import MCQGenerator
from src.study_tools.summarizer import LectureSummarizer


def render_mcq_tab(mcq_generator: MCQGenerator, available_files: list[str]) -> None:
    """عرض تبويب توليد وحل أسئلة الاختيار من متعدد (MCQs)."""
    st.subheader("📝 اختبر نفسك مع AskMe (أسئلة اختيار من متعدد)")

    if not available_files:
        st.info("ارفع محاضرة واحدة على الأقل لتوليد أسئلة تدريبية.")
        return

    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        chosen_file = st.selectbox("اختر المحاضرة:", options=available_files, key="mcq_file")
    with col2:
        num_q = st.number_input("عدد الأسئلة:", min_value=1, max_value=15, value=5, step=1)
    with col3:
        difficulty = st.selectbox("الصعوبة:", options=["سهل", "متوسط", "متقدم"], index=1)

    topic_focus = st.text_input(
        "موضوع محدد للتركيز عليه (اختياري):",
        placeholder="مثال: خوارزمية Backpropagation أو الفصل الثاني...",
    )

    if st.button("✨ توليد الأسئلة التدريبية", type="primary", use_container_width=True):
        with st.spinner("جاري إعداد الأسئلة من محتوى المحاضرة..."):
            mcq_set = mcq_generator.generate_mcqs(
                source_file=chosen_file,
                num_questions=int(num_q),
                difficulty=difficulty,
                topic_focus=topic_focus,
            )
            st.session_state["current_mcq_set"] = mcq_set
            st.session_state["mcq_submitted"] = False

    mcq_set: MCQSet | None = st.session_state.get("current_mcq_set")
    if not mcq_set or not mcq_set.questions:
        return

    st.divider()
    user_answers: dict[int, int] = {}

    for idx, q in enumerate(mcq_set.questions, start=1):
        st.markdown(f"**س{idx}: {q.question}**")
        selected = st.radio(
            f"اختر إجابة السؤال {idx}:",
            options=list(range(len(q.options))),
            format_func=lambda opt_i, opts=q.options: opts[opt_i],
            index=None,
            key=f"mcq_ans_{idx}",
            label_visibility="collapsed",
        )
        if selected is not None:
            user_answers[idx] = selected
        st.write("")

    if st.button("✅ تصحيح الإجابات وعرض التفسير", use_container_width=True):
        st.session_state["mcq_submitted"] = True

    if st.session_state.get("mcq_submitted"):
        score = 0
        st.divider()
        for idx, q in enumerate(mcq_set.questions, start=1):
            chosen = user_answers.get(idx)
            correct = q.correct_option_index
            if chosen == correct:
                score += 1
                st.success(
                    f"س{idx}: إجابة صحيحة! — المصدر: {q.source_file} (ص {q.page_number})\n\n"
                    f"**التفسير:** {q.explanation}"
                )
            else:
                st.error(
                    f"س{idx}: الإجابة الصحيحة هي: **{q.options[correct]}** — "
                    f"المصدر: {q.source_file} (ص {q.page_number})\n\n"
                    f"**التفسير:** {q.explanation}"
                )
        st.metric("النتيجة النهائية", f"{score} / {len(mcq_set.questions)}")


def render_summary_tab(summarizer: LectureSummarizer, available_files: list[str]) -> None:
    """عرض تبويب إنشاء الملخصات الدراسية المركزة."""
    st.subheader("📑 ملخصات AskMe المركّزة للمذاكرة")

    if not available_files:
        st.info("ارفع محاضرة واحدة على الأقل لإنشاء ملخص دراسي.")
        return

    col1, col2 = st.columns([3, 2])
    with col1:
        chosen_file = st.selectbox("اختر المحاضرة للتلخيص:", options=available_files, key="sum_file")
    with col2:
        mode = st.selectbox(
            "نمط الملخص:",
            options=list(SummaryMode),
            format_func=lambda m: m.value,
        )

    if st.button("🧠 إنشاء الملخص", type="primary", use_container_width=True):
        with st.spinner("جاري تحليل المحاضرة وإنشاء الملخص..."):
            summary = summarizer.summarize_lecture(source_file=chosen_file, mode=mode)
            st.session_state["current_summary"] = summary

    summary = st.session_state.get("current_summary")
    if summary:
        st.divider()
        st.markdown(f"### {summary.title}")
        if summary.covered_pages:
            st.caption(
                f"الصفحات المغطاة: ص {min(summary.covered_pages)} إلى ص {max(summary.covered_pages)}"
            )
        st.markdown(summary.content_markdown)
        st.download_button(
            label="⬇️ تحميل الملخص (Markdown)",
            data=summary.content_markdown,
            file_name=f"summary_{chosen_file}.md",
            mime="text/markdown",
            use_container_width=True,
        )

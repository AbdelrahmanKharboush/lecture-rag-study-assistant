"""
مولّد الملخصات الدراسية المركّزة - Lecture Summarizer (Member 8).

المسؤوليات الأساسية لـ Member 8:
1. إنشاء ملخصات مركزة للمذاكرة بثلاثة أنماط (نقاط رئيسية، ملخص شامل، مصطلحات وتعريفات).
2. توثيق أرقام الصفحات `[ص X]` بجانب كل فكرة رئيسية ليسهل على الطالب مراجعة الشريحة الأصلية.
3. التعامل الذكي مع المحاضرات الطويلة عبر تقسيمها إلى مجموعات وتلخيصها (Map-Reduce) عند تجاوز الحد.
"""

from __future__ import annotations

from google import genai
from google.genai import types

from src.config.models import StudySummary, SummaryMode, TextChunk
from src.config.settings import Settings, get_settings
from src.vectorstore.chroma_store import ChromaVectorStore


class LectureSummarizer:
    """فئة مسؤولة عن توليد ملخصات دراسية منظّمة بصيغة Markdown من المحاضرات."""

    MODE_INSTRUCTIONS: dict[SummaryMode, str] = {
        SummaryMode.KEY_POINTS: (
            "لخّص المحتوى في نقاط رئيسية مركّزة وسريعة للمراجعة قبل الامتحان، "
            "مع إبراز الأفكار الجوهرية والخطوات المهمة."
        ),
        SummaryMode.DETAILED: (
            "أنشئ ملخصاً دراسياً شاملاً ومنظّماً بعناوين فرعية، يشرح المفاهيم والعلاقات "
            "والأمثلة الأساسية الواردة في المحاضرة بدقة."
        ),
        SummaryMode.GLOSSARY: (
            "استخرج قائمة بأهم المصطلحات والمفاهيم والتعريفات العلمية الواردة في المحاضرة "
            "في صورة جدول أو قائمة واضحة (المصطلح: التعريف الدقيق من المحاضرة)."
        ),
    }

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        client: genai.Client,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_store = vector_store
        self.client = client

    @staticmethod
    def _format_chunks(chunks: list[TextChunk], max_chars: int = 24000) -> str:
        """تجهيز نص المقاطع مع وسم أرقام الصفحات."""
        parts: list[str] = []
        total_len = 0
        for chunk in chunks:
            block = f"[ص {chunk.page_number}]\n{chunk.text}\n"
            if total_len + len(block) > max_chars:
                break
            parts.append(block)
            total_len += len(block)
        return "\n".join(parts)

    def summarize_lecture(
        self,
        source_file: str,
        mode: SummaryMode = SummaryMode.KEY_POINTS,
        page_range: tuple[int, int] | None = None,
    ) -> StudySummary:
        """
        تلخيص محاضرة كاملة أو نطاق صفحات محدد منها.

        TODO (Member 8):
        - تطبيق استراتيجية Map-Reduce للمحاضرات الطويلة جداً (التي تتجاوز 24,000 حرف).
        - إضافة خيار تلخيص عدة محاضرات معاً للمراجعة النهائية مع مقارنة الروابط بينها.
        """
        chunks = self.vector_store.get_chunks_by_source(
            source_file=source_file,
            page_range=page_range,
        )

        if not chunks:
            return StudySummary(
                title=f"ملخص: {source_file}",
                mode=mode,
                content_markdown="لا توجد مقاطع مفهرسة لهذه المحاضرة أو ضمن نطاق الصفحات المحدد.",
                source_files=[],
                covered_pages=[],
            )

        covered_pages = sorted({chunk.page_number for chunk in chunks})
        context = self._format_chunks(chunks)
        mode_guide = self.MODE_INSTRUCTIONS[mode]

        prompt = (
            f"أنت مساعد دراسي جامعي. المطلوب إنشاء ملخص للمحاضرة ({source_file}).\n"
            f"أسلوب التلخيص المطلوب: {mode_guide}\n\n"
            "قواعد إلزامية:\n"
            "1. اعتمد فقط على النص المرفق أدناه ولا تضف معلومات غير موجودة في المحاضرة.\n"
            "2. اذكر رقم الصفحة بالصيغة [ص X] بجانب كل نقطة أو تعريف.\n"
            "3. نسّق الملخص بشكل جميل وواضح باستخدام Markdown (عناوين، نقاط، خط عريض للمصطلحات).\n\n"
            f"محتوى المحاضرة:\n{context}"
        )

        response = self.client.models.generate_content(
            model=self.settings.gemini_chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )

        content = (response.text or "").strip() or "تعذّر توليد الملخص، يرجى المحاولة مرة أخرى."
        return StudySummary(
            title=f"{mode.value} — {source_file}",
            mode=mode,
            content_markdown=content,
            source_files=[source_file],
            covered_pages=covered_pages,
        )

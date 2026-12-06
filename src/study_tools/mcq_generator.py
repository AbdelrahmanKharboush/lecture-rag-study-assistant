"""
مولّد أسئلة الاختيار من متعدد - MCQ Generator (Member 7).

المسؤوليات الأساسية لـ Member 7:
1. استرجاع محتوى محاضرة كاملة أو موضوع محدد (أو نطاق صفحات) من ChromaVectorStore.
2. استخدام Structured Outputs في Gemini (`response_schema=MCQSet`) لتوليد أسئلة JSON صالحة دائماً.
3. ضمان وجود 4 خيارات منطقية، وفهرس الإجابة الصحيحة، وتفسير تعليمي دقيق، واسم الملف ورقم الصفحة.
4. دعم اختيار عدد الأسئلة ومستوى الصعوبة (سهل / متوسط / متقدم) ولغة الأسئلة.
"""

from __future__ import annotations

from google import genai
from google.genai import types

from src.config.models import MCQSet, TextChunk
from src.config.settings import Settings, get_settings
from src.vectorstore.chroma_store import ChromaVectorStore
from src.vectorstore.embeddings import GeminiEmbeddingService


class MCQGenerator:
    """فئة لتوليد اختبارات اختيار من متعدد (MCQs) مبنية حصراً على نصوص المحاضرات."""

    def __init__(
        self,
        embedding_service: GeminiEmbeddingService,
        vector_store: ChromaVectorStore,
        settings: Settings | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.client = client or embedding_service.client

    @staticmethod
    def _build_context(chunks: list[TextChunk], max_chars: int = 18000) -> str:
        """تجميع المقاطع مع أرقام الصفحات ضمن حد آمن للأحرف."""
        parts: list[str] = []
        total_len = 0
        for chunk in chunks:
            block = f"[الملف: {chunk.source_file} | ص {chunk.page_number}]\n{chunk.text}\n"
            if total_len + len(block) > max_chars:
                break
            parts.append(block)
            total_len += len(block)
        return "\n".join(parts)

    def generate_mcqs(
        self,
        source_file: str,
        num_questions: int = 5,
        difficulty: str = "متوسط",
        topic_focus: str = "",
        page_range: tuple[int, int] | None = None,
    ) -> MCQSet:
        """
        توليد مجموعة أسئلة اختيار من متعدد من محاضرة محددة أو موضوع داخلها.

        Args:
            source_file: اسم ملف المحاضرة المستهدفة.
            num_questions: عدد الأسئلة المطلوبة (مثلاً من 3 إلى 15).
            difficulty: مستوى الصعوبة ("سهل"، "متوسط"، "متقدم").
            topic_focus: موضوع فرعي اختياري للتركيز عليه عبر البحث الدلالي.
            page_range: نطاق صفحات اختياري (مثل (1, 10)).

        TODO (Member 7):
        - التحقق من عدم تكرار الأسئلة عند طلب عدد كبير (10+ أسئلة).
        - إضافة دالة للتحقق من أن `page_number` و `source_file` في كل سؤال يطابقان الصفحات الفعلية.
        """
        if topic_focus.strip():
            query_vec = self.embedding_service.embed_query(topic_focus)
            retrieved = self.vector_store.search(
                query_embedding=query_vec,
                top_k=max(6, num_questions * 2),
                source_files=[source_file],
                min_score=0.2,
            )
            chunks = [item.chunk for item in retrieved]
        else:
            chunks = self.vector_store.get_chunks_by_source(
                source_file=source_file,
                page_range=page_range,
            )

        if not chunks:
            return MCQSet(topic=topic_focus or source_file, questions=[])

        context = self._build_context(chunks)
        prompt = (
            f"أنت أستاذ جامعي محترف. أنشئ بالضبط {num_questions} أسئلة اختيار من متعدد (MCQ) "
            f"بمستوى صعوبة ({difficulty}) بالاعتماد الحصري على نصوص المحاضرة التالية.\n"
            "شروط صارمة:\n"
            "- كل سؤال يجب أن يحتوي على 4 خيارات دقيقة ومنطقية بدون تكرار.\n"
            "- اكتب تفسيراً واضحاً للإجابة الصحيحة مستنداً إلى نص المحاضرة.\n"
            "- التزم بذكر `source_file` و `page_number` الدقيقين كما وردا في السياق.\n"
            "- اكتب الأسئلة بنفس لغة نص المحاضرة (أو بالعربية إذا كانت المحاضرة بالعربية).\n\n"
            f"نصوص المحاضرة:\n{context}"
        )

        response = self.client.models.generate_content(
            model=self.settings.gemini_chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                response_mime_type="application/json",
                response_schema=MCQSet,
            ),
        )

        # تحليل النتيجة المهيكلة إلى كائن Pydantic
        if getattr(response, "parsed", None) is not None and isinstance(response.parsed, MCQSet):
            return response.parsed
        return MCQSet.model_validate_json(response.text)

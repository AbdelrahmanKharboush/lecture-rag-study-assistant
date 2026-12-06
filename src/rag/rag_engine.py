"""
محرك الاسترجاع والإجابة - RAG Engine (Member 6).

المسؤوليات الأساسية لـ Member 6:
1. تحويل سؤال الطالب إلى Embedding عبر GeminiEmbeddingService.
2. استرجاع أفضل المقاطع من ChromaVectorStore مع فلترة درجة التشابه (Similarity Gate).
3. رفض الإجابة تلقائياً (بدون هلوسة) إذا لم يتجاوز أي مقطع الحد الأدنى للتشابه.
4. توليد إجابة موثّقة عبر Gemini API بدرجة حرارة منخفضة وإرجاع كائن RAGAnswer كامل بالمصادر.
"""

from __future__ import annotations

from google import genai
from google.genai import types

from src.config.models import Citation, RAGAnswer, RetrievedChunk
from src.config.settings import Settings, get_settings
from src.rag.prompts import (
    NO_ANSWER_MESSAGE,
    RAG_SYSTEM_INSTRUCTION,
    build_rag_user_prompt,
)
from src.vectorstore.chroma_store import ChromaVectorStore
from src.vectorstore.embeddings import GeminiEmbeddingService


class RAGEngine:
    """المحرك الرئيسي للإجابة على أسئلة الطلاب من المحاضرات مع منع الهلوسة."""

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
    def _extract_unique_citations(retrieved_chunks: list[RetrievedChunk]) -> list[Citation]:
        """استخراج قائمة مصادر فريدة (ملف + صفحة) مع مقتطف قصير لكل مصدر."""
        seen: set[tuple[str, int]] = set()
        citations: list[Citation] = []

        for item in retrieved_chunks:
            key = (item.chunk.source_file, item.chunk.page_number)
            if key in seen:
                continue
            seen.add(key)
            excerpt = item.chunk.text[:200].replace("\n", " ").strip()
            if len(item.chunk.text) > 200:
                excerpt += "..."
            citations.append(
                Citation(
                    source_file=item.chunk.source_file,
                    page_number=item.chunk.page_number,
                    excerpt=excerpt,
                )
            )
        return citations

    def answer_question(
        self,
        question: str,
        source_files: list[str] | None = None,
        top_k: int | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> RAGAnswer:
        """
        استقبال سؤال الطالب وتنفيذ دورة RAG الكاملة:
        Query -> Embed -> Retrieve -> Similarity Gate -> Grounded Gemini Answer.

        TODO (Member 6):
        - إضافة فحص ذكي بعد التوليد للتأكد من أن الإجابة تتضمن مراجع صفحات فعلية.
        - إضافة إعادة صياغة للسؤال (Query Rewriting) عند وجود chat_history لضمائر مثل "اشرحها أكثر".
        """
        cleaned_question = question.strip()
        if not cleaned_question:
            return RAGAnswer(
                answer="يرجى كتابة سؤال واضح أولاً.",
                citations=[],
                is_grounded=False,
                retrieved_chunks=[],
            )

        # 1. تحويل السؤال إلى متجه وبحثه في ChromaDB
        query_vector = self.embedding_service.embed_query(cleaned_question)
        retrieved = self.vector_store.search(
            query_embedding=query_vector,
            top_k=top_k or self.settings.top_k_results,
            source_files=source_files,
            min_score=self.settings.min_similarity_score,
        )

        # 2. بوابة منع الهلوسة: إذا لم نجد مقاطع متشابهة بدرجة كافية نرفض الإجابة مباشرة
        if not retrieved:
            return RAGAnswer(
                answer=NO_ANSWER_MESSAGE,
                citations=[],
                is_grounded=False,
                retrieved_chunks=[],
            )

        # 3. استدعاء Gemini لتوليد إجابة دقيقة ومقيّدة بالسياق فقط
        prompt = build_rag_user_prompt(
            question=cleaned_question,
            retrieved_chunks=retrieved,
            chat_history=chat_history,
        )
        response = self.client.models.generate_content(
            model=self.settings.gemini_chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=RAG_SYSTEM_INSTRUCTION,
                temperature=self.settings.llm_temperature,
            ),
        )

        answer_text = (response.text or "").strip() or NO_ANSWER_MESSAGE
        citations = self._extract_unique_citations(retrieved)

        return RAGAnswer(
            answer=answer_text,
            citations=citations,
            is_grounded=True,
            retrieved_chunks=retrieved,
        )

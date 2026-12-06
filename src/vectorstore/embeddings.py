"""
خدمة توليد المتجهات (Embeddings) عبر Gemini API (Member 4).

المسؤوليات الأساسية لـ Member 4:
1. توليد Embeddings للمقاطع النصية باستخدام `gemini-embedding-001` مع `RETRIEVAL_DOCUMENT`.
2. توليد Embedding لسؤال الطالب باستخدام `RETRIEVAL_QUERY` لتحسين دقة الاسترجاع.
3. تقسيم المقاطع الكبيرة إلى دفعات (Batches) لتفادي حدود الطلب الواحد في API.
4. إضافة آلية إعادة المحاولة (Exponential Backoff Retry) عند حدوث Rate Limit (429).
"""

from __future__ import annotations

import time
from typing import Literal

from google import genai
from google.genai import types

from src.config.settings import Settings, get_settings

EmbeddingTaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


class GeminiEmbeddingService:
    """واجهة موحدة لتوليد Embeddings باستخدام حزمة google-genai الرسمية."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: genai.Client | None = None,
        batch_size: int = 50,
    ) -> None:
        self.settings = settings or get_settings()
        if client is not None:
            self.client = client
        else:
            if not self.settings.gemini_api_key:
                raise ValueError(
                    "لم يتم العثور على GEMINI_API_KEY في ملف .env. "
                    "يرجى نسخه من .env.example وإضافة مفتاحك."
                )
            self.client = genai.Client(api_key=self.settings.gemini_api_key)
        self.batch_size = batch_size

    def _embed_batch(
        self,
        texts: list[str],
        task_type: EmbeddingTaskType,
        max_retries: int = 3,
    ) -> list[list[float]]:
        """
        إرسال دفعة نصوص إلى Gemini API مع إعادة المحاولة عند الأخطاء المؤقتة.

        TODO (Member 4):
        - تحسين معالجة أخطاء الشبكة والـ Quota مع رسائل خطأ واضحة بالعربية.
        - إضافة تطبيع (L2 Normalization) للمتجهات عند تقليل الأبعاد (output_dimensionality < 3072).
        """
        last_error: Exception | None = None

        for attempt in range(max_retries):
            try:
                response = self.client.models.embed_content(
                    model=self.settings.gemini_embedding_model,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.settings.embedding_dimension,
                    ),
                )
                return [list(emb.values) for emb in response.embeddings]
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                wait_seconds = 2**attempt
                time.sleep(wait_seconds)

        raise RuntimeError(f"فشل توليد Embeddings بعد {max_retries} محاولات: {last_error}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """توليد متجهات لقائمة مقاطع محاضرات (تُستخدم أثناء الفهرسة)."""
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors = self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT")
            all_vectors.extend(vectors)
        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """توليد متجه واحد لسؤال المستخدم (تُستخدم أثناء البحث)."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("لا يمكن توليد Embedding لسؤال فارغ.")
        vectors = self._embed_batch([cleaned], task_type="RETRIEVAL_QUERY")
        return vectors[0]

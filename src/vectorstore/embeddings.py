"""
خدمة توليد المتجهات (Embeddings) محلياً عبر FastEmbed (Member 4).

المسؤوليات الأساسية لـ Member 4:
1. توليد Embeddings محلياً بدون استدعاء Gemini Embedding API لتجنب خطأ 401 مع مفاتيح `AQ.`.
2. استخدام نموذج خفيف وسريع يدعم العربية والإنجليزية:
   `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (عبر ONNX Runtime).
3. الحفاظ على نفس الواجهة (`GeminiEmbeddingService`, `embed_documents`, `embed_query`, `self.client`)
   بحيث تعمل بقية وحدات المشروع (RAG, MCQs, Summarizer, UI) دون أي تعديل.
4. تخزين النموذج في الذاكرة (Caching) داخل مسار قابل للكتابة متوافق مع Windows و Streamlit Cloud.
"""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from google import genai

from src.config.settings import Settings, get_settings

DEFAULT_FASTEMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=2)
def _load_fastembed_model(model_name: str, cache_dir: str) -> Any:
    """تحميل وتخزين نموذج FastEmbed مرة واحدة فقط في الذاكرة لتسريع الاستعلامات."""
    from fastembed import TextEmbedding

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return TextEmbedding(model_name=model_name, cache_dir=cache_dir)


class GeminiEmbeddingService:
    """
    واجهة توليد Embeddings محلياً عبر FastEmbed مع الإبقاء على `self.client`
    للاستخدام المشترك مع `generate_content` في محرك RAG و MCQs والملخصات.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        client: genai.Client | None = None,
        batch_size: int = 32,
        model_name: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if client is not None:
            self.client = client
        else:
            if not self.settings.gemini_api_key:
                raise ValueError(
                    "لم يتم العثور على GEMINI_API_KEY في ملف .env أو Streamlit Secrets. "
                    "يرجى إضافته لتشغيل المحادثة والأسئلة والملخصات."
                )
            self.client = genai.Client(api_key=self.settings.gemini_api_key)

        self.batch_size = batch_size

        # إذا كان اسم النموذج في الإعدادات هو نموذج FastEmbed (مثل org/model) نستخدمه،
        # وإلا نعتمد النموذج الافتراضي الخفيف الداعم للعربية والإنجليزية.
        configured_model = self.settings.gemini_embedding_model.strip()
        if model_name:
            self.model_name = model_name
        elif "/" in configured_model:
            self.model_name = configured_model
        else:
            self.model_name = DEFAULT_FASTEMBED_MODEL

        self.cache_dir = str(Path(tempfile.gettempdir()) / "lecture_rag_fastembed_cache")

    def _get_model(self) -> Any:
        """إرجاع نموذج FastEmbed المحمّل (Lazy Load عند أول استخدام)."""
        return _load_fastembed_model(self.model_name, self.cache_dir)

    @staticmethod
    def _to_float_list(vector: Any) -> list[float]:
        """تحويل المتجه الناتج من NumPy إلى قائمة Python من نوع float متوافقة مع ChromaDB."""
        if hasattr(vector, "tolist"):
            return [float(x) for x in vector.tolist()]
        return [float(x) for x in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """توليد متجهات لقائمة مقاطع محاضرات محلياً عبر FastEmbed (تُستخدم أثناء الفهرسة)."""
        if not texts:
            return []

        model = self._get_model()
        vectors = list(model.embed(texts, batch_size=self.batch_size))
        return [self._to_float_list(vec) for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """توليد متجه واحد لسؤال المستخدم محلياً عبر FastEmbed (تُستخدم أثناء البحث)."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("لا يمكن توليد Embedding لسؤال فارغ.")

        model = self._get_model()
        vectors = list(model.embed([cleaned], batch_size=1))
        return self._to_float_list(vectors[0])

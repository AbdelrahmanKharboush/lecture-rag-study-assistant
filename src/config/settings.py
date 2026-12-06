"""
إعدادات المشروع المركزية (Member 1).

تقرأ هذه الوحدة جميع القيم من ملف `.env` باستخدام Pydantic Settings
لتوحيد الإعدادات بين جميع أجزاء المشروع وتجنب كتابة القيم بشكل ثابت داخل الكود.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """إعدادات التطبيق المقروءة من متغيرات البيئة وملف .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- إعدادات Gemini API ---
    gemini_api_key: str = Field(
        default="",
        description="مفتاح Gemini API الخاص بالمستخدم.",
    )
    gemini_chat_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="نموذج المحادثة والتوليد المستخدم في RAG والأسئلة والملخصات.",
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        description="نموذج توليد المتجهات (Embeddings).",
    )
    embedding_dimension: int = Field(
        default=768,
        ge=128,
        le=3072,
        description="أبعاد المتجه الناتج لتقليل الحجم وتسريع البحث في ChromaDB.",
    )

    # --- إعدادات تقسيم النصوص (Chunking) ---
    chunk_size: int = Field(
        default=1000,
        ge=200,
        le=4000,
        description="الحد الأقصى لعدد الأحرف في كل مقطع نصي (Chunk).",
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        le=1000,
        description="عدد الأحرف المتداخلة بين كل مقطعين متتاليين للحفاظ على السياق.",
    )

    # --- إعدادات الاسترجاع وتقليل الهلوسة ---
    top_k_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="عدد المقاطع الأكثر تشابهاً المسترجعة لكل سؤال.",
    )
    min_similarity_score: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="الحد الأدنى لدرجة التشابه لقبول المقطع ومنع الإجابات غير الدقيقة.",
    )
    llm_temperature: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="درجة العشوائية في التوليد (قيمة منخفضة تقلل الهلوسة).",
    )

    # --- مسارات التخزين المحلية ---
    upload_dir: Path = Field(
        default=Path("data/uploads"),
        description="مجلد حفظ ملفات PDF المرفوعة.",
    )
    chroma_persist_dir: Path = Field(
        default=Path("data/chroma_db"),
        description="مجلد حفظ قاعدة بيانات ChromaDB محلياً.",
    )
    chroma_collection_name: str = Field(
        default="lecture_chunks",
        description="اسم المجموعة (Collection) داخل ChromaDB.",
    )

    def ensure_directories(self) -> None:
        """التأكد من وجود مجلدات التخزين المحلية وإنشائها عند الحاجة."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """إرجاع نسخة واحدة مخبّأة (Singleton) من إعدادات المشروع."""
    settings = Settings()
    settings.ensure_directories()
    return settings

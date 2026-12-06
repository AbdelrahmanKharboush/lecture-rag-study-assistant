"""
إعدادات المشروع المركزية (Member 1).

تقرأ هذه الوحدة جميع القيم من متغيرات البيئة وملف `.env` باستخدام Pydantic Settings،
ومع دعم تلقائي لقراءة `streamlit.secrets` عند النشر على Streamlit Community Cloud
مع التعامل الآمن خارج بيئة Streamlit (مثل اختبارات pytest).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _flatten_secrets(mapping: Mapping[str, Any]) -> dict[str, str]:
    """استخراج القيم البسيطة من st.secrets سواء كانت في المستوى الأعلى أو داخل أقسام فرعية."""
    extracted: dict[str, str] = {}
    for key, value in mapping.items():
        if isinstance(value, Mapping):
            for sub_key, sub_val in value.items():
                if isinstance(sub_val, (str, int, float, bool)):
                    extracted.setdefault(str(sub_key).upper(), str(sub_val).strip())
        elif isinstance(value, (str, int, float, bool)):
            extracted[str(key).upper()] = str(value).strip()
    return extracted


def load_streamlit_secrets_into_env(env_file: str | Path = ".env") -> None:
    """
    تمرير القيم الموجودة في `streamlit.secrets` إلى `os.environ` تلقائياً
    فقط إذا لم تكن مضبوطة مسبقاً في متغيرات البيئة المحلية أو في ملف `.env`.
    آمنة تماماً للاستدعاء خارج Streamlit (مثل pytest أو سطر الأوامر).
    """
    try:
        import streamlit as st
    except ImportError:
        return

    try:
        raw_secrets = dict(st.secrets)
    except Exception:  # noqa: BLE001
        # يحدث هذا طبيعياً عند التشغيل المحلي بدون .streamlit/secrets.toml أو أثناء pytest
        return

    if not raw_secrets:
        return

    # قراءة مفاتيح .env المحلي إن وُجد حتى لا تطغى secrets على الإعدادات المحلية
    local_env_keys: set[str] = set()
    env_path = Path(env_file)
    if env_path.exists():
        local_env_keys = {
            k.upper() for k, v in dotenv_values(env_path).items() if v is not None and str(v).strip()
        }

    flattened = _flatten_secrets(raw_secrets)
    for key, value in flattened.items():
        if not value:
            continue
        if not os.environ.get(key) and key not in local_env_keys:
            os.environ[key] = value


def _ensure_writable_dir(preferred: Path, fallback_subdir: str) -> Path:
    """التحقق من قابلية الكتابة في المجلد المطلوب، والرجوع إلى مجلد /tmp عند العمل في بيئة مقيدة."""
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "lecture_rag_study_assistant" / fallback_subdir
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


class Settings(BaseSettings):
    """إعدادات التطبيق المقروءة من متغيرات البيئة وملف .env و Streamlit Secrets."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- إعدادات الهوية الظاهرة للتطبيق ---
    app_title: str = Field(
        default="AskMe — مساعدك الدراسي الذكي",
        description="اسم وعنوان التطبيق الظاهر للمستخدمين في الواجهة.",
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
        """التأكد من وجود مجلدات التخزين وقابليتها للكتابة مع دعم مسار /tmp الاحتياطي على السحابة."""
        self.upload_dir = _ensure_writable_dir(self.upload_dir, "uploads")
        self.chroma_persist_dir = _ensure_writable_dir(self.chroma_persist_dir, "chroma_db")


@lru_cache(maxsize=1)
def _build_cached_settings() -> Settings:
    """بناء وتخزين كائن الإعدادات بعد تهيئة المجلدات."""
    settings = Settings()
    settings.gemini_api_key = settings.gemini_api_key.strip()
    settings.ensure_directories()
    return settings


def get_settings() -> Settings:
    """إرجاع نسخة مخبّأة (Singleton) من إعدادات المشروع مع دعم Streamlit Secrets."""
    load_streamlit_secrets_into_env()
    settings = _build_cached_settings()
    if not settings.gemini_api_key:
        _build_cached_settings.cache_clear()
        load_streamlit_secrets_into_env()
        settings = _build_cached_settings()
    return settings

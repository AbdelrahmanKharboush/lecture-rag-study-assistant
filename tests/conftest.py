"""
بيانات الاختبار المشتركة والـ Mocks - Fixtures (Member 10).

توفّر هذه الوحدة:
1. ملف PDF تجريبي يتم إنشاؤه برمجياً في الذاكرة (بدون الحاجة لملفات خارجية).
2. عميل Gemini وهمي (Fake/Mock) لاختبار RAG و MCQs والملخصات بدون استهلاك API Quota.
3. إعدادات اختبار معزولة في مجلد مؤقت (tmp_path).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.config.models import MCQQuestion, MCQSet, PageDocument, TextChunk
from src.config.settings import Settings


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """إعدادات معزولة تستخدم مجلداً مؤقتاً لقاعدة البيانات المتجهة."""
    return Settings(
        gemini_api_key="test-fake-key",
        upload_dir=tmp_path / "uploads",
        chroma_persist_dir=tmp_path / "chroma_db",
        chroma_collection_name="test_lectures",
        embedding_dimension=128,
        chunk_size=200,
        chunk_overlap=20,
        min_similarity_score=0.5,
    )


@pytest.fixture
def sample_pages() -> list[PageDocument]:
    """صفحات محاضرة تجريبية جاهزة لاختبار المقسّم (Chunker)."""
    return [
        PageDocument(
            source_file="ai_lecture_01.pdf",
            page_number=1,
            text=(
                "التعلم الآلي هو فرع من الذكاء الاصطناعي يمكّن الأنظمة من التعلم من البيانات. "
                "ينقسم إلى تعلم خاضع للإشراف وتعلم غير خاضع للإشراف وتعلم بالتعزيز."
            ),
            file_hash="abc12345",
        ),
        PageDocument(
            source_file="ai_lecture_01.pdf",
            page_number=2,
            text=(
                "في التعلم الخاضع للإشراف نستخدم بيانات مصنّفة (Labeled Data) لتدريب النموذج. "
                "من أشهر تطبيقاته التصنيف (Classification) والانحدار (Regression)."
            ),
            file_hash="abc12345",
        ),
    ]


@pytest.fixture
def sample_chunks() -> list[TextChunk]:
    """مقاطع تجريبية جاهزة لاختبار ChromaDB و RAG."""
    return [
        TextChunk(
            chunk_id="h1_lec1_p1_c0",
            text="تعتمد بنية Transformer على آلية الانتباه الذاتي (Self-Attention).",
            source_file="nlp_lec3.pdf",
            page_number=4,
            chunk_index=0,
            file_hash="hash_nlp",
        ),
        TextChunk(
            chunk_id="h1_lec1_p2_c0",
            text="خوارزمية Gradient Descent تُستخدم لتقليل دالة الخسارة (Loss Function).",
            source_file="nlp_lec3.pdf",
            page_number=7,
            chunk_index=0,
            file_hash="hash_nlp",
        ),
    ]


@pytest.fixture(autouse=True)
def mock_fastembed_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    """توفير نموذج FastEmbed وهمي وسريع أثناء pytest لتجنب تحميل النموذج عبر الشبكة."""

    class _FakeFastEmbedModel:
        def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
            return [[0.1] * 8 for _ in texts]

    monkeypatch.setattr(
        "src.vectorstore.embeddings._load_fastembed_model",
        lambda model_name, cache_dir: _FakeFastEmbedModel(),
    )


@pytest.fixture
def mock_gemini_client() -> MagicMock:
    """عميل Gemini وهمي يعيد Embeddings وإجابات و MCQs جاهزة للاختبار السريع."""
    client = MagicMock()

    def fake_embed_content(model: str, contents: list[str] | str, config: object = None) -> object:
        items = [contents] if isinstance(contents, str) else contents
        embeddings = [SimpleNamespace(values=[0.1] * 8) for _ in items]
        return SimpleNamespace(embeddings=embeddings)

    sample_mcq_set = MCQSet(
        topic="nlp_lec3.pdf",
        questions=[
            MCQQuestion(
                question="ما الآلية الأساسية التي تعتمد عليها بنية Transformer؟",
                options=[
                    "آلية الانتباه الذاتي (Self-Attention)",
                    "البحث الخطي",
                    "شجرة القرار البسيطة",
                    "ضغط الملفات",
                ],
                correct_option_index=0,
                explanation="ورد في المحاضرة أن Transformer يعتمد على Self-Attention.",
                source_file="nlp_lec3.pdf",
                page_number=4,
            )
        ],
    )

    def fake_generate_content(model: str, contents: str, config: object = None) -> object:
        schema = getattr(config, "response_schema", None)
        if schema is MCQSet:
            return SimpleNamespace(
                text=sample_mcq_set.model_dump_json(),
                parsed=sample_mcq_set,
            )
        return SimpleNamespace(
            text="تعتمد بنية Transformer على آلية الانتباه الذاتي [nlp_lec3.pdf - ص 4].",
            parsed=None,
        )

    client.models.embed_content.side_effect = fake_embed_content
    client.models.generate_content.side_effect = fake_generate_content
    return client

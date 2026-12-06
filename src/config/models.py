"""
نماذج البيانات المشتركة - Data Contracts (Member 1).

مهم جداً للفريق:
يمثل هذا الملف "العقد المشترك" بين جميع الوحدات (Member 2 إلى Member 10).
أي تعديل على أسماء الحقول هنا يجب أن يتم بموافقة الفريق كله لتفادي كسر التكامل.
"""

from enum import Enum

from pydantic import BaseModel, Field


class PageDocument(BaseModel):
    """يمثل نص صفحة واحدة مستخرجة من ملف PDF مع بياناتها الوصفية."""

    source_file: str = Field(..., description="اسم ملف المحاضرة الأصلي (مثل: lecture_01.pdf).")
    page_number: int = Field(..., ge=1, description="رقم الصفحة داخل الملف (يبدأ من 1).")
    text: str = Field(..., description="النص المستخرج والمنظّف من الصفحة.")
    file_hash: str = Field(default="", description="بصمة SHA-256 للملف لمنع تكرار الفهرسة.")


class TextChunk(BaseModel):
    """يمثل مقطعاً نصياً جاهزاً لتوليد Embeddings وتخزينه في ChromaDB."""

    chunk_id: str = Field(..., description="معرّف فريد وثابت للمقطع.")
    text: str = Field(..., description="محتوى المقطع النصي.")
    source_file: str = Field(..., description="اسم ملف المحاضرة المصدر.")
    page_number: int = Field(..., ge=1, description="رقم الصفحة التي جاء منها المقطع.")
    chunk_index: int = Field(..., ge=0, description="ترتيب المقطع داخل الصفحة.")
    file_hash: str = Field(default="", description="بصمة الملف الأصلية.")


class RetrievedChunk(BaseModel):
    """يمثل مقطعاً مسترجعاً من قاعدة البيانات المتجهة مع درجة التشابه."""

    chunk: TextChunk = Field(..., description="بيانات المقطع النصي ومصدره.")
    similarity_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="درجة التشابه بين السؤال والمقطع (كلما اقتربت من 1 كانت أدق).",
    )


class Citation(BaseModel):
    """مرجع موثّق لصفحة محددة في محاضرة محددة يُعرض للطالب."""

    source_file: str = Field(..., description="اسم ملف المحاضرة.")
    page_number: int = Field(..., ge=1, description="رقم الصفحة.")
    excerpt: str = Field(default="", description="مقتطف مختصر من النص الداعم للإجابة.")


class RAGAnswer(BaseModel):
    """نتيجة الإجابة النهائية من محرك RAG مع المصادر وحالة توفر المعلومة."""

    answer: str = Field(..., description="نص الإجابة المولّدة من محتوى المحاضرات.")
    citations: list[Citation] = Field(
        default_factory=list,
        description="قائمة المصادر وأرقام الصفحات المستخدمة في الإجابة.",
    )
    is_grounded: bool = Field(
        default=True,
        description="هل كانت المعلومة موجودة فعلاً في المحاضرات أم غير متوفرة.",
    )
    retrieved_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="المقاطع المسترجعة الخام (مفيدة للعرض التفصيلي والاختبار).",
    )


class MCQQuestion(BaseModel):
    """سؤال اختيار من متعدد (MCQ) متوافق مع Structured Output في Gemini."""

    question: str = Field(..., description="نص السؤال.")
    options: list[str] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="أربعة خيارات بالضبط (A, B, C, D).",
    )
    correct_option_index: int = Field(
        ...,
        ge=0,
        le=3,
        description="فهرس الإجابة الصحيحة (من 0 إلى 3).",
    )
    explanation: str = Field(..., description="تفسير الإجابة الصحيحة بالاعتماد على المحاضرة.")
    source_file: str = Field(..., description="اسم ملف المحاضرة المصدر.")
    page_number: int = Field(..., ge=1, description="رقم الصفحة التي تغطي فكرة السؤال.")


class MCQSet(BaseModel):
    """مجموعة أسئلة اختيار من متعدد مولّدة للمراجعة."""

    topic: str = Field(..., description="موضوع أو عنوان مجموعة الأسئلة.")
    questions: list[MCQQuestion] = Field(default_factory=list, description="قائمة الأسئلة.")


class SummaryMode(str, Enum):
    """أنماط التلخيص الدراسي المتاحة للطالب."""

    KEY_POINTS = "نقاط رئيسية سريعة"
    DETAILED = "ملخص شامل للمذاكرة"
    GLOSSARY = "أهم المصطلحات والتعريفات"


class StudySummary(BaseModel):
    """ملخص دراسي منظّم مع توثيق المصادر والصفحات."""

    title: str = Field(..., description="عنوان الملخص.")
    mode: SummaryMode = Field(..., description="نمط التلخيص المختار.")
    content_markdown: str = Field(..., description="محتوى الملخص بصيغة Markdown مع أرقام الصفحات.")
    source_files: list[str] = Field(default_factory=list, description="الملفات التي شملها الملخص.")
    covered_pages: list[int] = Field(default_factory=list, description="أرقام الصفحات المغطاة.")


class IndexedFileInfo(BaseModel):
    """معلومات إحصائية عن ملف محاضرة مفهرس داخل قاعدة البيانات المتجهة."""

    source_file: str = Field(..., description="اسم ملف المحاضرة.")
    file_hash: str = Field(default="", description="بصمة الملف.")
    total_chunks: int = Field(..., ge=0, description="عدد المقاطع المخزنة لهذا الملف.")
    pages: list[int] = Field(default_factory=list, description="أرقام الصفحات المفهرسة.")

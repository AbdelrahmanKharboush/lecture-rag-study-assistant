"""
استخراج وتنظيف النصوص من ملفات PDF (Member 2).

المسؤوليات الأساسية لـ Member 2:
1. فتح ملفات PDF (سواء من مسار على القرص أو من bytes مرفوعة عبر Streamlit).
2. استخراج النص صفحة بصفحة باستخدام PyMuPDF (fitz) مع الحفاظ الدقيق على رقم الصفحة (1-indexed).
3. تنظيف النص (إزالة المسافات الزائدة، توحيد الأسطر، ومعالجة النصوص العربية والإنجليزية).
4. حساب بصمة الملف (SHA-256) لمنع تكرار فهرسة نفس المحاضرة.
5. اكتشاف الصفحات الفارغة أو الممسوحة ضوئياً (Scanned Images) وإصدار تحذير مناسب.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import fitz  # PyMuPDF

from src.config.models import PageDocument


class PDFExtractor:
    """فئة مسؤولة عن استخراج النصوص من ملفات المحاضرات بصيغة PDF."""

    def __init__(self, min_page_chars: int = 20) -> None:
        """
        تهيئة المستخرج.

        Args:
            min_page_chars: الحد الأدنى لعدد الأحرف في الصفحة لاعتبارها صالحة للفهرسة.
        """
        self.min_page_chars = min_page_chars

    @staticmethod
    def compute_file_hash(file_bytes: bytes) -> str:
        """حساب بصمة SHA-256 لمحتوى الملف لمنع الفهرسة المكررة."""
        return hashlib.sha256(file_bytes).hexdigest()[:16]

    @staticmethod
    def clean_text(raw_text: str) -> str:
        """
        تنظيف النص المستخرج من شوائب التنسيق في ملفات PDF.

        TODO (Member 2):
        - تحسين إزالة الترويسات والتذييلات المتكررة (Headers / Footers) مثل أرقام الصفحات المطبوعة.
        - معالجة الكلمات المقسّمة بشرطة في نهاية السطر الإنجليزي (hyphenation).
        - توحيد المسافات وعلامات الترقيم العربية عند الحاجة.
        """
        text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        # إزالة المسافات المتكررة داخل نفس السطر مع الإبقاء على فواصل الفقرات
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def extract_from_path(self, pdf_path: str | Path) -> list[PageDocument]:
        """استخراج صفحات PDF من مسار ملف محلي."""
        path = Path(pdf_path)
        if not path.exists() or path.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"ملف PDF غير موجود أو امتداده غير صحيح: {path}")

        file_bytes = path.read_bytes()
        return self.extract_from_bytes(file_bytes=file_bytes, source_file=path.name)

    def extract_from_bytes(
        self,
        file_bytes: bytes,
        source_file: str,
    ) -> list[PageDocument]:
        """
        استخراج النصوص من محتوى ملف PDF مرفوع في الذاكرة (مناسب لـ Streamlit).

        Args:
            file_bytes: محتوى الملف كبايتات.
            source_file: اسم الملف الأصلي (مثل lecture_01.pdf).

        Returns:
            قائمة بكائنات PageDocument تحتوي على نص كل صفحة ورقمها واسم الملف.
        """
        file_hash = self.compute_file_hash(file_bytes)
        pages: list[PageDocument] = []

        # فتح الملف عبر PyMuPDF من الذاكرة مباشرة
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page_index, page in enumerate(doc, start=1):
                raw_text = page.get_text("text")
                cleaned = self.clean_text(raw_text)

                # تجاهل الصفحات الفارغة أو التي تحتوي فقط على صور بدون نص
                if len(cleaned) < self.min_page_chars:
                    continue

                pages.append(
                    PageDocument(
                        source_file=source_file,
                        page_number=page_index,
                        text=cleaned,
                        file_hash=file_hash,
                    )
                )

        # TODO (Member 2): إضافة دالة أو تقرير يوضح عدد الصفحات المتجاهلة (مثل الصفحات المصوّرة)
        return pages

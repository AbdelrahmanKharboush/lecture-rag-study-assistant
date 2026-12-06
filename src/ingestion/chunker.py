"""
تقسيم النصوص إلى مقاطع متداخلة مع الحفاظ على Metadata (Member 3).

المسؤوليات الأساسية لـ Member 3:
1. استلام قائمة PageDocument وتقسيم نص كل صفحة إلى مقاطع (TextChunk) متوازنة الحجم.
2. احترام فواصل الفقرات والجمل العربية والإنجليزية (`.`, `؟`, `!`, `،`, `\n\n`) لتجنب قطع الجمل عشوائياً.
3. تطبيق التداخل (Overlap) بين المقاطع المتتالية لضمان عدم ضياع المعنى على الحدود.
4. إنشاء chunk_id فريد وثابت لكل مقطع يسهل تحديثه أو حذفه في ChromaDB.
"""

from __future__ import annotations

from pathlib import Path

from src.config.models import PageDocument, TextChunk
from src.ingestion.pdf_extractor import PDFExtractor


class TextChunker:
    """فئة مسؤولة عن تقسيم صفحات المحاضرة إلى مقاطع نصية جاهزة للتضمين."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """
        تهيئة مقسّم النصوص.

        Args:
            chunk_size: الحد الأقصى لعدد الأحرف في المقطع الواحد.
            chunk_overlap: عدد الأحرف المتداخلة بين مقطعين متتاليين.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError("يجب أن يكون chunk_overlap أصغر من chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # فواصل مرتبة من الأقوى (فقرة) إلى الأضعف (مسافة) لدعم العربية والإنجليزية
        self._separators: tuple[str, ...] = ("\n\n", "\n", "۔", ".", "؟", "?", "!", "؛", " ")

    def _split_single_text(self, text: str) -> list[str]:
        """
        تقسيم نص واحد إلى أجزاء متداخلة مع محاولة التوقف عند أقرب فاصل طبيعي.

        TODO (Member 3):
        - تطوير خوارزمية Recursive Splitting لتحسين الحفاظ على الفقرات والعناوين.
        - إضافة معالجة خاصة للجداول والنقاط المرقّمة داخل الشرائح.
        """
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        chunks: list[str] = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + self.chunk_size, text_length)

            # إذا لم نصل لنهاية النص، نبحث عن أقرب فاصل مناسب قبل الحد الأقصى
            if end < text_length:
                best_break = -1
                search_floor = start + int(self.chunk_size * 0.5)
                for sep in self._separators:
                    idx = text.rfind(sep, search_floor, end)
                    if idx != -1:
                        best_break = idx + len(sep)
                        break
                if best_break != -1:
                    end = best_break

            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)

            if end >= text_length:
                break

            # حساب نقطة البداية التالية مع تطبيق Overlap
            next_start = max(end - self.chunk_overlap, start + 1)
            start = next_start

        return chunks

    def chunk_pages(self, pages: list[PageDocument]) -> list[TextChunk]:
        """تحويل قائمة صفحات مستخرجة إلى قائمة مقاطع TextChunk مع الحفاظ على رقم الصفحة."""
        all_chunks: list[TextChunk] = []

        for page in pages:
            pieces = self._split_single_text(page.text)
            for idx, piece in enumerate(pieces):
                chunk_id = f"{page.file_hash}_{page.source_file}_p{page.page_number}_c{idx}"
                all_chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        text=piece,
                        source_file=page.source_file,
                        page_number=page.page_number,
                        chunk_index=idx,
                        file_hash=page.file_hash,
                    )
                )

        return all_chunks


def process_pdf_to_chunks(
    pdf_path: str | Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[TextChunk]:
    """دالة مساعدة (Pipeline) تربط بين استخراج PDF وتقسيم النصوص مباشرة."""
    extractor = PDFExtractor()
    chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    pages = extractor.extract_from_path(pdf_path)
    return chunker.chunk_pages(pages)

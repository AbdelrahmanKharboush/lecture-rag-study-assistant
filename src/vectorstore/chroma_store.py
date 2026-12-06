"""
إدارة قاعدة البيانات المتجهة ChromaDB (Member 5).

المسؤوليات الأساسية لـ Member 5:
1. تهيئة قاعدة ChromaDB محلية دائمة (PersistentClient) مع مسافة Cosine.
2. تخزين المقاطع النصية مع Embeddings و Metadata (`source_file`, `page_number`, `file_hash`).
3. البحث الدلالي مع دعم الفلترة حسب اسم ملف محاضرة محدد أو عدة ملفات.
4. استعراض قائمة الملفات المفهرسة وعدد صفحاتها ومقاطعها، وإتاحة حذف ملف كامل من الفهرس.
5. استرجاع جميع مقاطع محاضرة محددة مرتّبة حسب رقم الصفحة (تُستخدم في التلخيص وتوليد MCQs).
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

# توافق ChromaDB مع بيئة Linux (Streamlit Community Cloud) عند الحاجة لـ sqlite3 >= 3.35
if sys.platform.startswith("linux") and sqlite3.sqlite_version_info < (3, 35, 0):
    try:
        __import__("pysqlite3")
        sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
    except ImportError:
        pass

import chromadb

from src.config.models import IndexedFileInfo, RetrievedChunk, TextChunk
from src.config.settings import Settings, get_settings


class ChromaVectorStore:
    """واجهة التعامل مع قاعدة البيانات المتجهة ChromaDB مع دعم العزل الكامل لكل جلسة."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str | None = None,
        settings: Settings | None = None,
        use_ephemeral: bool = False,
        session_temp_dir: str | Path | None = None,
        persist_directory: str | Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = collection_name or self.settings.chroma_collection_name
        self.use_ephemeral = use_ephemeral
        resolved_persist = persist_directory or persist_dir
        self.session_temp_dir: Path | None = (
            Path(session_temp_dir)
            if session_temp_dir is not None
            else (Path(resolved_persist) if (use_ephemeral and resolved_persist is not None) else None)
        )

        if self.session_temp_dir is not None:
            try:
                self.session_temp_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                self.session_temp_dir = None

        if self.use_ephemeral:
            # تخزين مؤقت ومعزول في الذاكرة لكل جلسة مستخدم على السيرفر
            self.client = chromadb.EphemeralClient()
        else:
            target_dir = Path(resolved_persist or self.settings.chroma_persist_dir)
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                target_dir = Path(tempfile.gettempdir()) / "lecture_rag_study_assistant" / "chroma_db"
                target_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(target_dir))

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> int:
        """
        إضافة أو تحديث مقاطع المحاضرة مع متجهاتها وبياناتها الوصفية داخل ChromaDB.

        Returns:
            عدد المقاطع التي تم تخزينها بنجاح.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("عدد المقاطع يجب أن يطابق عدد المتجهات (Embeddings).")
        if not chunks:
            return 0

        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "source_file": chunk.source_file,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "file_hash": chunk.file_hash,
                }
                for chunk in chunks
            ],
        )
        return len(chunks)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        source_files: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """
        البحث عن أقرب المقاطع النصية لمتجه السؤال.

        Args:
            query_embedding: متجه سؤال المستخدم.
            top_k: عدد النتائج المطلوبة.
            source_files: قائمة اختيارية بأسماء المحاضرات للبحث داخلها فقط.
            min_score: الحد الأدنى لدرجة التشابه (بين 0 و 1).
        """
        if self.collection.count() == 0:
            return []

        where_filter: dict[str, Any] | None = None
        if source_files:
            if len(source_files) == 1:
                where_filter = {"source_file": source_files[0]}
            else:
                where_filter = {"source_file": {"$in": source_files}}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        retrieved: list[RetrievedChunk] = []
        ids_list = results.get("ids", [[]])[0]
        docs_list = results.get("documents", [[]])[0]
        metas_list = results.get("metadatas", [[]])[0]
        dists_list = results.get("distances", [[]])[0]

        for chunk_id, doc_text, meta, distance in zip(
            ids_list, docs_list, metas_list, dists_list, strict=False
        ):
            # تحويل مسافة Cosine إلى درجة تشابه بين 0 و 1
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            if similarity < min_score:
                continue

            chunk = TextChunk(
                chunk_id=chunk_id,
                text=doc_text,
                source_file=str(meta.get("source_file", "غير معروف")),
                page_number=int(meta.get("page_number", 1)),
                chunk_index=int(meta.get("chunk_index", 0)),
                file_hash=str(meta.get("file_hash", "")),
            )
            retrieved.append(RetrievedChunk(chunk=chunk, similarity_score=round(similarity, 4)))

        return retrieved

    def get_chunks_by_source(
        self,
        source_file: str,
        page_range: tuple[int, int] | None = None,
    ) -> list[TextChunk]:
        """
        استرجاع مقاطع محاضرة معيّنة مرتّبة حسب رقم الصفحة (مفيدة للتلخيص وتوليد الأسئلة).

        TODO (Member 5):
        - تحسين الاستعلام باستخدام فلترة نطاق الصفحات مباشرة في Chroma `where` عند الإمكان.
        """
        data = self.collection.get(
            where={"source_file": source_file},
            include=["documents", "metadatas"],
        )

        chunks: list[TextChunk] = []
        for chunk_id, doc_text, meta in zip(
            data.get("ids", []),
            data.get("documents", []),
            data.get("metadatas", []),
            strict=False,
        ):
            page_num = int(meta.get("page_number", 1))
            if page_range is not None:
                start_p, end_p = page_range
                if not (start_p <= page_num <= end_p):
                    continue

            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=doc_text,
                    source_file=str(meta.get("source_file", source_file)),
                    page_number=page_num,
                    chunk_index=int(meta.get("chunk_index", 0)),
                    file_hash=str(meta.get("file_hash", "")),
                )
            )

        chunks.sort(key=lambda c: (c.page_number, c.chunk_index))
        return chunks

    def list_indexed_files(self) -> list[IndexedFileInfo]:
        """إرجاع قائمة بجميع ملفات المحاضرات المفهرسة حالياً مع إحصائياتها."""
        if self.collection.count() == 0:
            return []

        data = self.collection.get(include=["metadatas"])
        grouped_pages: dict[str, set[int]] = defaultdict(set)
        grouped_counts: dict[str, int] = defaultdict(int)
        grouped_hashes: dict[str, str] = {}

        for meta in data.get("metadatas", []):
            if not meta:
                continue
            src = str(meta.get("source_file", "غير معروف"))
            grouped_counts[src] += 1
            grouped_pages[src].add(int(meta.get("page_number", 1)))
            grouped_hashes[src] = str(meta.get("file_hash", ""))

        return [
            IndexedFileInfo(
                source_file=src,
                file_hash=grouped_hashes.get(src, ""),
                total_chunks=grouped_counts[src],
                pages=sorted(grouped_pages[src]),
            )
            for src in sorted(grouped_counts.keys())
        ]

    def delete_source_file(self, source_file: str) -> None:
        """حذف جميع المقاطع التابعة لملف محاضرة معيّن وتنظيف أي نسخة مؤقتة له في الجلسة."""
        self.collection.delete(where={"source_file": source_file})
        if self.session_temp_dir is not None and self.session_temp_dir.exists():
            candidate = self.session_temp_dir / Path(source_file).name
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass

    def clear_session(self) -> None:
        """حذف جميع مقاطع الجلسة الحالية وتنظيف مجلدها المؤقت بالكامل."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:  # noqa: BLE001
            existing = self.collection.get()
            ids = existing.get("ids", [])
            if ids:
                self.collection.delete(ids=ids)

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        if self.session_temp_dir is not None and self.session_temp_dir.exists():
            shutil.rmtree(self.session_temp_dir, ignore_errors=True)
            try:
                self.session_temp_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

    def file_exists(self, file_hash: str) -> bool:
        """التحقق مما إذا كان الملف (بنفس البصمة) مفهرساً مسبقاً لتجنب التكرار."""
        if not file_hash or self.collection.count() == 0:
            return False
        existing = self.collection.get(where={"file_hash": file_hash}, limit=1)
        return len(existing.get("ids", [])) > 0

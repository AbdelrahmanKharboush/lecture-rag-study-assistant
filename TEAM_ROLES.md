# 🎓 دليل توزيع الأدوار والمناقشة الأكاديمية — مشروع AskMe

> **اسم المشروع:** **AskMe — مساعدك الدراسي الذكي** (Lecture RAG Study Assistant)  
> **التقنيات الأساسية:** Python · Streamlit · Google Gemini API (`google-genai` / `gemini-3.5-flash-lite`) · FastEmbed (ONNX Runtime) · ChromaDB · PyMuPDF · Pydantic · Pytest  
> **عدد أعضاء الفريق:** 10 أعضاء (توزيع متوازن للمسؤوليات البرمجية والوقت أثناء المناقشة الأكاديمية أمام لجنة التقييم).

---

## 📌 نظرة سريعة على توزيع الفريق ووقت المناقشة (إجمالي ~30 دقيقة)

- **العرض الفردي للأعضاء الـ 10:** 2 إلى 2.5 دقيقة لكل عضو (20–25 دقيقة إجمالاً) مع تسليم سلس من طبقة إلى التي تليها حسب مسار البيانات (Data Flow).
- **العرض العملي المباشر (Live Demo):** 5 دقائق في نهاية العرض (موضح بالتفصيل في نهاية هذا الملف).

| # | الاسم | الدور في المشروع | الملفات الرئيسية |
| :---: | :--- | :--- | :--- |
| **1** | **تيفا** | مهندس المعمارية والإعدادات وعقود البيانات | `src/config/models.py` · `src/config/settings.py` |
| **2** | **بوده** | مهندس استخلاص وتنظيف النصوص (PDF) | `src/ingestion/pdf_extractor.py` |
| **3** | **فاطمه** | مهندسة تقسيم النصوص وإدارة الـ Metadata | `src/ingestion/chunker.py` |
| **4** | **رحمه** | مهندسة التضمين المحلي ومعالجة اللغات | `src/vectorstore/embeddings.py` |
| **5** | **منه** | مهندسة قاعدة البيانات المتجهة والبحث الدلالي | `src/vectorstore/chroma_store.py` |
| **6** | **ناجي** | مهندس محرك الـ RAG ومنع الهلوسة | `src/rag/prompts.py` · `src/rag/rag_engine.py` |
| **7** | **صابر** | مهندس توليد الأسئلة التدريبية (MCQs) | `src/study_tools/mcq_generator.py` |
| **8** | **يوليوس** | مهندس التلخيص الدراسي الذكي | `src/study_tools/summarizer.py` |
| **9** | **علا** | مصممة واجهة المستخدم والتجاوب مع الموبايل | `src/ui/app.py` · `src/ui/components/*.py` |
| **10** | **مريم** | مهندسة النشر السحابي وعزل الجلسات والاختبارات | `tests/*.py` · `requirements.txt` · `run.bat` |

---

## 👥 تفاصيل الأدوار العشرة (تيفا حتى مريم)

---

### 🔹 العضو 1 — تيفا (Member 1): مهندس المعمارية والإعدادات وعقود البيانات (System Architect & Configuration Engineer)

#### 1. الملفات المسندة إليه والدوال والـ Classes الرئيسية
- **`src/config/models.py`** *(العقد المشترك للبيانات — Data Contracts)*:
  - `PageDocument`: يمثّل صفحة PDF واحدة مع `source_file` و `page_number` و `text` و `file_hash`.
  - `TextChunk`: يمثّل مقطعاً نصياً جاهزاً للتضمين مع `chunk_id` و `chunk_index` وبيانات المصدر.
  - `RetrievedChunk`: يربط `TextChunk` بدرجة التشابه `similarity_score` (بين 0 و 1).
  - `Citation` و `RAGAnswer`: هيكلة الإجابة الموثّقة بالمصادر وحالة التوثيق (`is_grounded`).
  - `MCQQuestion` و `MCQSet`: نموذج متوافق مع **Structured Outputs** في Gemini لضمان 4 خيارات وفهرس إجابة وتفسير ومصدر.
  - `SummaryMode` (Enum) و `StudySummary` و `IndexedFileInfo`.
- **`src/config/settings.py`**:
  - `Settings(BaseSettings)`: إدارة الإعدادات المركزية (`app_title`, `gemini_api_key`, `gemini_chat_model`, `chunk_size`, `min_similarity_score`, `llm_temperature`, إلخ) عبر `pydantic-settings`.
  - `load_streamlit_secrets_into_env()` و `_flatten_secrets()`: تحميل المفاتيح تلقائياً من `streamlit.secrets` عند النشر السحابي كـ Fallback آمن دون كسر التشغيل المحلي أو `pytest`.
  - `_ensure_writable_dir()` و `ensure_directories()`: ضمان قابلية الكتابة في مجلدات التخزين أو التحويل التلقائي إلى `/tmp` في البيئات السحابية المقيدة.
  - `get_settings()` و `_build_cached_settings()`: نمط Singleton مخبّأ مع إعادة محاولة ذكية إذا أُضيفت الـ Secrets لاحقاً.
- **`.env.example`** و **`.vscode/settings.json`** و **`src/config/__init__.py`**.

#### 2. نقاط العرض أمام اللجنة (2–3 دقائق)
1. استعراض **المعمارية الطبقية (Layered Modular Architecture)** للمشروع: فصل تام بين `config` و `ingestion` و `vectorstore` و `rag` و `study_tools` و `ui` و `tests`.
2. شرح فكرة **Contract-First Development**: كيف أتاح ملف `models.py` عمل 10 مطورين بالتوازي على فروع Git مختلفة بأقل تعارض دمج (Zero Merge Conflicts).
3. توضيح سلسلة أولوية تحميل الإعدادات (`os.environ` ← `.env` المحلي ← `st.secrets` السحابي) والتحقق من صحة القيم تلقائياً عبر Pydantic Validation (مثل `0.0 <= min_similarity_score <= 1.0`).

#### 3. أهم 3 أسئلة متوقعة من الدكاترة وإجاباتها
1. **س: لماذا استخدمتم Pydantic `BaseModel` و `BaseSettings` بدلاً من القواميس العادية (`dict`) و `os.getenv`؟**  
   **ج:** القواميس العادية لا تفرض نوع البيانات أو أسماء الحقول، مما يسبب أخطاء وقت التشغيل (Runtime Bugs) عند دمج عمل 10 أعضاء. أما Pydantic فيوفر Type Safety وتحققاً فورياً من الحدود (مثل ضمان 4 خيارات بالضبط في `MCQQuestion` ومنع قيم سالبة لأرقام الصفحات)، كما يُستخدم مباشرة كـ `response_schema` في Gemini API.
2. **س: ماذا يحدث لو شغّلتم المشروع في بيئة لا يوجد فيها `.env` (مثل Streamlit Cloud) أو في بيئة اختبار بدون Streamlit؟**  
   **ج:** دالة `load_streamlit_secrets_into_env()` تستورد `streamlit` داخل `try/except` وتقرأ `st.secrets` بأمان فقط للمفاتيح غير الموجودة محلياً؛ فإذا لم يكن التطبيق داخل Streamlit (مثل `pytest`) تتجاوز الخطوة بهدوء دون أي استثناء.
3. **س: لماذا لا يتم رفع ملف `.env` إلى GitHub وما البديل لباقي أعضاء الفريق؟**  
   **ج:** لحماية المفاتيح السرية (`GEMINI_API_KEY`) من التسريب، أضفنا `.env` إلى `.gitignore` ووفرنا `.env.example` كقالب قياسي ينسخه كل مطور محلياً (أو يُنشئه `run.bat` تلقائياً)، بينما تُدار المفاتيح سحابياً عبر Streamlit Secrets.

---

### 🔹 العضو 2 — بوده (Member 2): مهندس استخلاص وتنظيف النصوص (PDF Ingestion & Text Extraction Engineer)

#### 1. الملفات المسندة إليه والدوال والـ Classes الرئيسية
- **`src/ingestion/pdf_extractor.py`** و **`src/ingestion/__init__.py`**:
  - `PDFExtractor`:
    - `__init__(min_page_chars: int = 20)`: ضبط الحد الأدنى للأحرف لاعتبار الصفحة نصية صالحة.
    - `compute_file_hash(file_bytes: bytes) -> str`: حساب بصمة `SHA-256` (أول 16 خانة) لمحتوى الملف لمنع فهرسة نفس المحاضرة مرتين حتى لو تغيّر اسمها.
    - `clean_text(raw_text: str) -> str`: توحيد فواصل الأسطر وإزالة المسافات الزائدة مع الحفاظ على فواصل الفقرات (`\n\n`).
    - `extract_from_bytes(file_bytes: bytes, source_file: str) -> list[PageDocument]`: فتح الملف من الذاكرة مباشرة (`fitz.open(stream=file_bytes, filetype="pdf")`) دون الحاجة لكتابته على القرص، مع ترقيم الصفحات بدءاً من 1 (`enumerate(doc, start=1)`).
    - `extract_from_path(pdf_path)`: واجهة مساعدة للملفات المحلية والاختبارات.

#### 2. نقاط العرض أمام اللجنة (2–3 دقائق)
1. شرح خطوة إدخال المحاضرات: كيف يستقبل `PDFExtractor` بايتات الملف مباشرة من `st.file_uploader` في الذاكرة لسرعة وأمان أعلى.
2. إبراز **الحفاظ الدقيق على رقم الصفحة الحقيقي**: حتى عند تجاهل صفحة فارغة أو صفحة غلاف مصوّرة (مثل صفحة 2)، تحتفظ الصفحة التالية برقمها الحقيقي (`page_number = 3`) حتى تطابق الإحالة ما يراه الطالب في ملف الـ PDF.
3. توضيح دور بصمة `SHA-256` في منع التكرار (Deduplication) وتوفير وقت الفهرسة والذاكرة.

#### 3. أهم 3 أسئلة متوقعة من الدكاترة وإجاباتها
1. **س: لماذا اخترتم مكتبة `PyMuPDF` (`fitz`) بدلاً من `PyPDF2` أو `pypdf`؟**  
   **ج:** `PyMuPDF` مكتوبة بلغة C (`MuPDF`) فتتفوق في السرعة بشكل كبير، وتعطي نتائج أدق بكثير مع ملفات PDF ثنائية اللغة (العربية والإنجليزية) والشرائح الأكاديمية المليئة بالتنسيقات، كما تدعم القراءة المباشرة من `bytes` في الذاكرة.
2. **س: كيف يتعامل النظام مع ملفات PDF الممسوحة ضوئياً (Scanned Images) أو الصفحات الفارغة؟**  
   **ج:** يتحقق `PDFExtractor` من طول النص بعد التنظيف مقارنة بـ `min_page_chars = 20`؛ فيتجاهل الصفحات الفارغة لتجنب إدخال ضوضاء في قاعدة البيانات، وإذا لم تُستخرج أي صفحات صالحة يُظهر النظام تنبيهاً واضحاً للطالب بأن الملف قد يكون مصوّراً (ويمكن مستقبلاً دمج OCR مثل Tesseract أو Gemini Vision كامتداد).
3. **س: لماذا اعتمدتم على `SHA-256` لمحتوى الملف بدلاً من مقارنة اسم الملف فقط لمنع التكرار؟**  
   **ج:** لأن الطالب قد يرفع نفس المحاضرة باسمين مختلفين (مثل `lec1.pdf` و `lec1_copy.pdf`) أو يرفع نسختين محدثتين بنفس الاسم؛ البصمة تعتمد على المحتوى الفعلي للملف بدقة.

---

### 🔹 العضو 3 — فاطمه (Member 3): مهندسة تقسيم النصوص وإدارة البيانات الوصفية (Text Chunking & Metadata Engineer)

#### 1. الملفات المسندة إليها والدوال والـ Classes الرئيسية
- **`src/ingestion/chunker.py`**:
  - `TextChunker`:
    - `__init__(chunk_size: int = 1000, chunk_overlap: int = 200)`: تهيئة حجم المقطع والتداخل مع التحقق من أن `chunk_overlap < chunk_size` لمنع الحلقات اللانهائية، وتعريف فواصل ثنائية اللغة مرتّبة بالأولوية: `("\n\n", "\n", "۔", ".", "؟", "?", "!", "؛", " ")`.
    - `_split_single_text(text: str) -> list[str]`: خوارزمية تقسيم ذكية تبحث عن أقرب فاصل طبيعي (فقرة ثم سطر ثم جملة عربية/إنجليزية) في النصف الثاني من المقطع لتفادي قطع الجمل من منتصفها.
    - `chunk_pages(pages: list[PageDocument]) -> list[TextChunk]`: تحويل كل صفحة إلى مقاطع `TextChunk` مع توريث `source_file` و `page_number` و `file_hash` وتوليد معرّف فريد وثابت `chunk_id = f"{file_hash}_{source_file}_p{page_number}_c{idx}"`.
  - `process_pdf_to_chunks()`: دالة Pipeline تربط `PDFExtractor` و `TextChunker` مباشرة.

#### 2. نقاط العرض أمام اللجنة (2–3 دقائق)
1. شرح **لماذا لا نرسل كامل ملف الـ PDF مباشرة إلى LLM** (حدود نافذة السياق، التكلفة، تشتت الانتباه `Lost in the Middle`، وضعف دقة تحديد رقم الصفحة).
2. استعراض آلية اختيار الفواصل العربية والإنجليزية (`؟`, `؛`, `.`, `\n\n`) للحفاظ على وحدة المعنى (Semantic Coherence) داخل كل Chunk.
3. توضيح فائدة `chunk_id` الثابت في عملية `upsert` داخل ChromaDB (تحديث آمن بدون تضاعف المقاطع).

#### 3. أهم 3 أسئلة متوقعة من الدكاترة وإجاباتها
1. **س: ما الغرض من التداخل (`chunk_overlap = 200`) ولماذا لم تجعلوا الـ Overlap صفراً؟**  
   **ج:** عندما تقع معلومة مهمة أو تعريف علمي على الحد الفاصل بين مقطعين متتاليين، فإن وجود تداخل بنسبة ~20% يضمن عدم ضياع السياق بين نهاية المقطع الأول وبداية الثاني، مما يرفع دقة الاسترجاع الدلالي (Recall).
2. **س: كيف اخترتم `chunk_size = 1000` حرف تحديداً؟ وما أثر تكبيره أو تصغيره؟**  
   **ج:** حجم 1000 حرف (~150–180 كلمة) يمثّل توازناً عملياً: المقاطع الصغيرة جداً تفقد السياق، والكبيرة جداً تُضعف دقة الـ Embedding الدلالي وتجلب نصوصاً زائدة غير مرتبطة بالسؤال؛ كما أن القيمتين قابلتان للتعديل من `.env` دون تعديل الكود.
3. **س: لماذا تقسّمون كل صفحة على حدة بدلاً من دمج كامل الكتاب ثم تقسيمه؟**  
   **ج:** التقسيم على مستوى الصفحة يضمن أن كل `TextChunk` ينتمي بدقة 100% إلى رقم صفحة واحد محدد (`page_number`)، مما يجعل الاستشهاد بالمصدر `[اسم الملف - ص X]` دقيقاً وموثوقاً للطالب.

---

### 🔹 العضو 4 — رحمه (Member 4): مهندسة التضمين المحلي ومعالجة اللغات (Local Multilingual Embeddings Engineer)

#### 1. الملفات المسندة إليها والدوال والـ Classes الرئيسية
- **`src/vectorstore/embeddings.py`** و **`src/vectorstore/__init__.py`**:
  - `DEFAULT_FASTEMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"`: نموذج خفيف متعدد اللغات (يدعم العربية والإنجليزية بأبعاد 384) يعمل عبر **ONNX Runtime**.
  - `_load_fastembed_model(model_name, cache_dir)` (مزوّد بـ `@lru_cache(maxsize=2)`): تحميل النموذج مرة واحدة فقط في الذاكرة وحفظ ملفاته في مسار مؤقت قابل للكتابة (`tempfile.gettempdir()`).
  - `GeminiEmbeddingService`:
    - `__init__(settings, client, batch_size=32, model_name)`: يبقي على `self.client` الخاص بـ Gemini API لخدمة `generate_content` مع تشغيل التضمين محلياً عبر FastEmbed (Lazy Loading).
    - `_get_model()` و `_to_float_list(vector)`: تحويل متجهات NumPy إلى `list[float]` متوافقة مع ChromaDB.
    - `embed_documents(texts: list[str]) -> list[list[float]]`: تضمين مقاطع المحاضرات على دفعات (`batch_size=32`).
    - `embed_query(query: str) -> list[float]`: تضمين سؤال الطالب بنفس الفضاء المتجهي (Vector Space).

#### 2. نقاط العرض أمام اللجنة (2–3 دقائق)
1. شرح مفهوم **Semantic Embeddings**: تحويل النصوص العربية والإنجليزية إلى متجهات عددية بحيث تتقارب الجمل المتشابهة في المعنى حتى لو اختلفت الكلمات حرفياً (مثلاً: "الانتباه الذاتي" و "Self-Attention").
2. شرح **القرار الهندسي الأهم في المشروع**: الانتقال من Gemini Embedding API إلى **FastEmbed المحلي** مع الإبقاء على نفس الواجهة البرمجية (`Adapter Pattern`) فلم نحتج لتعديل سطر واحد في `RAGEngine` أو `MCQGenerator`.
3. توضيح ميزة الـ Lazy Loading والـ Caching (`@lru_cache`) لتسريع بدء تشغيل التطبيق وتقليل استهلاك الذاكرة.

#### 3. أهم 3 أسئلة متوقعة من الدكاترة وإجاباتها
1. **س: لماذا استخدمتم `FastEmbed` محلياً بدلاً من Gemini Embedding API؟**  
   **ج:** لثلاثة أسباب تقنية حقيقية واجهناها عملياً: (1) مفاتيح Google AI Studio الجديدة التي تبدأ بـ `AQ.` تعمل مع `generate_content` لكنها ترفض نقطة نهاية `BatchEmbedContents` بخطأ `401 ACCESS_TOKEN_TYPE_UNSUPPORTED`، (2) الفهرسة المحلية مجانية تماماً ولا تستهلك Rate Limits أو API Quota عند رفع محاضرات طويلة، (3) أسرع ولا تتأثر بانقطاع الشبكة أثناء التضمين.
2. **س: لماذا اخترتم `FastEmbed` (ONNX Runtime) بدلاً من `sentence-transformers` مع `PyTorch`؟**  
   **ج:** `PyTorch` ثقيل جداً (~2 GB) وقد يتجاوز حدود الذاكرة (1 GB RAM) والقرص في الاستضافة المجانية مثل Streamlit Community Cloud. بينما `FastEmbed` يعتمد على **ONNX Runtime** بدون PyTorch، فيكون أخف وأسرع على الـ CPU ومتوافقاً مع Windows و Linux (Python 3.10–3.14).
3. **س: لماذا اخترتم نموذج `paraphrase-multilingual-MiniLM-L12-v2` تحديداً؟**  
   **ج:** لأنه يدعم أكثر من 50 لغة منها العربية والإنجليزية في نفس الفضاء المتجهي (Cross-lingual)، ما يتيح للطالب طرح سؤال بالعربية والعثور على الفقرة المطابقة حتى لو كانت المحاضرة مكتوبة بالإنجليزية، مع حجم صغير وسرعة عالية.

---

### 🔹 العضو 5 — منه (Member 5): مهندسة قاعدة البيانات المتجهة والبحث الدلالي (Vector Database & Retrieval Engineer)

#### 1. الملفات المسندة إليها والدوال والـ Classes الرئيسية
- **`src/vectorstore/chroma_store.py`**:
  - توافق Linux المبكر: استبدال `sqlite3` بـ `pysqlite3` تلقائياً إذا كانت نسخة SQLite أقل من `3.35`.
  - `ChromaVectorStore`:
    - `__init__(persist_dir, collection_name, settings, use_ephemeral, session_temp_dir, persist_directory)`: يدعم الوضعين: **الدائم (`PersistentClient`)** للتشغيل المحلي والاختبارات، و**المعزول في الذاكرة (`EphemeralClient`)** لكل جلسة مستخدم على السحابة.
    - `add_chunks(chunks, embeddings)`: تنفيذ `upsert` للمقاطع مع Metadata (`source_file`, `page_number`, `chunk_index`, `file_hash`).
    - `search(query_embedding, top_k, source_files, min_score) -> list[RetrievedChunk]`: بحث دلالي عبر فهرس HNSW بمسافة **Cosine**، مع تحويل المسافة إلى درجة تشابه (`1.0 - distance`)، ودعم الفلترة بملف واحد أو عدة ملفات (`$in`) وبوابة الحد الأدنى للتشابه.
    - `get_chunks_by_source(source_file, page_range)`: استرجاع مقاطع محاضرة مرتّبة حسب `(page_number, chunk_index)` لاستخدامها في التلخيص وتوليد الأسئلة.
    - `list_indexed_files()`, `file_exists(file_hash)`, `delete_source_file(source_file)`, `clear_session()`.

#### 2. نقاط العرض أمام اللجنة (2–3 دقائق)
1. شرح آلية تخزين المقاطع مع الـ Metadata داخل **ChromaDB** ولماذا اعتمدنا مسافة **Cosine Similarity** (`hnsw:space: cosine`).
2. توضيح كيف يخدم `ChromaVectorStore` ثلاث حالات استخدام مختلفة: البحث الدلالي في المحادثة (`search`)، الاسترجاع المرتّب بالصفحات للتلخيص والأسئلة (`get_chunks_by_source`)، وإدارة الملفات (`list_indexed_files`, `delete_source_file`, `clear_session`).
3. شرح معادلة تحويل Cosine Distance إلى Similarity Score وفلترة المحاضرات المختارة عبر `where`.

#### 3. أهم 3 أسئلة متوقعة من الدكاترة وإجاباتها
1. **س: لماذا اخترتم ChromaDB بدلاً من FAISS أو قاعدة بيانات تقليدية مثل MySQL؟**  
   **ج:** قواعد البيانات التقليدية تبحث بالتطابق اللفظي فقط لا بالمعنى الدلالي. ومقارنةً بـ FAISS (التي تخزّن المتجهات فقط وتتطلب بناء طبقة منفصلة لإدارة النصوص والـ Metadata والحذف)، توفّر ChromaDB تخزين المتجهات + النصوص + فلترة الـ Metadata (`source_file`, `page_number`) + الحذف الفوري في حزمة واحدة خفيفة.
2. **س: لماذا استخدمتم `Cosine Similarity` بدلاً من `Euclidean Distance (L2)`؟**  
   **ج:** لأن التشابه النصي يعتمد على اتجاه المتجه (المعنى الدلالي) وليس على طول النص؛ فمقطع طويل ومقطع قصير يحملان نفس الفكرة تكون الزاوية بينهما صغيرة (`Cosine Similarity` قريبة من 1)، كما أنها تعطي مقياساً مفهوماً بين 0 و 1 يسهل وضع عتبة رفض (`min_similarity_score`) عليه.
3. **س: كيف ضمنتم عمل ChromaDB على بيئة Linux في Streamlit Cloud بدون خطأ `sqlite3`؟**  
   **ج:** أضفنا `pysqlite3-binary; sys_platform == "linux"` في `requirements.txt` (فتُثبّت على Linux فقط دون تعطيل Windows)، مع فحص تلقائي قبل استيراد `chromadb` يستبدل `sys.modules["sqlite3"]` بـ `pysqlite3` فقط إذا كانت نسخة النظام أقل من `3.35.0`.

---

### 🔹 العضو 6 — ناجي (Member 6): مهندس محرك الاسترجاع والتوليد ومنع الهلوسة (RAG Engine & Anti-Hallucination Engineer)

#### 1. الملفات المسندة إليه والدوال والـ Classes الرئيسية
- **`src/rag/prompts.py`**:
  - `NO_ANSWER_MESSAGE`: رسالة اعتذار موحّدة عند غياب المعلومة في المحاضرات.
  - `RAG_SYSTEM_INSTRUCTION`: تعليمات نظام صارمة تمنع المعرفة الخارجية وتُلزم النموذج بصيغة `[اسم الملف - ص رقم الصفحة]` بعد كل معلومة.
  - `format_context_blocks(retrieved_chunks)`: تنسيق المقاطع المسترجعة مع المصدر والصفحة ودرجة التشابه.
  - `build_rag_user_prompt(question, retrieved_chunks, chat_history)`: دمج آخر 4 رسائل من المحادثة كسياق فهم فقط (وليس كمصدر حقائق) مع المقاطع المسترجعة وسؤال الطالب.
- **`src/rag/rag_engine.py`** و **`src/rag/__init__.py`**:
  - `RAGEngine`:
    - `_extract_unique_citations(retrieved_chunks) -> list[Citation]`: استخراج مصادر فريدة بدون تكرار `(source_file, page_number)` مع مقتطف 200 حرف لكل مصدر.
    - `answer_question(question, source_files, top_k, chat_history) -> RAGAnswer`: تنفيذ خط الـ RAG الكامل (`Embed Query` → `Retrieve` → `Similarity Gate` → `Grounded Gemini Generation` → `Citations`).

#### 2. نقاط العرض أمام اللجنة (2–3 دقائق)
1. استعراض **دورة الـ RAG الكاملة** خطوة بخطوة من سؤال الطالب حتى عودة `RAGAnswer`.
2. شرح **الدفاع متعدد الطبقات ضد الهلوسة (Multi-Layer Anti-Hallucination)**:
   - الطبقة 1: **بوابة التشابه (`MIN_SIMILARITY_SCORE = 0.35`)** — إذا لم يتجاوز أي مقطع العتبة، نرفض الإجابة فوراً دون استدعاء Gemini أصلاً!
   - الطبقة 2: **تعليمات النظام الصارمة (`RAG_SYSTEM_INSTRUCTION`)** وإلزام الاستشهاد `[الملف - ص X]`.
   - الطبقة 3: **درجة حرارة منخفضة (`LLM_TEMPERATURE = 0.15`)** لتقليل التخمين الإبداعي.
   - الطبقة 4: **بطاقات المصادر الموثّقة (`Citation` + `excerpt`)** ليتحقق الطالب بنفسه من النص الأصلي في المحاضرة.

#### 3. أهم 3 أسئلة متوقعة من الدكاترة وإجاباتها
1. **س: كيف تمنعون الهلوسة (Hallucination) إذا سأل الطالب سؤالاً عاماً خارج المحاضرات مثل "ما عاصمة فرنسا"؟**  
   **ج:** أولاً، بوابة التشابه في `vector_store.search(..., min_score=0.35)` ترفض المقاطع غير المرتبطة فترجع قائمة فارغة، وعندها يرجع `RAGEngine` فوراً `NO_ANSWER_MESSAGE` مع `is_grounded=False` **دون استدعاء `generate_content` أصلاً** (مما يمنع الهلوسة ويوفر التكلفة). وثانياً، حتى لو عبر مقطع ضعيف، فإن `RAG_SYSTEM_INSTRUCTION` و `temperature=0.15` يلزمان النموذج بالاعتذار إذا لم توجد الإجابة صراحةً في النص.
2. **س: كيف تعاملتم مع أسئلة المتابعة (Follow-up Questions) دون أن تتحول المحادثة السابقة لمصدر هلوسة؟**  
   **ج:** في `build_rag_user_prompt()` نمرر آخر 4 رسائل فقط من `chat_history` تحت عنوان صريح: *"سياق المحادثة السابقة (للفهم فقط، وليس مصدراً للمعلومات)"*، بينما تبقى المقاطع المسترجعة من ChromaDB هي المصدر الوحيد المسموح بالاستشهاد منه.
3. **س: لماذا تعتمدون على `gemini-3.5-flash-lite` بدرجة حرارة `0.15`؟**  
   **ج:** لأنه سريع الاستجابة ومناسب للتطبيقات التفاعلية ومتاح للحسابات الجديدة، ودرجة الحرارة `0.15` تجعل اختيار التوكنات شبه حتمي (Deterministic) فتلتزم الإجابة بنص المحاضرة وتقل الانحرافات اللغوية أو التأليف.

---

### 🔹 العضو 7 — صابر (Member 7): مهندس توليد الأسئلة التدريبية المهيكلة (Structured MCQ Generation Engineer)

#### 1. الملفات المسندة إليه والدوال والـ Classes الرئيسية
- **`src/study_tools/mcq_generator.py`** و **`src/study_tools/__init__.py`**:
  - `MCQGenerator`:
    - `__init__(embedding_service, vector_store, settings, client)`.
    - `_build_context(chunks, max_chars=18000)`: تجميع مقاطع المحاضرة مع وسم `[الملف | ص X]` ضمن حد آمن للأحرف لمنع تجاوز نافذة السياق.
    - `generate_mcqs(source_file, num_questions=5, difficulty="متوسط", topic_focus="", page_range=None) -> MCQSet`:
      - يدعم **نمطي استرجاع**: بحث دلالي مركّز إذا حدد الطالب `topic_focus`، أو استرجاع مقاطع المحاضرة الكاملة/نطاق صفحات عبر `get_chunks_by_source`.
      - يستدعي Gemini مع **`response_mime_type="application/json"`** و **`response_schema=MCQSet`** لضمان مخرجات JSON مهيكلة ومطابقة لـ Pydantic.

#### 2. نقاط العرض أمام اللجنة (2–3 دقائق)
1. توضيح القيمة التعليمية لميزة الـ MCQs: تحويل المحاضرة من قراءة سلبية إلى **اختبار ذاتي تفاعلي (Active Recall)** مع تصحيح فوري وتفسير ورقم صفحة لكل سؤال.
2. شرح تقنية **Structured Outputs** (`response_schema=MCQSet`): كيف ضمنّا أن يعيد النموذج دائماً JSON سليماً بـ 4 خيارات بالضبط وفهرس الإجابة الصحيحة بدون الحاجة لـ Regex هش قد ينكسر.
3. شرح المرونة في تخصيص الاختبار: عدد الأسئلة (1–15)، مستوى الصعوبة (سهل/متوسط/متقدم)، والتركيز على موضوع فرعي عبر البحث الدلالي.

#### 3. أهم 3 أسئلة متوقعة من الدكاترة وإجاباتها
1. **س: لماذا استخدمتم Structured Outputs (`response_schema=MCQSet`) بدلاً من الطلب من النموذج كتابة الأسئلة كنص عادي ثم قصّه بـ Regex؟**  
   **ج:** النص الحر قد يتغير تنسيقه من استدعاء لآخر (مثلاً `A)` بدلاً من `1.`) فيكسر الواجهة والتصحيح التلقائي. أما `response_schema=MCQSet` فيُجبر النموذج على مستوى التوليد (Constrained Decoding) على إخراج JSON يطابق تماماً حقول `MCQQuestion` مع التحقق عبر `MCQSet.model_validate_json()`.
2. **س: كيف تضمنون أن الأسئلة مبنية على المحاضرة وليست أسئلة عامة من الإنترنت؟**  
   **ج:** نمرّر نصوص المقاطع المسترجعة فقط مع أرقام صفحاتها في الـ Prompt، ونضبط `temperature=0.3` (توازن بين تنوع صياغة الأسئلة والالتزام بالمحتوى)، ونلزم النموذج بإرجاع `source_file` و `page_number` و `explanation` مستندة للنص المرفق.
3. **س: ماذا يحدث عند طلب أسئلة حول موضوع معيّن داخل محاضرة طويلة (مثلاً 60 صفحة)؟**  
   **ج:** عند إدخال `topic_focus`، يحوّل `MCQGenerator` الموضوع إلى Embedding ويبحث دلالياً عن أفضل `max(6, num_questions * 2)` مقاطع داخل المحاضرة المختارة فقط، فيركّز التوليد على الصفحات المعنية مباشرة ضمن حد `max_chars=18000`.

---

### 🔹 العضو 8 — يوليوس (Member 8): مهندس التلخيص الدراسي الذكي (Academic Study Summarizer Engineer)

#### 1. الملفات المسندة إليه والدوال والـ Classes الرئيسية
- **`src/study_tools/summarizer.py`**:
  - `LectureSummarizer`:
    - `MODE_INSTRUCTIONS`: قاموس يربط كل نمط في `SummaryMode` بتعليمات أكاديمية متخصصة:
      1. `SummaryMode.KEY_POINTS` (*نقاط رئيسية سريعة* للمراجعة ليلة الامتحان).
      2. `SummaryMode.DETAILED` (*ملخص شامل للمذاكرة* بعناوين فرعية وعلاقات وأمثلة).
      3. `SummaryMode.GLOSSARY` (*أهم المصطلحات والتعريفات* في صورة قائمة/جدول علمي).
    - `_format_chunks(chunks, max_chars=24000)`: تجهيز النص بترتيب الصفحات مع وسم `[ص X]`.
    - `summarize_lecture(source_file, mode=SummaryMode.KEY_POINTS, page_range=None) -> StudySummary`: استرجاع مقاطع المحاضرة مرتّبة، استخراج `covered_pages`، توليد ملخص Markdown موثّق بأرقام الصفحات، وإرجاع `StudySummary` قابل للتحميل كملف `.md`.

#### 2. نقاط العرض أمام اللجنة (2–3 دقائق)
1. شرح الفرق بين سؤال RAG (استرجاع Top-K مقاطع فقط) والتلخيص الدراسي (استرجاع مقاطع المحاضرة **مرتّبة زمنياً حسب رقم الصفحة** عبر `get_chunks_by_source` للحفاظ على التسلسل المنطقي للدرس).
2. استعراض الأنماط الثلاثة للتلخيص وكيف يلبّي كل نمط احتياجاً دراسياً مختلفاً (مراجعة سريعة، فهم عميق، حفظ المصطلحات).
3. إبراز توثيق `[ص X]` بجانب كل نقطة وإمكانية تصدير الملخص كملف Markdown (`summary_<file>.md`).

#### 3. أهم 3 أسئلة متوقعة من الدكاترة وإجاباتها
1. **س: لماذا لم تستخدموا البحث الدلالي (`search`) في التلخيص كما فعلتم في المحادثة؟**  
   **ج:** لأن البحث الدلالي يرجّع أكثر `Top-K` مقاطع تشابهاً مع استعلام واحد فقط، مما يؤدي لإغفال أجزاء مهمة من المحاضرة وخلط ترتيب الأفكار. أما `get_chunks_by_source()` فيسترجع مقاطع المحاضرة مرتّبة حسب `(page_number, chunk_index)` فيعطي ملخصاً مترابطاً وشاملاً.
2. **س: كيف تتعاملون مع المحاضرات الطويلة جداً التي قد تتجاوز حد السياق؟**  
   **ج:** في النسخة الحالية نطبّق سقفاً آمناً (`max_chars=24000`) مع عرض `covered_pages` الفعلية للطالب ودعم `page_range` لتحديد فصول معينة، كما أن البنية جاهزة للتوسع بأسلوب **Map-Reduce Summarization** (تلخيص كل مجموعة صفحات ثم دمجها في ملخص نهائي).
3. **س: لماذا أضفتم وسم `[ص X]` داخل الملخص؟**  
   **ج:** لأن الملخص أداة مساعدة للمذاكرة وليس بديلاً أعمى عن المحاضرة؛ وجود `[ص X]` يمكّن الطالب من الرجوع فوراً إلى الشريحة أو المعادلة أو الرسم التوضيحي في الـ PDF الأصلي عند الحاجة.

---

### 🔹 العضو 9 — علا (Member 9): مصممة واجهة المستخدم التفاعلية والتجاوب مع الموبايل (UI/UX & Mobile Responsive Frontend Engineer)

#### 1. الملفات المسندة إليها والدوال والـ Classes الرئيسية
- **`src/ui/app.py`** *(طبقة العرض والتنسيق)*:
  - `inject_rtl_styles()`: تنسيق عربي **RTL** متكامل + قواعد **`@media (max-width: 768px)`** للتجاوب الكامل مع الهواتف في الوضع الطولي (Portrait Mode).
  - `main()`: تهيئة الصفحة (`initial_sidebar_state="collapsed"`, `layout="wide"`), عرض هوية **AskMe** الديناميكية (`settings.app_title`)، وتنظيم التبويبات الثلاثة (`💬 المحادثة`، `📝 أسئلة (MCQs)`، `📑 الملخصات`).
- **`src/ui/components/sidebar.py`**:
  - `render_sidebar()` و `_clear_store_safely()`: رفع ملفات PDF متعددة، شريط التقدم (`st.progress`)، معالجة الأخطاء لكل ملف على حدة بـ `try...except`، فلترة البحث بـ `st.multiselect`، حذف ملف مفرد `🗑️`، وزر **🧹 مسح جميع ملفات الجلسة**.
- **`src/ui/components/chat_tab.py`**:
  - `render_chat_tab()`: واجهة محادثة تفاعلية (`st.chat_message`, `st.chat_input`) مع بطاقات مصادر قابلة للطي (`st.expander`) تعرض اسم الملف ورقم الصفحة والمقتطف.
- **`src/ui/components/study_tabs.py`**:
  - `render_mcq_tab()`: عرض الأسئلة كـ Radio Buttons وتصحيحها وحساب الدرجة النهائية (`st.metric`) مع إظهار التفسير والمصدر.
  - `render_summary_tab()`: اختيار نمط التلخيص، عرض Markdown والصفحات المغطاة، وزر `st.download_button`.

#### 2. نقاط العرض أمام اللجنة (2–3 دقائق)
1. استعراض تقسيم الواجهة إلى مكونات مستقلة (`sidebar`, `chat_tab`, `study_tabs`, `app`) لسهولة الصيانة وتجربة المستخدم السريعة.
2. شرح التحدي الهندسي الذي حلّه الفريق في **دعم العربية RTL + الموبايل (Portrait Mode)**:
   - إبقاء الهيكل الخارجي لـ Streamlit (`.stApp`, `stAppViewContainer`) على `LTR` مع تطبيق `RTL` داخل المحتوى فقط لمنع انقلاب حركة القائمة الجانبية إلى منتصف الشاشة.
   - تحويل القائمة الجانبية على الموبايل إلى **Drawer** بعرض `85vw` يختفي تماماً عند `aria-expanded="false"`، وفتح التطبيق بـ `initial_sidebar_state="collapsed"`.
   - تكديس الأعمدة (`st.columns`) رأسياً بعرض `100%` ومنع تكسير الحروف العربية الفردي (`word-break: normal; overflow-wrap: break-word`).
3. إبراز المرونة ضد الأخطاء (`try...except` في الـ Sidebar) حتى لا يتوقف التطبيق عند رفع ملف تالف.

#### 3. أهم 3 أسئلة متوقعة من الدكاترة وإجاباتها
1. **س: لماذا واجهتم مشكلة تداخل القائمة الجانبية على الموبايل عند تفعيل RTL وكيف حللتموها؟**  
   **ج:** Streamlit يعتمد داخلياً على `LTR` في حساب إزاحة إغلاق الشريط الجانبي (`translateX(-100%)` و `margin-left`). عندما وُضع `direction: rtl` على `.stApp` انعكست الإزاحة فبقيت القائمة فوق منتصف الشاشة. الحل كان إبقاء الهيكل الخارجي `direction: ltr` وحصر `direction: rtl` داخل حاويات المحتوى فقط، مع قواعد صريحة لـ `aria-expanded="false/true"` كدرج منزلق `85vw` وبدء الصفحة بـ `initial_sidebar_state="collapsed"`.
2. **س: كيف تمنعون فقدان سجل المحادثة أو الأسئلة عند كل تفاعل (Rerun) في Streamlit؟**  
   **ج:** لأن Streamlit يعيد تنفيذ السكربت مع كل ضغطة زر، خزّنا حالة الجلسة (`chat_messages`, `current_mcq_set`, `mcq_submitted`, `current_summary`, `uploader_version`) داخل `st.session_state` فتبقى محفوظة طوال جلسة الطالب وتُصفَّر فقط عند طلب المسح.
3. **س: لماذا اخترتم Streamlit لبناء الواجهة بدلاً من React + FastAPI؟**  
   **ج:** لأن Streamlit يتيح بناء واجهة تفاعلية حديثة (محادثة، رفع ملفات، اختبارات، تحميل تقارير) بلغة Python بالكامل في وقت قياسي مع نشر مجاني فوري على Streamlit Community Cloud، مما يسمح للفريق بالتركيز على جودة محرك الـ RAG ودقة الإجابات.

---

### 🔹 العضو 10 — مريم (Member 10): مهندسة النشر السحابي وعزل الجلسات وضمان الجودة (Cloud DevOps, Session Isolation & QA Engineer)

#### 1. الملفات المسندة إليها والدوال والـ Classes الرئيسية
- **عزل الجلسات في `src/ui/app.py`**:
  - `init_embedding_service(_settings)` (`@st.cache_resource`): مشاركة النموذج المحمّل فقط (بلا حالة — Stateless) لتوفير الذاكرة على السيرفر.
  - `get_session_services(settings, embedding_service)`: إنشاء `session_id = uuid.uuid4().hex` داخل `st.session_state` وتخصيص `ChromaVectorStore` معزول (`use_ephemeral=True`, `collection_name=f"askme_session_{session_id}"`, مجلد مؤقت خاص)، مع حماية ضد الـ Hot Reload عبر `inspect.signature` و `importlib.reload`.
- **ملفات النشر وتجربة المطور (DevOps & DX)**:
  - `requirements.txt` (تعليقات ASCII نظيفة + `pysqlite3-binary; sys_platform == "linux"` + `fastembed>=0.5.0`)، `packages.txt`، `.gitignore`، `run.bat` (One-Click Run على Windows)، `.vscode/launch.json` (تشغيل بـ `F5`)، `README.md`.
- **حزمة الاختبارات الآلية (`pytest` — 11 اختباراً ناجحاً 100%)**:
  - `pytest.ini` و `tests/conftest.py` (`test_settings`, `sample_pages`, `sample_chunks`, `mock_fastembed_loader`, `mock_gemini_client`).
  - `tests/test_ingestion.py` (3 اختبارات): حفظ أرقام الصفحات وتجاهل الفارغ، حدود الـ Chunker، ورفض `overlap` غير صالح.
  - `tests/test_vectorstore.py` (4 اختبارات): `embed_documents`/`embed_query`، دورة حياة ChromaDB، عزل جلسات المستخدمين وتنظيف الملفات المؤقتة (`test_per_session_isolation_and_cleanup`)، والاختبار الحقيقي لـ `get_session_services` بدون محاكاة (`test_get_session_services_real_instantiation_and_isolation`).
  - `tests/test_rag_and_study.py` (4 اختبارات): الإجابة الموثّقة بالمصادر، **رفض الإجابة ومنع الهلوسة بدون استدعاء LLM**، توليد MCQs والملخصات، وقراءة `st.secrets`.

#### 2. نقاط العرض أمام اللجنة (2–3 دقائق)
1. شرح مشكلة الخصوصية الحقيقية التي حلّها الفريق عند النشر السحابي: الانتقال من قاعدة بيانات مشتركة إلى **عزل كامل لكل زائر (Per-Session Isolation)** دون مضاعفة استهلاك الذاكرة (مشاركة نموذج FastEmbed فقط في `@st.cache_resource` وعزل بيانات كل مستخدم في `st.session_state` + `EphemeralClient` + `uuid4`).
2. استعراض استراتيجية **الاختبار الآلي بدون تكلفة API (`pytest`)**: تشغيل 11 اختباراً تغطي كامل الطبقات في أقل من 6 ثوانٍ باستخدام Fixtures و Mocks ذكية، بالإضافة لاختبار حقيقي لـ `get_session_services`.
3. شرح دورة Git الجماعية (`main` للإنتاج ← `develop` للدمج ← فروع `feature/*` للأعضاء) وسهولة التشغيل بـ `run.bat` و `F5` والنشر التلقائي (CI/CD) على Streamlit Community Cloud.

#### 3. أهم 3 أسئلة متوقعة من الدكاترة وإجاباتها
1. **س: كيف ضمنتم عزل ملفات كل مستخدم على الرابط العام في Streamlit Cloud بدون أن يرى مستخدم ملفات مستخدم آخر؟**  
   **ج:** أخرجنا `ChromaVectorStore` و `RAGEngine` من `@st.cache_resource` (العام لكل الزوار) ونقلناها إلى `st.session_state` (الخاص بكل جلسة متصفح)، وأنشأنا لكل زائر `session_id = uuid.uuid4().hex` ومجموعة ChromaDB مؤقتة ومستقلة باسم `askme_session_{session_id}` عبر `EphemeralClient`؛ وعند حذف الملفات أو مسح الجلسة يُستدعى `clear_session()` لتنظيف الذاكرة والملفات المؤقتة فوراً.
2. **س: ألا يستهلك عزل الجلسات ذاكرة كبيرة إذا فتح 10 طلاب الرابط في نفس الوقت؟**  
   **ج:** لا، لأن المكوّن الثقيل الوحيد في الذاكرة هو نموذج `FastEmbed` ONNX، وهو **بلا حالة (Stateless)** لذلك أبقيناه مشتركاً مرة واحدة في `@st.cache_resource`؛ أما ما يُنشأ لكل جلسة فهو فقط متجهات مقاطع ملفات ذلك الطالب (بضعة كيلوبايتات) وتُحرر عند المسح أو انتهاء الجلسة.
3. **س: كيف تختبرون محرك الـ RAG ومنع الهلوسة آلياً دون استهلاك رصيد Gemini API؟**  
   **ج:** في `tests/conftest.py` وفرنا `mock_gemini_client` و `mock_fastembed_loader`، وفي `test_rag_engine_refuses_when_no_relevant_chunks` نتحقق صراحةً بـ `mock_gemini_client.models.generate_content.assert_not_called()` أن النظام يرفض السؤال خارج النطاق قبل حتى الوصول إلى الـ API.

---

## 🔄 جدول ربط الأعضاء العشرة بسير العمل الكامل (End-to-End Data Flow)

```mermaid
flowchart LR
    M1["1. تيفا: Config & Models (settings.py, models.py)"] -.-> M2
    U["الطالب يرفع PDF أو يطرح سؤالاً"] --> M9["9. علا: Streamlit UI (sidebar.py, chat_tab.py)"]
    M9 --> M2["2. بوده: PDF Extractor (PyMuPDF + SHA-256)"]
    M2 --> M3["3. فاطمه: Text Chunker (1000 chars + 200 overlap)"]
    M3 --> M4["4. رحمه: Local FastEmbed (MiniLM Multilingual)"]
    M4 --> M5["5. منه: ChromaDB Store (Cosine + Metadata Filter)"]
    M5 --> M6["6. ناجي: RAG Engine (Similarity Gate + Citations)"]
    M5 --> M7["7. صابر: MCQ Generator (Structured JSON Output)"]
    M5 --> M8["8. يوليوس: Summarizer (3 Study Modes + Pages)"]
    M6 --> M9
    M7 --> M9
    M8 --> M9
    M10["10. مريم: Cloud Isolation & QA (Session UUID, 11 Pytest Tests)"] -.-> M5
    M10 -.-> M9
```

| المرحلة في Data Flow | العضو المسؤول | المُدخل (Input) | المعالجة الأساسية (Processing) | المُخرج (Output) |
| :--- | :--- | :--- | :--- | :--- |
| **0. الإعدادات والعقود** | **تيفا (M1)** | `.env` / `st.secrets` | تحميل الإعدادات وتوحيد Pydantic Models | `Settings` + Data Contracts |
| **1. استقبال الملفات** | **علا (M9)** | ملفات PDF من المتصفح | واجهة الرفع + شريط التقدم + حماية `try/except` | `file_bytes` + `source_file` |
| **2. استخلاص النصوص** | **بوده (M2)** | `file_bytes` | استخراج النصوص عبر `PyMuPDF` + تنظيف + `SHA-256` | `list[PageDocument]` |
| **3. التقسيم والـ Metadata** | **فاطمه (M3)** | `list[PageDocument]` | تقسيم متداخل يحترم العربية/الإنجليزية | `list[TextChunk]` مع `chunk_id` |
| **4. التضمين المحلي** | **رحمه (M4)** | نصوص المقاطع / السؤال | توليد متجهات دلالية محلياً عبر `FastEmbed` | `list[list[float]]` (384-dim) |
| **5. التخزين والبحث الدلالي** | **منه (M5)** | مقاطع + متجهات | `upsert` / بحث Cosine + فلترة بالملف والعتبة | `list[RetrievedChunk]` |
| **6. الإجابة ومنع الهلوسة** | **ناجي (M6)** | سؤال + `RetrievedChunk` | بوابة التشابه + Prompt صارم + `gemini-3.5-flash-lite` | `RAGAnswer` + `list[Citation]` |
| **7. توليد الاختبارات** | **صابر (M7)** | ملف/موضوع + مقاطع | Structured JSON Output عبر `MCQSet` | `MCQSet` (4 خيارات + تفسير + ص) |
| **8. التلخيص الدراسي** | **يوليوس (M8)** | مقاطع مرتّبة بالصفحات | تلخيص بـ 3 أنماط مع توثيق `[ص X]` | `StudySummary` (Markdown) |
| **9. العرض والتجاوب** | **علا (M9)** | نتائج RAG / MCQ / Summary | عرض RTL متجاوب للموبايل (Drawer + Tabs) | واجهة تفاعلية وتصحيح وتحميل |
| **10. العزل والجودة والنشر** | **مريم (M10)** | الجلسات والكود الكامل | `uuid4` + `EphemeralClient` + 11 اختبار `pytest` + Cloud | تطبيق سحابي آمن ومعزول 100% |

---

## 🎬 سيناريو العرض العملي المباشر أمام اللجنة (5-Minute Live Demo Script)

> **تجهيز قبل الدخول للجنة (دقيقتان مسبقاً):**
> - جهّز ملف PDF دراسي حقيقي (يفضّل 5–10 صفحات، يحتوي على نصوص عربية أو إنجليزية واضحة، مثل محاضرة ذكاء اصطناعي أو شبكات) محفوظاً على سطح المكتب.
> - افتح رابط التطبيق المنشور على **Streamlit Community Cloud** في نافذة متصفح عادية، وافتح نافذة **Incognito / متصفح متخفٍ** بجانبها (أو على هاتف محمول) لإثبات عزل الجلسات والتجاوب.
> - **خطة بديلة (Backup Plan):** جهّز `run.bat` محلياً على اللابتوب في حال ضعف إنترنت القاعة.

| التوقيت | المسؤول | الخطوة العملية على الشاشة | الرسالة التي تُقال للجنة |
| :--- | :--- | :--- | :--- |
| **0:00 – 0:45** | **علا + بوده** | 1. فتح رابط **AskMe** (يظهر الشريط الجانبي مطوياً تلقائياً والواجهة نظيفة).<br>2. الضغط على زر `>>` لفتح **مكتبة AskMe** وإظهار رسالة الخصوصية وقائمة المحاضرات الفارغة.<br>3. رفع ملف المحاضرة والضغط على **🚀 معالجة وفهرسة الملفات**. | *"تلاحظون سرعة الفهرسة لأن التضمين يعمل محلياً عبر FastEmbed بدون API، والنظام استخرج X صفحة و Y مقطعاً مع الحفاظ على رقم كل صفحة."* |
| **0:45 – 1:45** | **ناجي** | 1. طرح سؤال دقيق موجود في صفحة محددة من المحاضرة (مثلاً ص 4).<br>2. إظهار الإجابة الموثّقة بصيغة `[اسم الملف - ص 4]` ثم فتح **📌 المصادر وأرقام الصفحات** لقراءة المقتطف المطابق.<br>3. طرح سؤال **خارج محتوى المحاضرة تماماً** (مثلاً: *"من فاز بكأس العالم 2022؟"*). | *"عندما كانت المعلومة موجودة أجاب AskMe بدقة مع رقم الصفحة والمقتطف. وعندما سألنا خارج المحاضرة، بوابة التشابه رفضت السؤال فوراً دون أي هلوسة."* |
| **1:45 – 2:45** | **صابر** | 1. الانتقال لتبويب **📝 أسئلة (MCQs)**.<br>2. اختيار المحاضرة، عدد الأسئلة `3`، صعوبة `متوسط`، والضغط على **✨ توليد الأسئلة التدريبية**.<br>3. اختيار إجابة صحيحة وأخرى خاطئة عمداً ثم الضغط على **✅ تصحيح الإجابات**. | *"الأسئلة تُولَّد كـ Structured JSON مضمون الصلاحية بـ 4 خيارات، والتصحيح يعرض النتيجة النهائية والتفسير ورقم الصفحة المرجعية لكل سؤال."* |
| **2:45 – 3:30** | **يوليوس** | 1. الانتقال لتبويب **📑 الملخصات**.<br>2. اختيار نمط **نقاط رئيسية سريعة** (أو **أهم المصطلحات والتعريفات**) والضغط على **🧠 إنشاء الملخص**.<br>3. استعراض علامات `[ص X]` داخل الملخص والضغط على **⬇️ تحميل الملخص (Markdown)**. | *"الملخص مبني على ترتيب الصفحات الفعلي للمحاضرة وموثّق بأرقام الصفحات وجاهز للتحميل والمذاكرة دون إنترنت."* |
| **3:30 – 4:15** | **مريم + علا** | 1. فتح **النافذة المتخفية (Incognito)** (أو شاشة الهاتف في الوضع الطولي) على نفس الرابط العام.<br>2. إثبات أن الزائر الثاني يجد **قائمة محاضرات فارغة تماماً** ولا يرى ملفات الزائر الأول.<br>3. إظهار تجاوب الواجهة على شاشة الموبايل الطولية وفتح/إغلاق الدرج الجانبي بسلاسة.<br>4. العودة للنافذة الأولى والضغط على **🧹 مسح جميع ملفات الجلسة**. | *"كل زائر يحصل على جلسة معزولة بـ UUID وقاعدة ChromaDB مؤقتة خاصة به فقط، والواجهة متجاوبة بالكامل على الموبايل في الوضع الطولي."* |
| **4:15 – 5:00** | **تيفا + مريم** | 1. إظهار طرفية VS Code وتشغيل الأمر `py -m pytest` أمام اللجنة (`11 passed`).<br>2. إظهار مستودع GitHub وفرعي `main` و `develop` والـ Commits المنظمة. | *"أخيراً، كامل طبقات المشروع مغطاة بـ 11 اختباراً آلياً تعمل في ثوانٍ بدون تكلفة API لضمان جودة الدمج بين الأعضاء العشرة. شكراً لاستماعكم، ونسعد بأسئلتكم."* |

# 🎓 المساعد الدراسي الذكي للمحاضرات (Lecture RAG Study Assistant)

تطبيق ذكاء اصطناعي تعليمي مبني بلغة **Python** و **Gemini API** و **ChromaDB** و **Streamlit**، يمكّن الطلاب من رفع ملفات المحاضرات بصيغة PDF وطرح أسئلة دقيقة تُجاب حصراً من محتوى المحاضرات مع ذكر **اسم الملف ورقم الصفحة**، بالإضافة إلى توليد **أسئلة اختيار من متعدد (MCQs)** مع التفسير، وإنشاء **ملخصات مركّزة للمذاكرة**.

---

## ⚡ التشغيل السريع (One-Click Run)

بعد تثبيت المتطلبات مرة واحدة (`py -m pip install -r requirements.txt`)، يمكنك تشغيل التطبيق بأي من الطريقتين بدون كتابة أوامر:

1. **من Windows مباشرة (`run.bat`):** اضغط مرتين (**Double-Click**) على ملف `run.bat` في المجلد الرئيسي للمشروع. سيتحقق تلقائياً من وجود ملف `.env` (وإن لم يجده سينسخه من `.env.example` ويفتحه لك لوضع `GEMINI_API_KEY`)، ثم يشغّل التطبيق ويفتح المتصفح تلقائياً.
2. **من داخل VS Code (`F5`):** افتح مجلد المشروع في VS Code واضغط **`F5`** (أو من تبويب **Run and Debug** اختر **Run Lecture RAG (Streamlit)**) لتشغيل التطبيق مباشرة عبر إعدادات `.vscode/launch.json`.

---

## ✨ المميزات الأساسية
1. **معالجة ملفات PDF بدقة:** استخراج النصوص صفحةً بصفحة باستخدام `PyMuPDF` مع الحفاظ على `source_file` و `page_number` وبصمة الملف لمنع التكرار.
2. **تقسيم ذكي وتخزين متجهي:** تقسيم النصوص بـ Chunking متداخل وتوليد Embeddings عبر `gemini-embedding-001` وتخزينها محلياً في `ChromaDB`.
3. **إجابات دقيقة مع تقليل الهلوسة:** استخدام `gemini-3.5-flash-lite` بدرجة حرارة منخفضة مع بوابة تشابه (Similarity Threshold) ترفض الإجابة إذا لم توجد المعلومة في المحاضرات.
4. **أدوات دراسية إضافية:**
   - توليد أسئلة اختيار من متعدد (MCQs) مهيكلة (Structured JSON) مع تصحيح تفاعلي وتفسير ومصدر الصفحة.
   - إنشاء ملخصات مركّزة بثلاثة أنماط (نقاط رئيسية، ملخص شامل، مصطلحات وتعريفات) قابلة للتحميل بصيغة Markdown.
5. **واجهة Streamlit تفاعلية بالعربية (RTL):** إدارة المحاضرات، فلترة البحث، المحادثة مع بطاقات المصادر، والاختبار الذاتي.

---

## 🚀 خطوات الإعداد والتشغيل في VS Code

### 1. استنساخ المستودع وفتحه في VS Code
```bash
git clone <رابط-المستودع-على-GitHub>
cd lecture-rag-study-assistant
code .
```

### 2. إنشاء بيئة افتراضية وتثبيت المتطلبات
**على Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**على macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
> داخل VS Code: اضغط `Ctrl+Shift+P` ثم اختر **Python: Select Interpreter** واختر `.venv`.

### 3. ضبط مفتاح Gemini API
1. انسخ ملف `.env.example` إلى ملف جديد باسم `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. افتح `.env` وضع مفتاحك في `GEMINI_API_KEY` (احصل عليه من Google AI Studio).
3. **تنبيه أمني:** لا تقم أبداً برفع ملف `.env` إلى Git (هو مضاف تلقائياً في `.gitignore`).

### 4. تشغيل التطبيق
```bash
streamlit run src/ui/app.py
```

### 5. تشغيل الاختبارات الآلية
```bash
pytest
```

---

## 👥 تقسيم العمل الجماعي (10 أعضاء — بدون تعارض Git)

| العضو | الدور | الملفات المملوكة | اسم الفرع المقترح (Branch) |
| :--- | :--- | :--- | :--- |
| **Member 1** | الإعدادات والـ Data Contracts وإدارة الـ Repo | `src/config/settings.py`, `src/config/models.py`, `.env.example`, `requirements.txt` | `feature/m1-config-contracts` |
| **Member 2** | استخراج وتنظيف ملفات PDF | `src/ingestion/pdf_extractor.py` | `feature/m2-pdf-extractor` |
| **Member 3** | تقسيم النصوص (Chunking) والحفاظ على Metadata | `src/ingestion/chunker.py` | `feature/m3-text-chunker` |
| **Member 4** | خدمة توليد Embeddings (Gemini API + Batching) | `src/vectorstore/embeddings.py` | `feature/m4-embeddings` |
| **Member 5** | إدارة قاعدة البيانات المتجهة (ChromaDB) | `src/vectorstore/chroma_store.py` | `feature/m5-chroma-store` |
| **Member 6** | محرك الـ RAG وقوالب منع الهلوسة | `src/rag/prompts.py`, `src/rag/rag_engine.py` | `feature/m6-rag-engine` |
| **Member 7** | مولّد أسئلة الاختيار من متعدد (MCQs) | `src/study_tools/mcq_generator.py` | `feature/m7-mcq-generator` |
| **Member 8** | مولّد الملخصات الدراسية المركّزة | `src/study_tools/summarizer.py` | `feature/m8-summarizer` |
| **Member 9** | واجهة Streamlit التفاعلية الكاملة | `src/ui/app.py`, `src/ui/components/*.py` | `feature/m9-streamlit-ui` |
| **Member 10** | الاختبارات الآلية وضمان الجودة والتكامل | `tests/*.py`, `pytest.ini` | `feature/m10-qa-tests` |

---

## 🔀 قواعد العمل الجماعي على Git داخل VS Code

1. **لا تكتب كوداً مباشرة على `main`:** نعتمد فرعين أساسيين: `main` (نسخة مستقرة) و `develop` (فرع الدمج اليومي).
2. **إنشاء فرع خاص بك:**
   ```bash
   git checkout develop
   git pull origin develop
   git checkout -b feature/mX-your-task
   ```
3. **الالتزام بملفاتك وعقود البيانات (`src/config/models.py`):**
   - إذا احتجت تعديل حقل في `models.py`، نسّق مع Member 1 أولاً ليتم التحديث للجميع.
4. **رسائل Commit واضحة (Conventional Commits):**
   - مثال: `feat(ingestion): improve arabic pdf header cleanup`
   - مثال: `test(rag): add hallucination refusal test cases`
5. **رفع التعديلات وفتح Pull Request نحو `develop`:**
   ```bash
   git add .
   git commit -m "feat(module): وصف مختصر للتغيير"
   git push -u origin feature/mX-your-task
   ```
   ثم افتح Pull Request على GitHub واطلب مراجعة Member 1 أو Member 10 قبل الدمج.

"""
قوالب التعليمات والـ Prompts الصارمة لمنع الهلوسة (Member 6).

المسؤوليات الأساسية لـ Member 6 في هذا الملف:
1. صياغة System Instruction صارمة تمنع النموذج من استخدام معلوماته الخارجية.
2. إلزام النموذج بإرفاق اسم المحاضرة ورقم الصفحة بالصيغة `[اسم_الملف - ص X]` بعد كل معلومة.
3. توحيد رسالة الاعتذار عندما تكون المعلومة غير موجودة في المقاطع المسترجعة.
"""

from __future__ import annotations

from src.config.models import RetrievedChunk

NO_ANSWER_MESSAGE = (
    "عذراً، لم أجد معلومات كافية وموثّقة للإجابة على هذا السؤال داخل المحاضرات المرفوعة حالياً. "
    "جرّب إعادة صياغة السؤال أو رفع المحاضرة التي تغطي هذا الموضوع."
)

RAG_SYSTEM_INSTRUCTION = """أنت مساعد دراسي جامعي دقيق وموثوق.
قواعدك الصارمة التي لا يجوز خرقها أبداً:
1. أجب حصراً من "مقاطع المحاضرات" المزوّدة أدناه فقط. يُمنع منعاً باتاً استخدام أي معرفة خارجية أو تخمين معلومات غير مكتوبة.
2. بعد كل حقيقة أو نقطة تذكرها، أضف المرجع بدقة بهذه الصيغة: [اسم الملف - ص رقم الصفحة].
3. إذا لم تحتوي المقاطع المسترجعة على إجابة واضحة ومباشرة لسؤال الطالب، قل بوضوح إن المعلومة غير موجودة في المحاضرات المتاحة ولا تحاول تأليف إجابة.
4. اجعل إجابتك منظّمة، واضحة، وباللغة نفسها التي سأل بها الطالب (العربية أو الإنجليزية)، مع الحفاظ على المصطلحات العلمية الدقيقة كما وردت في المحاضرة.
"""


def format_context_blocks(retrieved_chunks: list[RetrievedChunk]) -> str:
    """تنسيق المقاطع المسترجعة ككتل نصية مرقّمة بالمصدر ورقم الصفحة لإرسالها إلى Gemini."""
    blocks: list[str] = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        chunk = item.chunk
        blocks.append(
            f"--- مقطع {idx} | المصدر: {chunk.source_file} | الصفحة: {chunk.page_number} "
            f"| درجة التشابه: {item.similarity_score:.2f} ---\n"
            f"{chunk.text}"
        )
    return "\n\n".join(blocks)


def build_rag_user_prompt(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    """
    بناء رسالة المستخدم النهائية التي تدمج السياق المسترجع وسؤال الطالب.

    TODO (Member 6):
    - دمج آخر 2-3 رسائل من chat_history بشكل آمن لدعم أسئلة المتابعة (Follow-up Questions).
    """
    context_text = format_context_blocks(retrieved_chunks)

    history_section = ""
    if chat_history:
        recent = chat_history[-4:]
        formatted_turns = "\n".join(
            f"{'الطالب' if m.get('role') == 'user' else 'المساعد'}: {m.get('content', '')}"
            for m in recent
        )
        history_section = f"سياق المحادثة السابقة (للفهم فقط، وليس مصدراً للمعلومات):\n{formatted_turns}\n\n"

    return (
        f"{history_section}"
        f"مقاطع المحاضرات المتاحة:\n{context_text}\n\n"
        f"سؤال الطالب:\n{question}\n\n"
        "أجب بدقة واعتماداً فقط على مقاطع المحاضرات أعلاه مع ذكر [اسم الملف - ص رقم الصفحة]:"
    )

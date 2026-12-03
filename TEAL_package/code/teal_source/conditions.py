"""
TEAL v2 实验 - 学习条件（自变量）与闭卷考试实现

条件矩阵（与实验设计方案 v2 第四节严格对应）：
  L0 不学习        —— 笔记为空，直接闭卷考（地板参照）
  L1 重学/压缩     —— 直接基于材料总结笔记（被动复述基线，即"上下文压缩"）
  L2 闭卷回忆      —— 读完后凭记忆重述（测试效应条件）
  L3 独白讲授      —— 费曼式讲稿，无听众
  L4 互动讲授      —— 讲稿 + 模拟学生追问 + 教师答疑（protégé effect 核心）
  L5 互动讲授+自验 —— L4 + 闭卷默写自验 + 对照修补（TEAL 完整机制）

结构性保障：
  - 考试调用是全新会话（天然"上下文重置"），prompt 只含 题目+笔记
  - 模拟学生会话中绝无原始材料与标准答案（防泄漏）
"""
import re

from prompts import (
    MATERIAL_PREFIX, L1_NOTE, L2_READ, L2_RECALL, L3_TEACH,
    STUDENT_SYSTEM, STUDENT_ASK, TEACHER_ANSWER, L4_FINALIZE,
    L5_SELFCHECK, L5_REPAIR, EXAM_SYSTEM, EXAM_USER, NOTEBOOK_SECTION,
    STUDENT_FACT_SYSTEM, STUDENT_FACT_ASK, TEACHER_FACT_ANSWER,
    L4F_FINALIZE, L5F_REPAIR,
)

# 分词器：优先 tiktoken（精确）；离线环境降级为词数估算（英文 1 token ≈ 0.75 词）。
# 预算截断用估算即可；论文中的 token 统计一律以 API 返回的 usage 为准。
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
    def _count(text: str) -> int:
        return len(_ENC.encode(text))
    def _truncate(text: str, budget: int) -> str:
        return _ENC.decode(_ENC.encode(text)[:budget])
except Exception:
    _ENC = None
    def _count(text: str) -> int:
        return int(len(text.split()) / 0.75) + 1
    def _truncate(text: str, budget: int) -> str:
        words = text.split()
        limit = int(budget * 0.75)
        return " ".join(words[:limit]) if len(words) > limit else text

NOTEBOOK_BUDGET = 512          # 笔记 token 预算（所有条件一致）
STUDENT_QUESTIONS = 4          # 模拟学生提问预算（设计范围 3-5）


def _closed_book_instruction(instruction: str, question: str) -> str:
    """构造独立闭卷调用，确保消息中不携带材料、讲稿或此前对话。"""
    return (
        f"{instruction}\n\n"
        "这是独立的闭卷阶段：你看不到原始学习材料、讲稿或此前对话。"
        "不要声称正在查阅它们；只能凭已获得的知识作答。\n"
        f"原题：{question}"
    )


def truncate_tokens(text: str, budget: int = NOTEBOOK_BUDGET) -> tuple[str, bool]:
    if _count(text) <= budget:
        return text, False
    return _truncate(text, budget), True


async def study_L0(item, teacher, student) -> dict:
    return {"notebook": "", "truncated": False, "steps": []}


async def study_L1(item, teacher, student) -> dict:
    mp = MATERIAL_PREFIX.format(question=item["question"], material=item["material"])
    note = await teacher.chat([{"role": "user", "content": L1_NOTE.format(material_prefix=mp)}], max_tokens=3072)
    nb, tr = truncate_tokens(note)
    return {"notebook": nb, "truncated": tr,
            "steps": [{"phase": "L1_compress", "output": note}]}


async def study_L2(item, teacher, student) -> dict:
    mp = MATERIAL_PREFIX.format(question=item["question"], material=item["material"])
    read_conv = [{"role": "user", "content": L2_READ.format(material_prefix=mp)}]
    ack = await teacher.chat(read_conv, max_tokens=2048)
    # 回忆必须是新会话；不得复用含原材料的 read_conv。
    recall = await teacher.chat(
        [{"role": "user", "content": _closed_book_instruction(
            L2_RECALL, item["question"])}],
        max_tokens=3072)
    nb, tr = truncate_tokens(recall)
    return {"notebook": nb, "truncated": tr,
            "steps": [{"phase": "L2_read_ack", "output": ack},
                      {"phase": "L2_recall", "output": recall,
                       "context_reset": True}]}


async def study_L3(item, teacher, student) -> dict:
    mp = MATERIAL_PREFIX.format(question=item["question"], material=item["material"])
    lecture = await teacher.chat([{"role": "user", "content": L3_TEACH.format(material_prefix=mp)}], max_tokens=3584)
    nb, tr = truncate_tokens(lecture)
    return {"notebook": nb, "truncated": tr, "lecture": lecture,
            "steps": [{"phase": "L3_monologue_teach", "output": lecture}]}


async def _interactive_teach(item, teacher, student) -> dict:
    """L4 的共用主体：讲稿 → 学生追问 → 教师答疑。返回讲义、问答对、教师会话。"""
    mp = MATERIAL_PREFIX.format(question=item["question"], material=item["material"])
    t_conv = [{"role": "user", "content": L3_TEACH.format(material_prefix=mp)}]
    lecture = await teacher.chat(t_conv, max_tokens=3584)
    t_conv.append({"role": "assistant", "content": lecture})

    # —— 模拟学生（独立会话，只见讲稿，不见材料与答案）——
    s_conv = [{"role": "system", "content": STUDENT_SYSTEM},
              {"role": "user", "content": STUDENT_ASK.format(lecture=lecture, n=STUDENT_QUESTIONS)}]
    q_raw = await student.chat(s_conv, max_tokens=1024)
    questions = [re.sub(r"^\s*[\d一二三四五六七八九]+[.、)]?\s*", "", q).strip()
                 for q in q_raw.splitlines() if q.strip()][:STUDENT_QUESTIONS]

    qa_pairs = []
    for q in questions:
        t_conv.append({"role": "user", "content": TEACHER_ANSWER.format(student_question=q)})
        ans = await teacher.chat(t_conv, max_tokens=2560)
        t_conv.append({"role": "assistant", "content": ans})
        qa_pairs.append({"q": q, "a": ans})
    return {"lecture": lecture, "questions": questions, "qa_pairs": qa_pairs,
            "teacher_conv": t_conv}


async def study_L4(item, teacher, student) -> dict:
    r = await _interactive_teach(item, teacher, student)
    t_conv = r["teacher_conv"]
    t_conv.append({"role": "user", "content": L4_FINALIZE})
    final = await teacher.chat(t_conv, max_tokens=3072)
    nb, tr = truncate_tokens(final)
    steps = ([{"phase": "L4_lecture", "output": r["lecture"]}] +
             [{"phase": f"L4_qa_{i+1}", "q": p["q"], "a": p["a"]}
              for i, p in enumerate(r["qa_pairs"])] +
             [{"phase": "L4_finalize", "output": final}])
    return {"notebook": nb, "truncated": tr, "lecture": r["lecture"],
            "qa_pairs": r["qa_pairs"], "steps": steps}


async def study_L5(item, teacher, student) -> dict:
    r = await _interactive_teach(item, teacher, student)
    # 自验使用独立消息列表，避免材料、讲稿和问答泄漏进闭卷阶段。
    recall = await teacher.chat(
        [{"role": "user", "content": _closed_book_instruction(
            L5_SELFCHECK, item["question"])}],
        max_tokens=3072)
    # 自验后才重新打开含材料的学习会话，以进行开卷核对与修补。
    repair_conv = list(r["teacher_conv"])
    repair_conv.append({"role": "user", "content": (
        "以下是你刚才在独立闭卷自验阶段写下的回忆稿。现在参考材料已重新打开，"
        "请据此进行核对与修补。")})
    repair_conv.append({"role": "assistant", "content": recall})
    repair_conv.append({"role": "user", "content": L5_REPAIR})
    final = await teacher.chat(repair_conv, max_tokens=3072)
    nb, tr = truncate_tokens(final)
    steps = ([{"phase": "L5_lecture", "output": r["lecture"]}] +
             [{"phase": f"L5_qa_{i+1}", "q": p["q"], "a": p["a"]}
              for i, p in enumerate(r["qa_pairs"])] +
             [{"phase": "L5_selfcheck_recall", "output": recall,
               "context_reset": True},
              {"phase": "L5_repair_final", "output": final}])
    return {"notebook": nb, "truncated": tr, "lecture": r["lecture"],
            "qa_pairs": r["qa_pairs"], "steps": steps}


async def _interactive_teach_fact(item, teacher, student) -> dict:
    """L4f 的共用主体：讲稿 → 事实型学生追问 → 教师引原文答疑。
    与 _interactive_teach 的唯一区别：学生只许问事实澄清问题，
    教师回答时必须给出材料原文依据（事实锚定）。"""
    mp = MATERIAL_PREFIX.format(question=item["question"], material=item["material"])
    t_conv = [{"role": "user", "content": L3_TEACH.format(material_prefix=mp)}]
    lecture = await teacher.chat(t_conv, max_tokens=3584)
    t_conv.append({"role": "assistant", "content": lecture})

    # —— 事实型模拟学生（独立会话，只见讲稿，不见材料与答案）——
    s_conv = [{"role": "system", "content": STUDENT_FACT_SYSTEM},
              {"role": "user", "content": STUDENT_FACT_ASK.format(lecture=lecture, n=STUDENT_QUESTIONS)}]
    q_raw = await student.chat(s_conv, max_tokens=1024)
    questions = [re.sub(r"^\s*[\d一二三四五六七八九]+[.、)]?\s*", "", q).strip()
                 for q in q_raw.splitlines() if q.strip()][:STUDENT_QUESTIONS]

    qa_pairs = []
    for q in questions:
        t_conv.append({"role": "user", "content": TEACHER_FACT_ANSWER.format(student_question=q)})
        ans = await teacher.chat(t_conv, max_tokens=2560)
        t_conv.append({"role": "assistant", "content": ans})
        qa_pairs.append({"q": q, "a": ans})
    return {"lecture": lecture, "questions": questions, "qa_pairs": qa_pairs,
            "teacher_conv": t_conv}


async def study_L4f(item, teacher, student) -> dict:
    """L4f 事实锚定互动讲授：事实型学生 + 逐字事实清单笔记结构。"""
    r = await _interactive_teach_fact(item, teacher, student)
    t_conv = r["teacher_conv"]
    t_conv.append({"role": "user", "content": L4F_FINALIZE})
    final = await teacher.chat(t_conv, max_tokens=3072)
    nb, tr = truncate_tokens(final)
    steps = ([{"phase": "L4f_lecture", "output": r["lecture"]}] +
             [{"phase": f"L4f_qa_{i+1}", "q": p["q"], "a": p["a"]}
              for i, p in enumerate(r["qa_pairs"])] +
             [{"phase": "L4f_finalize", "output": final}])
    return {"notebook": nb, "truncated": tr, "lecture": r["lecture"],
            "qa_pairs": r["qa_pairs"], "steps": steps}


async def study_L5f(item, teacher, student) -> dict:
    """L5f = L4f + 闭卷自验 + 事实核对修补（TEAL 完整机制的事实锚定版）。"""
    r = await _interactive_teach_fact(item, teacher, student)
    # 与 L5 相同：自验阶段不复用任何含材料的会话。
    recall = await teacher.chat(
        [{"role": "user", "content": _closed_book_instruction(
            L5_SELFCHECK, item["question"])}],
        max_tokens=3072)
    repair_conv = list(r["teacher_conv"])
    repair_conv.append({"role": "user", "content": (
        "以下是你刚才在独立闭卷自验阶段写下的回忆稿。现在参考材料已重新打开，"
        "请据此进行事实核对与修补。")})
    repair_conv.append({"role": "assistant", "content": recall})
    repair_conv.append({"role": "user", "content": L5F_REPAIR})
    final = await teacher.chat(repair_conv, max_tokens=3072)
    nb, tr = truncate_tokens(final)
    steps = ([{"phase": "L5f_lecture", "output": r["lecture"]}] +
             [{"phase": f"L5f_qa_{i+1}", "q": p["q"], "a": p["a"]}
              for i, p in enumerate(r["qa_pairs"])] +
             [{"phase": "L5f_selfcheck_recall", "output": recall,
               "context_reset": True},
              {"phase": "L5f_repair_final", "output": final}])
    return {"notebook": nb, "truncated": tr, "lecture": r["lecture"],
            "qa_pairs": r["qa_pairs"], "steps": steps}


CONDITIONS = {
    "L0": study_L0, "L1": study_L1, "L2": study_L2,
    "L3": study_L3, "L4": study_L4, "L5": study_L5,
    "L4f": study_L4f, "L5f": study_L5f,
}


async def closed_book_exam(item, notebook: str, teacher) -> dict:
    """闭卷考试：全新会话，仅 题目 + 个人笔记。"""
    nb_sec = NOTEBOOK_SECTION.format(notebook=notebook) if notebook else \
             "（你没有携带任何笔记）"
    user = EXAM_USER.format(notebook_section=nb_sec, question=item["question"])
    raw = await teacher.chat(
        [{"role": "system", "content": EXAM_SYSTEM},
         {"role": "user", "content": user}],
        temperature=0.0, max_tokens=2560)
    if not raw:  # 推理模型 think 耗尽预算导致空正文 → 加大预算重试一次
        raw = await teacher.chat(
            [{"role": "system", "content": EXAM_SYSTEM},
             {"role": "user", "content": user}],
            temperature=0.0, max_tokens=6144)
    return {"exam_prompt": user, "exam_raw": raw}

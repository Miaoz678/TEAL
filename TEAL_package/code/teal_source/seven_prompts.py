"""Six-condition protocol. Full TEAL reuses the existing L4f templates."""
from prompts import (MATERIAL_PREFIX, L3_TEACH, STUDENT_SYSTEM, STUDENT_ASK,
                     STUDENT_FACT_SYSTEM, STUDENT_FACT_ASK, TEACHER_FACT_ANSWER,
                     L4F_FINALIZE, EXAM_SYSTEM, EXAM_USER, NOTEBOOK_SECTION)

# Explicitly freeze the ordinary baseline: the live L1_NOTE now adds fact priority.
B1_NOTE = """{material_prefix}

## 任务
请把上述材料整理成一份学习笔记，供日后闭卷复习使用。要求：
- 直接基于材料内容提炼，可以引用原文
- 覆盖回答问题所需的关键事实与推理链
- 长度控制在 300 字以内

## 你的笔记"""

# Keep all fact-format constraints; remove only references to absent interaction.
NO_QA_FINALIZE = L4F_FINALIZE.replace(
    '教学过程结束。请把本次教学整合为一份最终学习笔记',
    '请基于已提供的材料整理一份最终学习笔记'
).replace('- 学生追问暴露的易错点', '- 根据材料概括易错点')

# Remove only explicit quotation, retain source access, names, relevance and length.
NO_QR_ANSWER = TEACHER_FACT_ANSWER.replace(
    '请回到参考材料找到相关原文，直接回答：先给出材料中的原文依据（人名/日期/名称保持原始写法），再用一句话点明它与原问题的关系。',
    '请基于参考材料直接回答（人名/日期/名称保持原始写法），再用一句话点明它与原问题的关系。'
)
A3_FINALIZE = """教学过程结束。请把本次教学整合为一份最终学习笔记（供日后闭卷复习）：
- 整合讲稿的核心内容、学生追问及你的解答
- 概括推理链及易错点
总长度控制在 300 字以内。

## 你的最终笔记"""

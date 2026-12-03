"""
HotpotQA 官方评测指标：EM / F1（与官方 eval 脚本一致的归一化逻辑）
"""
import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    """官方归一化：小写、去标点、去冠词、压缩空白。"""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def f1_score(prediction: str, ground_truth: str):
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0
    precision = num_same / len(pred_tokens) if pred_tokens else 0.0
    recall = num_same / len(gold_tokens) if gold_tokens else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return f1, precision, recall


def extract_answer(raw: str) -> str | None:
    """从模型输出中解析"最终答案：X"。解析失败返回 None（计为错误）。"""
    if not raw:
        return None
    # 优先取最后一个匹配（防止中间推理出现该格式）
    matches = re.findall(r"最终答案[:：]\s*(.+?)\s*$", raw, flags=re.MULTILINE)
    if not matches:
        # 兼容英文提示泄漏的情况
        matches = re.findall(r"(?:final answer|answer)[:：]\s*(.+?)\s*$", raw,
                             flags=re.MULTILINE | re.IGNORECASE)
    if not matches:
        return None
    ans = matches[-1].strip().strip("。.")
    return ans if ans else None


def token_f1_overlap(text_a: str, text_b: str) -> float:
    """笔记与原材料的 token 级 F1 重合度（L2/L3 闭卷依从性检查用）。"""
    f1, _, _ = f1_score(text_a, text_b)
    return f1

"""
TEAL v2 实验 - LLM 客户端（OpenAI 兼容协议，支持百炼/DeepSeek/SiliconFlow 等任意兼容端点）
"""
import os
import asyncio
import random
import re
import time
from dataclasses import dataclass, field

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    """剥离推理模型（M2/M3等）的 <think>...</think> 段，只保留正文。"""
    return THINK_RE.sub("", text).strip()

try:
    from openai import AsyncOpenAI
    _HAS_OPENAI = True
except ImportError:
    _HAS_OPENAI = False


@dataclass
class Usage:
    """跨调用累计 token 消耗，用于成本与效率指标。"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    def add(self, usage):
        if usage is not None:
            self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        self.calls += 1
    @property
    def total(self):
        return self.prompt_tokens + self.completion_tokens


class LLMClient:
    """异步聊天客户端：重试、限流、用量统计。"""

    def __init__(self, model: str, base_url: str = None, api_key: str = None,
                 concurrency: int = 16, timeout: float = 180.0, max_retries: int = 6):
        assert _HAS_OPENAI, "请先 pip install openai"
        self.model = model
        self.client = AsyncOpenAI(
            base_url=base_url or os.environ.get("LLM_BASE_URL",
                    "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            api_key=api_key or os.environ["LLM_API_KEY"],
            timeout=timeout,
        )
        self.sem = asyncio.Semaphore(concurrency)
        self.max_retries = max_retries
        self.usage = Usage()

    async def chat(self, messages, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        """单轮/多轮对话，返回 assistant 文本。messages 为 OpenAI 格式。"""
        last_err = None
        for attempt in range(self.max_retries):
            try:
                async with self.sem:
                    resp = await self.client.chat.completions.create(
                        model=self.model, messages=messages,
                        temperature=temperature, max_tokens=max_tokens)
                self.usage.add(resp.usage)
                content = resp.choices[0].message.content
                if isinstance(content, list):  # 兼容部分返回分段content的端点
                    content = "".join(seg.get("text", "") for seg in content if isinstance(seg, dict))
                return strip_think(content or "")
            except Exception as e:
                last_err = e
                wait = min(2 ** attempt + random.random(), 30)
                await asyncio.sleep(wait)
        raise RuntimeError(f"LLM 调用失败（重试{self.max_retries}次后）: {last_err}")


class MockLLMClient:
    """
    干跑（dry-run）用的假客户端：不联网、不花钱，返回确定性文本。
    仅用于验证管线逻辑与评测代码，产生的所有结果只写入带 mock 标记的文件，
    绝不可用于论文数据。
    """
    def __init__(self, model: str = "mock", **kwargs):
        self.model = model
        self.usage = Usage()

    async def chat(self, messages, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        self.usage.add(None)
        last = messages[-1]["content"]
        sys = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        if "闭卷考试" in sys or "最终答案" in last:
            return "根据笔记推理……\n最终答案：MOCK_ANSWER"
        if "学生" in sys and "提问" in sys:
            return "老师，这一步为什么成立？能举个反例吗？"
        if "最终答案" in sys:
            return "最终答案：MOCK_ANSWER"
        return "【MOCK笔记】这是对学习材料的整理/讲授/回忆内容。要点1：桥接实体。要点2：第二跳属性。"

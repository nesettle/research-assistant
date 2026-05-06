"""Ollama wrapper using /api/chat with think=false to reliably disable Qwen3 thinking."""
import json
import logging
import re
from typing import Iterable, Any

import requests

import config

logger = logging.getLogger(__name__)


class OllamaRawChat:
    """Call Ollama /api/chat with think=false to suppress Qwen3 <think> output.

    Previous approach used /api/generate with raw=True and manual ChatML
    templating, but Ollama's generate endpoint has a known bug where
    the think parameter is ignored for Qwen3 models.
    """

    def __init__(
        self,
        model: str = None,
        base_url: str = None,
        timeout: int = None,
        num_ctx: int = None,
        num_predict: int = None,
        temperature: float = None,
        top_p: float = None,
        keep_alive: str = None,
        allow_thinking: bool = None,
    ):
        self.model = model or config.LLM_MODEL
        self.base_url = (base_url or config.OLLAMA_BASE_URL).rstrip("/")
        self.timeout = timeout or config.LLM_REQUEST_TIMEOUT
        self.num_ctx = num_ctx or config.LLM_NUM_CTX
        self.num_predict = num_predict or config.LLM_NUM_PREDICT
        self.temperature = config.LLM_TEMPERATURE if temperature is None else temperature
        self.top_p = config.LLM_TOP_P if top_p is None else top_p
        self.keep_alive = keep_alive or config.LLM_KEEP_ALIVE
        self.allow_thinking = config.LLM_ALLOW_THINKING if allow_thinking is None else allow_thinking

    def invoke(self, messages: Iterable[Any]) -> str:
        chat_messages = self._to_chat_messages(messages)

        if self.allow_thinking:
            return self._generate(chat_messages, think=True)

        answer = self._generate(
            chat_messages,
            num_predict=min(self.num_predict, config.LLM_STABLE_NUM_PREDICT),
        )
        cleaned = self._clean_or_extract_answer(answer)
        if cleaned:
            return cleaned

        logger.info("First attempt empty after cleaning, retrying with /no_think hint")
        retry_messages = self._append_no_think_hint(chat_messages)
        retry_answer = self._generate(
            retry_messages,
            num_predict=min(self.num_predict, 1024),
            temperature=0.1,
        )
        cleaned = self._clean_or_extract_answer(retry_answer)
        if cleaned:
            return cleaned

        return (
            "回答生成失败：模型本轮只输出了思考过程，未给出最终答案。"
            "请点击「清除上下文」后重试，或把问题拆成更具体的小问题。"
        )

    def invoke_stream(self, messages: Iterable[Any]):
        """Stream tokens from the model, yielding thinking and content events.

        Yields dicts:
          {"type": "thinking", "content": "..."}  — a chunk of thinking text
          {"type": "token",    "content": "..."}  — a chunk of answer text
          {"type": "done"}                        — generation finished
        """
        chat_messages = self._to_chat_messages(messages)
        payload = {
            "model": self.model,
            "messages": chat_messages,
            "think": self.allow_thinking,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "temperature": self.temperature,
                "top_p": self.top_p,
            },
        }
        response = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
            stream=True,
        )
        response.raise_for_status()

        for line in response.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            msg = data.get("message", {})

            thinking_chunk = msg.get("thinking", "")
            if thinking_chunk:
                yield {"type": "thinking", "content": thinking_chunk}

            content_chunk = msg.get("content", "")
            if content_chunk:
                yield {"type": "token", "content": content_chunk}

            if data.get("done", False):
                yield {"type": "done"}
                break

    def _generate(
        self,
        messages: list[dict],
        think: bool = False,
        num_predict: int = None,
        temperature: float = None,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "think": think,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.num_ctx,
                "num_predict": num_predict or self.num_predict,
                "temperature": temperature if temperature is not None else self.temperature,
                "top_p": self.top_p,
            },
        }
        response = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        text = data.get("message", {}).get("content", "")
        logger.debug("Raw response (first 500 chars): %s", text[:500])
        logger.debug("Raw response length: %d", len(text))
        return text

    def _to_chat_messages(self, messages: Iterable[Any]) -> list[dict]:
        result = []
        for msg in messages:
            role = self._role_of(msg)
            content = self._content_of(msg)
            if not content:
                continue
            result.append({"role": role, "content": content})
        return result

    def _append_no_think_hint(self, messages: list[dict]) -> list[dict]:
        """Return a copy of messages with /no_think appended to the last user message."""
        result = [m.copy() for m in messages]
        for i in range(len(result) - 1, -1, -1):
            if result[i]["role"] == "user":
                result[i]["content"] += "\n\n/no_think"
                break
        return result

    def _role_of(self, message: Any) -> str:
        if isinstance(message, dict):
            role = message.get("role", "user")
        else:
            role = getattr(message, "type", "") or message.__class__.__name__.lower()

        role = role.lower()
        if role in ("system", "systemmessage"):
            return "system"
        if role in ("assistant", "ai", "aimessage"):
            return "assistant"
        return "user"

    def _content_of(self, message: Any) -> str:
        if isinstance(message, dict):
            return str(message.get("content", ""))
        return str(getattr(message, "content", ""))

    # ------------------------------------------------------------------
    # Response cleaning (kept as safety net, but much less aggressive)
    # ------------------------------------------------------------------

    def _clean_response(self, text: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<think>.*", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = text.replace("<think>", "").replace("</think>", "")
        return self._dedupe_repeated_text(text.strip())

    def _clean_or_extract_answer(self, text: str) -> str:
        if not text:
            logger.warning("Model returned empty string")
            return ""

        cleaned = self._clean_response(text)
        if cleaned and not self._looks_like_reasoning(cleaned):
            return cleaned

        final = self._extract_final_part(text)
        if final:
            return final

        before_think = re.split(r"<think>", text, maxsplit=1, flags=re.IGNORECASE)[0]
        before_think = self._clean_response(before_think)
        if before_think and len(before_think) >= 20 and not self._looks_like_reasoning(before_think):
            return before_think

        logger.warning(
            "All cleaning strategies failed. Raw first 300 chars: %s", text[:300]
        )
        return ""

    def _extract_final_part(self, text: str) -> str:
        markers = ["最终回答", "直接结论", "结论如下", "综上"]
        for marker in markers:
            index = text.rfind(marker)
            if index >= 0:
                final = text[index:]
                final = re.sub(r"^\s*(最终回答|直接结论|结论如下)[:：]?\s*", "", final)
                if len(final.strip()) >= 20 and not self._looks_like_reasoning(final):
                    return final.strip()
        return ""

    def _looks_like_reasoning(self, text: str) -> bool:
        head = text.strip()[:1200]

        strong_markers = [
            "用户要求",
            "用户问",
            "回顾参考资料",
            "最终回答格式",
            "草稿",
            "从参考资料中提取",
            "检查相关度",
            "不能输出思考",
            "不要输出思考过程",
            "reasoning 内容",
        ]
        weak_markers = [
            "首先，用户",
            "我需要",
            "我必须",
            "我应该",
            "我要",
            "关键点：",
            "为了安全",
            "用户说",
            "所以我",
        ]

        strong_hits = sum(1 for m in strong_markers if m in head)
        weak_hits = sum(1 for m in weak_markers if m in head)

        if strong_hits >= 2:
            logger.debug("Reasoning detected: %d strong hits", strong_hits)
            return True
        if strong_hits >= 1 and weak_hits >= 2:
            logger.debug(
                "Reasoning detected: %d strong + %d weak hits", strong_hits, weak_hits
            )
            return True

        reasoning_opener = re.match(
            r"^(好的|嗯)[，,].{0,20}(让我|我来|我先|分析|看看|思考|整理)", head
        )
        if reasoning_opener:
            logger.debug("Reasoning detected via opener pattern")
            return True

        return False

    def _dedupe_repeated_text(self, text: str) -> str:
        if len(text) < 100:
            return text

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paragraphs) >= 4 and len(paragraphs) % 2 == 0:
            half = len(paragraphs) // 2
            if paragraphs[:half] == paragraphs[half:]:
                return "\n\n".join(paragraphs[:half])

        compact = re.sub(r"\s+", "", text)
        if len(compact) >= 200 and len(compact) % 2 == 0:
            midpoint = len(compact) // 2
            if compact[:midpoint] == compact[midpoint:]:
                return text[: len(text) // 2].strip()

        return text

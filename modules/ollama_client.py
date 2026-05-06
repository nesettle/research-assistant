"""Small Ollama wrapper that bypasses Qwen3's forced thinking chat template."""
import re
from typing import Iterable, Any

import requests

import config


class OllamaRawChat:
    """Render chat messages manually and call /api/generate with raw=True.

    The bundled qwen3:4b Ollama template starts every assistant turn with
    ``<think>``, which can spend the whole response budget on thinking text.
    Raw prompting keeps the same model weights but avoids that injected prefix.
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
        if self.allow_thinking:
            prompt = self._render_prompt(messages, thinking=True)
            return self._generate(prompt, clean=False)

        prompt = self._render_prompt(messages, prefill="最终回答：\n结论：")
        answer = self._generate(
            prompt,
            clean=False,
            num_predict=min(self.num_predict, config.LLM_STABLE_NUM_PREDICT),
        )
        cleaned = self._clean_or_extract_answer(answer)
        if cleaned:
            return cleaned

        retry_prompt = self._render_prompt(
            messages,
            prefill="最终回答：\n请直接列出判断，不要解释你如何思考。\n\n1. ",
        )
        retry_answer = self._generate(
            retry_prompt,
            clean=False,
            num_predict=min(self.num_predict, 1024),
        )
        cleaned = self._clean_or_extract_answer(retry_answer)
        if cleaned:
            return "1. " + cleaned.lstrip()

        return (
            "回答生成失败：模型本轮只输出了思考过程，未给出最终答案。"
            "请点击“清除上下文”后重试，或把问题拆成更具体的小问题。"
        )

    def _generate(self, prompt: str, clean: bool = True, num_predict: int = None) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "raw": True,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.num_ctx,
                "num_predict": num_predict or self.num_predict,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "stop": ["<|im_end|>", "<|im_start|>"],
            },
        }
        response = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        text = response.json().get("response", "")
        return self._clean_response(text) if clean else text

    def _render_prompt(
        self,
        messages: Iterable[Any],
        prefill: str = "最终回答：",
        thinking: bool = False,
    ) -> str:
        if thinking:
            system_text = (
                "/think\n请充分思考后回答。可以输出分析过程，但最后必须给出完整结论。"
            )
            assistant_prefix = ""
        else:
            system_text = (
                "/no_think\n直接给出最终回答，不要输出思考过程，不要输出 <think>、</think> 或 reasoning 内容。"
            )
            assistant_prefix = prefill
        parts = [
            "<|im_start|>system\n"
            f"{system_text}<|im_end|>\n"
        ]
        for message in messages:
            role = self._role_of(message)
            content = self._content_of(message)
            if not content:
                continue
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if not thinking:
            for index in range(len(parts) - 1, -1, -1):
                if parts[index].startswith("<|im_start|>user\n"):
                    parts[index] = parts[index].replace("<|im_end|>\n", "\n\n/no_think<|im_end|>\n", 1)
                    break
        parts.append(f"<|im_start|>assistant\n{assistant_prefix}")
        return "".join(parts)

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

    def _clean_response(self, text: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<think>.*", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = text.replace("<think>", "").replace("</think>", "")
        text = re.sub(r"^\s*最终回答[:：]\s*", "", text)
        text = re.sub(r"^\s*结论[:：]\s*", "", text)
        text = re.sub(r"^\s*根据参考资料，结论如下[:：]?\s*", "", text)
        return self._dedupe_repeated_text(text.strip())

    def _clean_or_extract_answer(self, text: str) -> str:
        if not text:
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

        return ""

    def _extract_final_part(self, text: str) -> str:
        markers = [
            "最终回答",
            "直接结论",
            "结论如下",
            "综上",
        ]
        for marker in markers:
            index = text.rfind(marker)
            if index >= 0:
                final = text[index:]
                final = re.sub(r"^\s*(最终回答|直接结论|结论如下)[:：]?\s*", "", final)
                if len(final.strip()) >= 20 and not self._looks_like_reasoning(final):
                    return final.strip()
        return ""

    def _is_final_answer(self, text: str) -> bool:
        if not text or len(text.strip()) < 20:
            return False
        return not self._looks_like_reasoning(text)

    def _looks_like_reasoning(self, text: str) -> bool:
        head = text.strip()[:1200]
        markers = [
            "首先，用户",
            "用户要求",
            "用户问",
            "我需要",
            "我必须",
            "我应该",
            "我要",
            "回顾参考资料",
            "最终回答格式",
            "草稿",
            "关键点：",
            "从参考资料中提取",
            "检查相关度",
            "为了安全",
            "用户说",
            "所以我",
            "不能输出思考",
            "不要输出思考过程",
            "reasoning 内容",
        ]
        hits = sum(1 for marker in markers if marker in head)
        if hits >= 2:
            return True
        return bool(re.match(r"^(首先|先|好的|嗯|我们需要|需要先|接下来)[，,]", head))

    def _dedupe_repeated_text(self, text: str) -> str:
        text = re.sub(
            r"\n\n结论：(.+?)(?:\n\n1\.\s*)?$",
            "",
            text,
            flags=re.DOTALL,
        ).strip()

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paragraphs) >= 2 and len(paragraphs) % 2 == 0:
            half = len(paragraphs) // 2
            if paragraphs[:half] == paragraphs[half:]:
                return "\n\n".join(paragraphs[:half])

        compact = re.sub(r"\s+", "", text)
        if len(compact) % 2 == 0:
            midpoint = len(compact) // 2
            if compact[:midpoint] == compact[midpoint:]:
                return text[:len(text) // 2].strip()

        return text

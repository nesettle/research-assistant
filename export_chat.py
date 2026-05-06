"""
将 Claude Code 的对话记录 (.jsonl) 转为干净的 Markdown
用法: python export_chat.py
"""
import json
import sys
import os
import io

# 修复 Windows 控制台编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# 当前对话的 session 文件
SESSION_FILE = os.path.expanduser(
    r"~\.claude\projects\C--Users-lbwnb\f1635668-5650-4ab4-a22b-bb92dea308b8.jsonl"
)

OUTPUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conversation.md")


def extract_conversation(jsonl_path):
    """从 JSONL 文件中提取对话"""
    messages = []  # [(role, text), ...]

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                entry = json.loads(raw_line)
            except json.JSONDecodeError:
                continue

            msg_type = entry.get("type", "")
            message = entry.get("message", {})
            content = message.get("content", "")

            if msg_type == "user":
                text = extract_text_from_content(content)
                # 过滤掉 system-reminder
                if text and "<system-reminder>" not in text:
                    clean = text.strip()
                    if clean:
                        messages.append(("user", clean))

            elif msg_type == "assistant":
                text_parts = []
                tool_parts = []

                if isinstance(content, str):
                    if content.strip():
                        text_parts.append(content.strip())
                elif isinstance(content, list):
                    for block in content:
                        if not isinstance(block, dict):
                            continue
                        btype = block.get("type", "")

                        if btype == "text":
                            t = block.get("text", "").strip()
                            if t:
                                text_parts.append(t)

                        elif btype == "tool_use":
                            name = block.get("name", "")
                            inp = block.get("input", {})
                            if name == "Write":
                                fp = inp.get("file_path", "")
                                tool_parts.append(f"> [Created file: `{fp}`]")
                            elif name == "Edit":
                                fp = inp.get("file_path", "")
                                tool_parts.append(f"> [Edited file: `{fp}`]")
                            elif name == "Bash":
                                cmd = inp.get("command", "")
                                if len(cmd) > 120:
                                    cmd = cmd[:120] + "..."
                                tool_parts.append(f"> [Ran: `{cmd}`]")
                            elif name == "AskUserQuestion":
                                tool_parts.append("> [Asked user a question]")

                combined = "\n\n".join(text_parts + tool_parts)
                if combined.strip():
                    # 合并连续的 assistant 消息
                    if messages and messages[-1][0] == "assistant":
                        prev = messages[-1][1]
                        messages[-1] = ("assistant", prev + "\n\n" + combined.strip())
                    else:
                        messages.append(("assistant", combined.strip()))

    return messages


def extract_text_from_content(content):
    """从 content 字段提取纯文本"""
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return ""


def format_output(messages):
    """格式化为 Markdown"""
    header = """# Claude Code Conversation Export

> **Topic**: Build a local AI-powered research assistant system
> **Domain**: Materials Science / Chemistry
> **Tech Stack**: Ollama + Qwen2.5:32b + ChromaDB + LangChain + Streamlit
> **Hardware**: Dual RTX 3090 (48GB VRAM), Windows
>
> You can send this entire file to another LLM to give it full context
> about the project, including all code that was written.

---

"""
    parts = [header]
    turn = 0

    for role, text in messages:
        if role == "user":
            turn += 1
            parts.append(f"## Round {turn} - User\n\n{text}\n\n---\n")
        else:
            parts.append(f"## Round {turn} - Assistant\n\n{text}\n\n---\n")

    return "\n".join(parts)


def main():
    input_path = SESSION_FILE

    if not os.path.exists(input_path):
        print(f"File not found: {input_path}")
        sys.exit(1)

    file_size = os.path.getsize(input_path) / 1024
    print(f"Reading: {input_path} ({file_size:.1f} KB)")

    messages = extract_conversation(input_path)

    if not messages:
        print("No conversation content found.")
        sys.exit(1)

    result = format_output(messages)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(result)

    user_count = sum(1 for role, _ in messages if role == "user")
    output_size = os.path.getsize(OUTPUT_FILE) / 1024
    print(f"Done! Exported {user_count} rounds of conversation")
    print(f"Output: {OUTPUT_FILE} ({output_size:.1f} KB)")


if __name__ == "__main__":
    main()

"""外置提示词加载。

文件名带版本号，版本字符串会写入 trace，使每组评测数字都能归因到具体提示词。
占位符使用 __NAME__ 形式，避免与提示词里的 JSON 花括号冲突。
"""

from pathlib import Path


PROMPT_DIR = Path(__file__).parent
RESEARCH_SYSTEM = "research_system.v1"


def load_prompt(name: str, **values) -> str:
    """读取提示词并替换占位符；文件缺失时直接报错，不静默回退。"""
    path = PROMPT_DIR / f"{name}.txt"
    text = path.read_text(encoding="utf-8").strip()
    for key, value in values.items():
        text = text.replace(f"__{key.upper()}__", str(value))
    return text

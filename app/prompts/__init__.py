from functools import lru_cache
from pathlib import Path

from app.config import settings


@lru_cache(maxsize=32)
def load_prompt(filename: str, prompt_version: str = settings.prompt_version) -> str:
    prompt_path = Path(__file__).parent / filename
    if prompt_path.parent != Path(__file__).parent or prompt_path.suffix != ".md":
        raise ValueError("Invalid prompt file")
    return prompt_path.read_text(encoding="utf-8").strip()

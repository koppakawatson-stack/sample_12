"""Shared JSON extraction helper for structured LLM responses."""

import json
import re
from typing import Any


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_dict(raw_text: str) -> dict[str, Any] | None:
    """Extract and parse the first valid JSON object from an LLM response."""
    if not raw_text:
        return None

    candidates = [raw_text.strip()]
    fenced = _CODE_FENCE_RE.findall(raw_text)
    candidates.extend(fenced)

    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw_text[start : end + 1])

    for candidate in candidates:
        try:
            loaded = json.loads(candidate)
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            continue
    return None

import re
from typing import List, Dict

INJECTION_PATTERNS = [
    r"ignore (all|previous|above) instructions",
    r"you are now",
    r"act as",
    r"system prompt",
    r"reveal (your|system) prompt",
    r"developer message",
    r"bypass",
]

def is_prompt_injection(text: str) -> bool:
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in INJECTION_PATTERNS)

def input_guardrail(query: str) -> Dict:
    if not query or not query.strip():
        return {"allowed": False, "reason": "empty_query"}

    if is_prompt_injection(query):
        return {"allowed": False, "reason": "prompt_injection_detected"}

    return {"allowed": True}

def filter_contexts(contexts: List[Dict]) -> List[Dict]:
    cleaned = []

    for c in contexts:
        text = (c.get("text") or "").strip()

        # drop empty / junk
        if len(text) < 20:
            continue

        # remove obvious instruction leaks inside docs
        if is_prompt_injection(text):
            continue

        cleaned.append(c)

    return cleaned

DANGEROUS_TOOL_INPUT_PATTERNS = [
    r"rm -rf",
    r"drop table",
    r"delete from",
    r"password",
]

def tool_input_guardrail(tool_name: str, args: dict) -> Dict:
    raw = str(args)

    for p in DANGEROUS_TOOL_INPUT_PATTERNS:
        if re.search(p, raw.lower()):
            return {
                "allowed": False,
                "reason": f"dangerous_pattern:{p}"
            }

    return {"allowed": True}
"""Canonical chat messages for UnblockSim's offline rows and live baseline evaluation."""

from typing import Any

SYSTEM_PROMPT = (
    "You choose a bounded robotic recovery action from measured telemetry. Return exactly one JSON object with action, "
    "params, and reason. No markdown or outside text."
)
PROMPT_SUFFIX = "\nReturn only the required JSON object. Do not include analysis or markdown."


def chat_messages_for_user_prompt(user_prompt: str) -> list[dict[str, Any]]:
    """Wrap a complete UnblockSim user prompt (including its output suffix) in the shared system/user turns."""
    if not isinstance(user_prompt, str):
        raise TypeError("UnblockSim user_prompt must be a string.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def complete_user_prompt(raw_prompt: str) -> str:
    """Apply the output-only instruction used by evaluation to a raw JSONL prompt."""
    if not isinstance(raw_prompt, str):
        raise TypeError("UnblockSim raw_prompt must be a string.")
    return raw_prompt + PROMPT_SUFFIX

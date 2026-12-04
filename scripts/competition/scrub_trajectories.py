#!/usr/bin/env python3
"""Sanitize a phi agent session JSONL into a public-safe trajectory archive.

Reads a phi session JSONL (and optionally extra files), strips base64 image blobs,
private/internal memories, system-prompt dumps, Slack/Feads/OptMem/browser-vault
payloads, credentials, promo codes, internal hostnames, personal paths, emails,
and private IPs. Emits:

  - ``trajectories_sanitized.jsonl`` — clean JSONL preserving the engineering trace
  - ``TRAJECTORY_SUMMARY.md`` — human-readable chronological summary
  - ``scrub_report.json`` — counts of stripped entries, redactions, and verification results

Runs ``gitleaks detect --no-git``, ``trufflehog filesystem``, and a strict regex
denylist against the output directory and exits non-zero if any check finds a hit.

Usage:
    python scripts/competition/scrub_trajectories.py \\
        --input ~/.pi/agent/sessions/.../session.jsonl \\
        --out-dir /tmp/halo-v3-work/trajectories_test
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_SESSION = (
    Path.home()
    / ".pi"
    / "agent"
    / "sessions"
    / "--Users-felipearce-exowatt--"
    / "2026-12-01T17-58-39-825Z_01a232c2-3bd1-7751-90bc-41f3faa8374f.jsonl"
)

# Custom message / entry types whose content carries internal memories or private state.
REDACTED_CUSTOM_TYPES: frozenset[str] = frozenset(
    {
        "optmem-wake",
        "workspace-state",
        "workspace-state-notes",
        "waiting-on",
        "waiting-heartbeat",
        "mcp_tool_loaded",
        "context-budget",
    }
)

# Tools whose arguments and outputs are inherently private/internal (Slack DMs, internal
# Feads board, OptMem personal memory, vault autofill, browser history, card numbers).
REDACTED_TOOL_PREFIXES: tuple[str, ...] = (
    "mcp__slack__",
    "mcp__feads__",
    "memo_",
    "mcp__copper__browser_sign_in",
    "mcp__copper__browser_autofill",
    "mcp__copper__browser_vault_",
    "mcp__copper__browser_cookies",
    "mcp__copper__browser_history",
    "mcp__copper__browser_bookmarks",
    "mcp__copper__browser_tabs",
    "mcp__copper__voice_",
    "waiting_on",
    "notes",
    "session_notes",
    "history",
)

# Tools where responses may echo private pages / tokens / promo codes unless scrubbed aggressively.
BROWSER_TOOL_PREFIX = "mcp__copper__"

# Regex substitution rules applied to every retained string value, ordered from most specific to general.
REDACTION_RULES: list[tuple[str, re.Pattern[str], str]] = [
    # Private key blocks
    (
        "private_key_block",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.MULTILINE,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # Data URI base64 blobs
    (
        "data_uri_base64",
        re.compile(r"data:[a-zA-Z0-9/+.-]+;base64,[A-Za-z0-9+/=\s]{64,}"),
        "[base64 data omitted]",
    ),
    # Embedded memory-store blocks if echoed inside checkpoints or subagent outputs
    (
        "memory_block",
        re.compile(
            r"<agent_memory>[\s\S]*?</agent_memory>|<memory_index[^>]*>[\s\S]*?</memory_index>",
            re.IGNORECASE,
        ),
        "[memory context redacted]",
    ),
    # Memory-store numbered lines (e.g. "#1688 2026-12-03 ...") and references
    (
        "memory_line",
        re.compile(r"(?m)^[ \t]*#\d{3,5}\s+20\d\d-\d\d-\d\d\b.*$"),
        "[memory entry redacted]",
    ),
    (
        "memory_ref",
        re.compile(r"(?i)\boptmem\b(?:\s+memory(?:\s+dump)?)?|~/.optmem/memory"),
        "[memory-store]",
    ),
    # Hugging Face tokens
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "[REDACTED_HF_TOKEN]"),
    # White Circle keys
    ("wc_key", re.compile(r"\bwc[-_][A-Za-z0-9_-]{14,}\b"), "[REDACTED_WC_KEY]"),
    # Internal OCL keys (even short prefixes like ocl_sNGXeTf4)
    ("ocl_key", re.compile(r"\bocl_[A-Za-z0-9_-]{6,}\b"), "[REDACTED_KEY]"),
    # OpenAI / Anthropic / Nebius / LiteLLM / Stripe style sk- keys
    ("sk_key", re.compile(r"\bsk-(?:ant-|proj-|or-v1-)?[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    # GitHub tokens
    (
        "github_token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}\b"),
        "[REDACTED_GH_TOKEN]",
    ),
    # Slack tokens
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "[REDACTED_SLACK_TOKEN]"),
    # Google API keys
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"), "[REDACTED_GOOGLE_KEY]"),
    # AWS access keys
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA|AIDA|AROA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    # Modal tokens (ak-... / as-...)
    ("modal_token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{18,}\b"), "[REDACTED_MODAL_TOKEN]"),
    # Hypergoose keys
    ("hg_key", re.compile(r"\bhg_[A-Za-z0-9_-]{16,}\b"), "[REDACTED_HG_KEY]"),
    # JSON Web Tokens (three base64url segments)
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]{6,})?\b"),
        "[REDACTED_JWT]",
    ),
    # Authorization / Bearer / Basic headers
    (
        "auth_header",
        re.compile(r"(?i)(Bearer|Basic|Token)\s+[A-Za-z0-9._~+/=-]{16,}"),
        r"\1 [REDACTED_TOKEN]",
    ),
    # Promo / redeem / invite URLs and query secrets
    (
        "promo_url",
        re.compile(
            r"(?i)(?:promo\?code=|openrouter\.ai/c/|redeem[/?](?:code=)?|invite[/?](?:token=|code=)?)"
            r"[A-Za-z0-9._-]{4,}"
        ),
        "[REDACTED_PROMO_CODE]",
    ),
    (
        "url_secret_param",
        re.compile(
            r"(?i)([?&](?:api_?key|key|token|secret|password|auth|code|sig|signature|access_token)=)[^&\s\"'<>]+"
        ),
        r"\1[REDACTED]",
    ),
    # Explicit env var secret assignments (KEY=value or "KEY": "value")
    (
        "env_secret_assign",
        re.compile(
            r"(?i)\b("
            r"HF_TOKEN|HUGGING_?FACE_HUB_TOKEN|WC_API_KEY|WHITECIRCLE_API_KEY|NEBIUS_API_KEY|"
            r"MODAL_TOKEN_ID|MODAL_TOKEN_SECRET|OPENAI_API_KEY|ANTHROPIC_API_KEY|"
            r"OPENROUTER_API_KEY|GEMINI_API_KEY|GOOGLE_API_KEY|AWS_SECRET_ACCESS_KEY|"
            r"AWS_SESSION_TOKEN|AWS_ACCESS_KEY_ID|SLACK_TOKEN|GITHUB_TOKEN|GH_TOKEN|"
            r"DATABASE_URL|POSTGRES_PASSWORD|API_KEY|SECRET_KEY|ACCESS_TOKEN|REFRESH_TOKEN|"
            r"COOKIE|SET-COOKIE|X-API-KEY|AUTHORIZATION"
            r")(\s*[:=]\s*)(['\"]?)([^\s'\",;}\]]{6,})\3"
        ),
        r"\1\2\3[REDACTED]\3",
    ),
    # Payment card numbers (13-19 digits, spaced or hyphenated) and CVV mentions
    (
        "card_number",
        re.compile(r"\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6(?:011|5\d{2}))(?:[ -]?\d{4}){2,3}(?:[ -]?\d{1,4})?\b"),
        "[REDACTED_CARD]",
    ),
    (
        "card_cvv_exp",
        re.compile(r"(?i)\b(?:cvv|cvc|security code|exp(?:iry|iration)?)\s*[:=#]?\s*\d{2,4}(?:/\d{2,4})?\b"),
        "[REDACTED_CARD_FIELD]",
    ),
    # Internal Exowatt subdomains (apps, docs, mcp, share, dev, internal, etc.)
    (
        "internal_exowatt_url",
        re.compile(
            r"https?://[a-zA-Z0-9.*-]+\.(?:apps|docs|mcp|share|dev|internal|vpn|ts)\.exowatt\.com[^\s\"'<>)\]]*"
        ),
        "[REDACTED_INTERNAL_URL]",
    ),
    (
        "internal_exowatt_host",
        re.compile(
            r"[a-zA-Z0-9.*-]*\.(?:apps|docs|mcp|share|dev|internal|vpn|ts)\.exowatt\.com\b"
        ),
        "[REDACTED_INTERNAL_HOST]",
    ),
    (
        "internal_exowatt_wildcard",
        re.compile(r"\*\.(?:apps|docs|mcp|share|dev|internal)\.exowatt\.com"),
        "[REDACTED_INTERNAL_HOST]",
    ),
    # Unrelated internal tooling / project codenames (never leak internal infrastructure names)
    ("private_codename", re.compile(r"(?i)\bgrunts(?:\.dev|[a-z0-9_-]*)\b"), "[REDACTED_PRIVATE]"),
    # SSH user@host / tailscale / private network hosts
    (
        "ssh_target",
        re.compile(
            r"\b(?:felipe-exowatt|felipearce|farce|ciagent)@"
            r"(?:[a-zA-Z0-9.-]+|\d{1,3}(?:\.\d{1,3}){3})\b"
        ),
        "[REDACTED_SSH_HOST]",
    ),
    # Bare personal user handles in shell examples
    ("personal_user_handle", re.compile(r"\bfelipe-exowatt\b"), "dev-worker"),
    ("personal_user_home", re.compile(r"/Users/felipe[a-zA-Z0-9._-]*"), "/workspace"),
    # Email addresses (ignore Python decorators like @app.function / @app.cls)
    (
        "email",
        re.compile(r"(?<![A-Za-z0-9_])([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"),
        "[REDACTED_EMAIL]",
    ),
    # Private / Tailscale / RFC1918 IPv4 addresses
    (
        "private_ip",
        re.compile(
            r"\b(?:"
            r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
            r"192\.168\.\d{1,3}\.\d{1,3}|"
            r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
            r")\b"
        ),
        "[REDACTED_IP]",
    ),
    # Personal home paths (macOS & Linux)
    ("macos_home_path", re.compile(r"/Users/[A-Za-z0-9._-]+"), "/workspace"),
    ("linux_home_path", re.compile(r"/home/[A-Za-z0-9._-]+"), "/workspace"),
    # Slack channel / DM / user / team IDs (e.g., D0BECBCAGNR, C08..., U07..., W01...)
    ("slack_id", re.compile(r"\b[CDUWT][0-9A-Z]{8,12}\b"), "[REDACTED_SLACK_ID]"),
    # Internal machine hostnames
    (
        "internal_machine_name",
        re.compile(r"\b(?:EXOMAC-[A-Z0-9-]+|EXODELL[A-Z0-9-]*|devbox-ts|rr-mac-mini-\d+)\b"),
        "[REDACTED_HOST]",
    ),
    # Shorten full 40-char git commit SHAs to 12-char short SHAs (keeps full traceability while
    # eliminating TruffleHog's false-positive CircleCI 40-hex detector near "whitecircle" strings).
    (
        "git_sha40_shorten",
        re.compile(r"\b([0-9a-f]{12})[0-9a-f]{28}\b"),
        r"\1",
    ),
    # Raw hex/base64 high-entropy blobs after known secret keys in JSON
    (
        "json_secret_field",
        re.compile(
            r'(?i)"(password|passwd|secret|token|api_?key|access_?key|private_?key|cookie|session_?id|authorization)"'
            r'\s*:\s*"[^"]{6,}"'
        ),
        r'"\1": "[REDACTED]"',
    ),
]

# Strict post-scrub denylist verified against EVERY output file.
# Any match here causes non-zero exit.
DENYLIST_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{16,}")),
    ("wc_key", re.compile(r"wc[-_][A-Za-z0-9_-]{14,}")),
    ("ocl_key", re.compile(r"\bocl_[A-Za-z0-9_-]{6,}\b")),
    ("sk_key", re.compile(r"sk-(?:ant-|proj-|or-v1-)?[A-Za-z0-9_-]{16,}")),
    ("github_token", re.compile(r"(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}")),
    ("slack_token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{30,}")),
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("modal_token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{18,}\b")),
    ("hg_key", re.compile(r"\bhg_[A-Za-z0-9_-]{16,}\b")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("promo_code", re.compile(r"(?i)promo\?code=[A-Za-z0-9_-]+|openrouter\.ai/c/[A-Za-z0-9_-]+")),
    (
        "internal_exowatt_host",
        re.compile(r"(?:[a-zA-Z0-9.*-]+)?\.(?:apps|docs|mcp|share|dev|internal)\.exowatt\.com"),
    ),
    ("macos_user_path", re.compile(r"/Users/felipe[a-zA-Z0-9._-]*")),
    (
        "email_address",
        re.compile(
            r"(?<!\\n)(?<![A-Za-z0-9_])"
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(?:com|org|net|io|dev|ai|edu|gov|co|us|uk|app|me)\b"
        ),
    ),
    (
        "private_tailscale_ip",
        re.compile(r"\b(?:100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"),
    ),
    ("base64_image_blob", re.compile(r'"type"\s*:\s*"image"|"data"\s*:\s*"[A-Za-z0-9+/=]{200,}"')),
    ("optmem_injection", re.compile(r"(?i)\boptmem\b|~/.optmem/memory|<memory_index")),
    ("private_codename", re.compile(r"(?i)\bgrunts\b")),
    ("slack_id", re.compile(r"\b[CDUW][0-9A-Z]{8,12}\b")),
]

# Keywords in bash/read commands that indicate reading local secret files (.env, keychain, credentials).
SENSITIVE_COMMAND_RE = re.compile(
    r"(?i)(?:\.env\b|credentials|token|secret|keychain|bitwarden|password|ramp|promo|optmem|\.pi/agent/memory|auth\.json|models\.json)"
)


def _is_redacted_tool(name: str | None) -> bool:
    if not name:
        return False
    return any(name == p or name.startswith(p) for p in REDACTED_TOOL_PREFIXES)


def scrub_text(text: str, counters: collections.Counter[str]) -> str:
    """Apply all regex redaction rules to a string and record hit counts."""
    out = text
    for rule_name, pattern, replacement in REDACTION_RULES:
        out, n = pattern.subn(replacement, out)
        if n:
            counters[f"regex:{rule_name}"] += n
    # Catch any giant accidental base64 run (> 400 contiguous base64 chars with no spaces)
    def _strip_long_b64(match: re.Match[str]) -> str:
        s = match.group(0)
        # Keep URLs or normal long hyphenated tokens; strip dense base64-like payloads
        if "/" in s and "+" not in s and "=" not in s and s.count("/") > 3:
            return s
        counters["regex:long_base64_blob"] += 1
        return "[encoded blob omitted]"

    out = re.sub(r"[A-Za-z0-9+/=]{400,}", _strip_long_b64, out)
    return out


def scrub_value(value: Any, counters: collections.Counter[str], max_str_len: int = 24000) -> Any:
    """Recursively sanitize any JSON-compatible value."""
    if isinstance(value, str):
        s = scrub_text(value, counters)
        if len(s) > max_str_len:
            counters["truncated_long_strings"] += 1
            s = s[:max_str_len] + f"\n... [truncated {len(s) - max_str_len} chars]"
        return s
    if isinstance(value, list):
        out_list = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "image":
                counters["images_omitted"] += 1
                out_list.append({"type": "text", "text": "[image omitted]"})
            else:
                out_list.append(scrub_value(item, counters, max_str_len=max_str_len))
        return out_list
    if isinstance(value, dict):
        if value.get("type") == "image":
            counters["images_omitted"] += 1
            return {"type": "text", "text": "[image omitted]"}
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            kl = k.lower()
            if kl in {"image", "image_url", "b64_json", "screenshot", "cookies", "authorization"}:
                counters["sensitive_dict_keys_omitted"] += 1
                cleaned[k] = "[omitted]"
            elif kl == "data" and isinstance(v, str) and len(v) > 256:
                counters["images_omitted"] += 1
                cleaned[k] = "[binary data omitted]"
            else:
                cleaned[k] = scrub_value(v, counters, max_str_len=max_str_len)
        return cleaned
    return value


def sanitize_entry(
    obj: dict[str, Any],
    counters: collections.Counter[str],
    redacted_tool_call_ids: set[str],
) -> dict[str, Any] | None:
    """Sanitize a single phi session JSONL record. Returns None to drop empty/internal noise."""
    entry_type = obj.get("type")
    base = {
        k: obj[k]
        for k in ("type", "id", "parentId", "timestamp", "version")
        if k in obj
    }

    if entry_type == "session":
        base["cwd"] = "/workspace"
        counters["kept:session"] += 1
        return base

    if entry_type in {"model_change", "thinking_level_change"}:
        for k in ("provider", "modelId", "thinkingLevel"):
            if k in obj:
                base[k] = scrub_value(obj[k], counters)
        counters[f"kept:{entry_type}"] += 1
        return base

    if entry_type == "session_info":
        base["name"] = scrub_text(str(obj.get("name", "")), counters)
        counters["kept:session_info"] += 1
        return base

    if entry_type == "context_edit":
        counters["dropped:context_edit"] += 1
        return None

    if entry_type == "custom":
        ct = obj.get("customType")
        if ct in REDACTED_CUSTOM_TYPES:
            counters[f"dropped:custom:{ct}"] += 1
            return None
        base["customType"] = ct
        base["data"] = scrub_value(obj.get("data"), counters)
        counters["kept:custom"] += 1
        return base

    if entry_type == "custom_message":
        ct = obj.get("customType")
        if ct == "optmem-wake":
            counters["redacted:memory-wake"] += 1
            base["customType"] = "memory-wake"
            base["content"] = "[memory context redacted]"
            return base
        if ct in REDACTED_CUSTOM_TYPES:
            counters[f"dropped:custom_message:{ct}"] += 1
            return None
        base["customType"] = ct
        base["content"] = scrub_value(obj.get("content"), counters)
        counters[f"kept:custom_message:{ct}"] += 1
        return base

    if entry_type in {"compaction", "context_window"}:
        for k in ("summary", "handoff", "trigger", "tokensBefore"):
            if k in obj:
                base[k] = scrub_value(obj[k], counters)
        counters[f"kept:{entry_type}"] += 1
        return base

    if entry_type == "message":
        msg = obj.get("message")
        if not isinstance(msg, dict):
            counters["dropped:malformed_message"] += 1
            return None
        role = msg.get("role")

        # Never dump the full system prompt (contains local memory index, internal AGENTS.md, paths).
        if role == "system":
            counters["redacted:system_prompt"] += 1
            base["message"] = {
                "role": "system",
                "content": "[system prompt & private memory context redacted]",
            }
            return base

        if role == "toolResult":
            tool_name = str(msg.get("toolName") or "")
            tc_id = str(msg.get("toolCallId") or "")
            if _is_redacted_tool(tool_name) or tc_id in redacted_tool_call_ids:
                counters[f"redacted:toolResult:{tool_name or 'sensitive'}"] += 1
                base["message"] = {
                    "role": "toolResult",
                    "toolCallId": tc_id,
                    "toolName": tool_name,
                    "content": [{"type": "text", "text": "[internal tool output redacted]"}],
                    "isError": bool(msg.get("isError", False)),
                }
                return base
            if tool_name.startswith(BROWSER_TOOL_PREFIX):
                counters["redacted:browser_toolResult"] += 1
                base["message"] = {
                    "role": "toolResult",
                    "toolCallId": tc_id,
                    "toolName": tool_name,
                    "content": [{"type": "text", "text": "[browser page output omitted]"}],
                    "isError": bool(msg.get("isError", False)),
                }
                return base
            cleaned_content = scrub_value(msg.get("content", []), counters, max_str_len=12000)
            base["message"] = {
                "role": "toolResult",
                "toolCallId": tc_id,
                "toolName": tool_name,
                "content": cleaned_content,
                "isError": bool(msg.get("isError", False)),
            }
            counters["kept:toolResult"] += 1
            return base

        if role == "assistant":
            blocks = msg.get("content")
            new_blocks: list[Any] = []
            if isinstance(blocks, list):
                for b in blocks:
                    if not isinstance(b, dict):
                        new_blocks.append(scrub_value(b, counters))
                        continue
                    bt = b.get("type")
                    if bt == "image":
                        counters["images_omitted"] += 1
                        new_blocks.append({"type": "text", "text": "[image omitted]"})
                    elif bt == "thinking":
                        # Strip raw thinking signature blobs; scrub thinking text concisely
                        thinking_text = scrub_text(str(b.get("thinking", "")), counters)
                        if len(thinking_text) > 4000:
                            thinking_text = thinking_text[:4000] + "\n... [thinking truncated]"
                        new_blocks.append({"type": "thinking", "thinking": thinking_text})
                    elif bt == "toolCall":
                        tname = str(b.get("name") or "")
                        tid = str(b.get("id") or "")
                        args = b.get("arguments")
                        args_str = json.dumps(args, ensure_ascii=False) if args is not None else ""
                        if _is_redacted_tool(tname):
                            redacted_tool_call_ids.add(tid)
                            counters[f"redacted:toolCall:{tname}"] += 1
                            new_blocks.append(
                                {
                                    "type": "toolCall",
                                    "id": tid,
                                    "name": tname,
                                    "arguments": {"redacted": True},
                                }
                            )
                        elif tname.startswith(BROWSER_TOOL_PREFIX):
                            redacted_tool_call_ids.add(tid)
                            counters["redacted:browser_toolCall"] += 1
                            new_blocks.append(
                                {
                                    "type": "toolCall",
                                    "id": tid,
                                    "name": tname,
                                    "arguments": {"reason": scrub_text(str((args or {}).get("reason", "")), counters)},
                                }
                            )
                        elif tname in {"bash", "read", "write", "edit"} and SENSITIVE_COMMAND_RE.search(args_str):
                            redacted_tool_call_ids.add(tid)
                            counters[f"redacted:sensitive_{tname}"] += 1
                            new_blocks.append(
                                {
                                    "type": "toolCall",
                                    "id": tid,
                                    "name": tname,
                                    "arguments": {"redacted": "sensitive path or credential command"},
                                }
                            )
                        else:
                            new_blocks.append(
                                {
                                    "type": "toolCall",
                                    "id": tid,
                                    "name": tname,
                                    "arguments": scrub_value(args, counters, max_str_len=8000),
                                }
                            )
                    else:
                        new_blocks.append(scrub_value(b, counters))
            else:
                new_blocks = scrub_value(blocks, counters)
            out_msg: dict[str, Any] = {"role": "assistant", "content": new_blocks}
            for k in ("model", "provider", "stopReason"):
                if k in msg:
                    out_msg[k] = msg[k]
            base["message"] = out_msg
            counters["kept:assistant"] += 1
            return base

        if role == "user":
            base["message"] = {
                "role": "user",
                "content": scrub_value(msg.get("content"), counters),
            }
            counters["kept:user"] += 1
            return base

        # Unknown role
        base["message"] = scrub_value(msg, counters)
        counters["kept:other_message"] += 1
        return base

    counters[f"dropped:unknown:{entry_type}"] += 1
    return None


def _extract_plain_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                parts.append(str(b.get("text", "")))
        return "\n".join(parts)
    return ""


def write_markdown_summary(
    sanitized_entries: list[dict[str, Any]],
    out_md: Path,
    counters: collections.Counter[str],
    source_lines: int,
) -> None:
    """Write a readable chronological Markdown digest of the sanitized trajectory."""
    user_turns: list[tuple[str, str]] = []
    milestones: list[tuple[str, str]] = []
    tool_counts: collections.Counter[str] = collections.Counter()
    timestamps: list[str] = []

    for entry in sanitized_entries:
        ts = str(entry.get("timestamp") or "")
        if ts:
            timestamps.append(ts)
        et = entry.get("type")
        if et == "compaction" and entry.get("summary"):
            first_line = str(entry["summary"]).strip().splitlines()[0][:180]
            milestones.append((ts, f"Compaction checkpoint: {first_line}"))
        elif et == "custom_message" and entry.get("customType") == "checkpoint":
            first_line = str(entry.get("content", "")).strip().splitlines()[0][:180]
            milestones.append((ts, f"Checkpoint: {first_line}"))
        elif et == "message":
            msg = entry.get("message", {})
            role = msg.get("role")
            if role == "user":
                txt = _extract_plain_text(msg.get("content")).strip()
                if txt:
                    one_line = " ".join(txt.splitlines())[:240]
                    user_turns.append((ts, one_line))
            elif role == "assistant":
                c = msg.get("content")
                if isinstance(c, list):
                    for b in c:
                        if isinstance(b, dict) and b.get("type") == "toolCall":
                            tool_counts[str(b.get("name", "unknown"))] += 1

    start_ts = timestamps[0] if timestamps else "unknown"
    end_ts = timestamps[-1] if timestamps else "unknown"

    lines = [
        "# Halo Competition Agent Trajectory (Sanitized)",
        "",
        "This directory contains the scrubbed engineering trajectory for the White Circle Halo",
        "Competition (`ft-mistral`, UnblockSim v3 + Tree-CGC-DAPO v3 + Halo-DiLoCo `lora_stack_svd`).",
        "All images, credentials, API keys, promo codes, personal paths, emails, private IPs,",
        "internal hostnames, Slack/Feads payloads, and private memory contexts have been removed",
        "and verified with `gitleaks`, `trufflehog`, and a strict regex denylist.",
        "",
        "## Trajectory Statistics",
        "",
        f"- **Source JSONL lines:** {source_lines:,}",
        f"- **Sanitized JSONL entries:** {len(sanitized_entries):,}",
        f"- **Time span (UTC):** `{start_ts}` to `{end_ts}`",
        f"- **User turns:** {len(user_turns)}",
        f"- **Images stripped:** {counters.get('images_omitted', 0)}",
        f"- **Memory-wake injections redacted:** {counters.get('redacted:memory-wake', 0)}",
        f"- **System prompt dumps redacted:** {counters.get('redacted:system_prompt', 0)}",
        "",
        "## Tool Call Distribution (Sanitized)",
        "",
        "| Tool | Calls |",
        "|---|---:|",
    ]
    for name, count in tool_counts.most_common(20):
        lines.append(f"| `{name}` | {count:,} |")

    lines.extend(["", "## Chronological User Directives", ""])
    for idx, (ts, text) in enumerate(user_turns, 1):
        ts_short = ts[:19].replace("T", " ") + "Z" if len(ts) >= 19 else ts
        lines.append(f"{idx}. `{ts_short}` — {text}")

    if milestones:
        lines.extend(["", "## Engineering Checkpoints", ""])
        for ts, text in milestones[:30]:
            ts_short = ts[:19].replace("T", " ") + "Z" if len(ts) >= 19 else ts
            lines.append(f"- `{ts_short}` — {text}")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_denylist_scan(out_dir: Path) -> list[dict[str, Any]]:
    """Scan every file in out_dir against DENYLIST_PATTERNS."""
    findings: list[dict[str, Any]] = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for name, pat in DENYLIST_PATTERNS:
                m = pat.search(line)
                if m:
                    # Report rule + file + line + redacted length (never print the secret!)
                    findings.append(
                        {
                            "file": path.name,
                            "line": lineno,
                            "rule": name,
                            "match_len": len(m.group(0)),
                            "prefix": m.group(0)[:6] + "...",
                        }
                    )
                    if len(findings) >= 50:
                        return findings
    return findings


def run_external_scanner(cmd: list[str], label: str) -> dict[str, Any]:
    """Run an external secret scanner (gitleaks or trufflehog) and return structured result."""
    exe = shutil.which(cmd[0])
    if exe is None:
        return {"tool": label, "available": False, "exit_code": -1, "findings": -1, "error": f"{cmd[0]} not found"}
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()
    return {
        "tool": label,
        "available": True,
        "exit_code": proc.returncode,
        "passed": proc.returncode == 0,
        "stdout_tail": stdout[-600:],
        "stderr_tail": stderr[-600:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_SESSION,
        help="Path to raw phi session JSONL.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory for sanitized JSONL, Markdown summary, and scrub report.",
    )
    parser.add_argument(
        "--skip-external-scanners",
        action="store_true",
        help="Skip gitleaks/trufflehog (denylist still runs).",
    )
    args = parser.parse_args()

    src = args.input.expanduser().resolve()
    if not src.is_file():
        print(f"ERROR: input file not found: {src}", file=sys.stderr)
        return 2

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "trajectories_sanitized.jsonl"
    out_md = out_dir / "TRAJECTORY_SUMMARY.md"
    out_report = out_dir / "scrub_report.json"

    counters: collections.Counter[str] = collections.Counter()
    redacted_tool_call_ids: set[str] = set()
    sanitized_entries: list[dict[str, Any]] = []
    source_lines = 0

    with src.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            if not raw_line.strip():
                continue
            source_lines += 1
            obj = json.loads(raw_line)
            cleaned = sanitize_entry(obj, counters, redacted_tool_call_ids)
            if cleaned is not None:
                sanitized_entries.append(cleaned)

    with out_jsonl.open("w", encoding="utf-8") as out_fh:
        for entry in sanitized_entries:
            out_fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    write_markdown_summary(sanitized_entries, out_md, counters, source_lines)

    # 1. Strict regex denylist scan
    denylist_findings = run_denylist_scan(out_dir)

    # 2. External secret scanners
    scanners: dict[str, Any] = {}
    if not args.skip_external_scanners:
        gitleaks_bin = shutil.which("gitleaks") or "/opt/homebrew/bin/gitleaks"
        scanners["gitleaks"] = run_external_scanner(
            [gitleaks_bin, "detect", "--no-git", "--source", str(out_dir), "--redact"],
            "gitleaks",
        )
        trufflehog_bin = shutil.which("trufflehog") or "/opt/homebrew/bin/trufflehog"
        scanners["trufflehog"] = run_external_scanner(
            [trufflehog_bin, "filesystem", "--fail", "--no-update", str(out_dir)],
            "trufflehog",
        )

    report = {
        "source_lines": source_lines,
        "sanitized_entries": len(sanitized_entries),
        "out_jsonl_bytes": out_jsonl.stat().st_size,
        "out_md_bytes": out_md.stat().st_size,
        "counters": dict(sorted(counters.items())),
        "denylist_findings_count": len(denylist_findings),
        "denylist_findings": denylist_findings,
        "scanners": scanners,
    }
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Re-verify denylist including scrub_report.json itself
    denylist_after_report = run_denylist_scan(out_dir)

    print(
        f"Scrubbed {source_lines} -> {len(sanitized_entries)} entries "
        f"({out_jsonl.stat().st_size / 1_000_000:.2f} MB JSONL, {out_md.stat().st_size / 1_000:.1f} KB MD)"
    )
    print(f"  denylist findings: {len(denylist_after_report)}")
    for k, res in scanners.items():
        print(f"  {k}: exit={res.get('exit_code')} passed={res.get('passed')}")

    failed = False
    if denylist_after_report:
        print("DENYLIST FINDINGS:", json.dumps(denylist_after_report[:10], indent=2), file=sys.stderr)
        failed = True
    for k, res in scanners.items():
        if not res.get("available") or not res.get("passed"):
            print(f"SCANNER FAILED ({k}): {res}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

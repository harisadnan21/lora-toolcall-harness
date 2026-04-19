"""Parse a model's text output into a structured ToolCall (or nothing).

Why this module exists
----------------------
Small LMs emit tool calls in many flavors even after fine-tuning:

- canonical JSON:         ``{"tool_call": {"name": "...", "arguments": {...}}}``
- bare JSON object:       ``{"name": "...", "arguments": {...}}``
- markdown-fenced JSON:   ``` ```json\\n{...}\\n``` ```
- Qwen-style tags:        ``<tool_call>{...}</tool_call>``
- OpenAI choice shape:    ``{"function": {"name": "...", "arguments": "{...}"}}``
- pure natural language:  "I'll call get_weather with location=Austin"

The harness needs to distinguish these cases, especially:

  a) "model chose not to call a tool"  (legitimate, for chat/refuse/clarify)
  b) "model tried but output is malformed"  (JSON parsing failure)
  c) "model called a tool" (success path; now validate the call)

So parsing returns a ``ParseResult`` with three possible states:
``tool_call``, ``no_tool`` (plain text answer), or ``error`` (attempted but
broken).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from loraharness.data.schemas import ToolCall


@dataclass
class ParseResult:
    """Outcome of parsing a model response."""

    kind: str  # "tool_call" | "no_tool" | "error"
    tool_call: ToolCall | None = None
    text: str = ""  # natural-language text extracted (for no_tool / error)
    error: str = ""  # reason, only set when kind == "error"

    @property
    def is_tool_call(self) -> bool:
        return self.kind == "tool_call"

    @property
    def is_error(self) -> bool:
        return self.kind == "error"


# --------------------------------------------------------------------------- #
#  Format extractors — each returns a dict or None. We try them in order.
# --------------------------------------------------------------------------- #

_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json|tool_call)?\s*(\{.*?\})\s*```", re.DOTALL)


def _find_first_balanced_json(s: str) -> str | None:
    """Return the first balanced ``{...}`` substring, accounting for strings.

    ``json.JSONDecoder.raw_decode`` almost works, but it chokes if there's
    leading prose. So we scan for an opening brace and walk a depth counter.
    """
    start = s.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return s[start : i + 1]
        start = s.find("{", start + 1)
    return None


def _try_json(s: str) -> dict[str, Any] | None:
    try:
        out = json.loads(s)
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def _normalize_arguments(args: Any) -> dict[str, Any] | None:
    """Arguments can arrive either as a dict or (OpenAI-style) a JSON string."""
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        parsed = _try_json(args)
        if parsed is not None:
            return parsed
    return None


def _tool_call_from_dict(obj: dict[str, Any]) -> ToolCall | None:
    """Map one of several known tool-call shapes into a ToolCall."""
    # Shape 1: {"tool_call": {"name": ..., "arguments": ...}}
    if "tool_call" in obj and isinstance(obj["tool_call"], dict):
        return _tool_call_from_dict(obj["tool_call"])

    # Shape 2: OpenAI choice-ish: {"function": {"name": ..., "arguments": ...}}
    if "function" in obj and isinstance(obj["function"], dict):
        fn = obj["function"]
        name = fn.get("name")
        args = _normalize_arguments(fn.get("arguments", {}))
        if isinstance(name, str) and args is not None:
            return ToolCall(name=name, arguments=args)

    # Shape 3: bare {"name": ..., "arguments": ...}
    name = obj.get("name")
    if isinstance(name, str):
        args = _normalize_arguments(obj.get("arguments", {}))
        if args is not None:
            return ToolCall(name=name, arguments=args)

    return None


# --------------------------------------------------------------------------- #
#  Public entry point
# --------------------------------------------------------------------------- #


def parse_tool_call(text: str) -> ParseResult:
    """Attempt to recover a ToolCall from arbitrary model output.

    Strategy (in order):
        1. Look for ``<tool_call>...</tool_call>`` tags (Qwen-style).
        2. Look for a ```` ```json ``` ```` fenced block.
        3. Walk the string for the first balanced ``{...}`` and try JSON.

    If any stage finds a JSON object but it doesn't match a known tool-call
    shape, we return ``kind="error"`` with an explanation — that's a signal
    to the harness that the model *tried* and failed, which should be scored
    differently from a clean natural-language answer.
    """
    text = text.strip()
    if not text:
        return ParseResult(kind="no_tool", text="")

    # 1. Tagged
    m = _TAG_RE.search(text)
    if m:
        obj = _try_json(m.group(1))
        if obj is None:
            return ParseResult(kind="error", error="malformed JSON inside <tool_call> tags", text=text)
        call = _tool_call_from_dict(obj)
        if call:
            return ParseResult(kind="tool_call", tool_call=call)
        return ParseResult(kind="error", error="<tool_call> JSON missing name/arguments", text=text)

    # 2. Fenced
    m = _FENCE_RE.search(text)
    if m:
        obj = _try_json(m.group(1))
        if obj is None:
            return ParseResult(kind="error", error="malformed JSON inside code fence", text=text)
        call = _tool_call_from_dict(obj)
        if call:
            return ParseResult(kind="tool_call", tool_call=call)
        # Fenced JSON that isn't a tool call — treat as no_tool but keep text.
        return ParseResult(kind="no_tool", text=text)

    # 3. First balanced JSON object anywhere in the text
    cand = _find_first_balanced_json(text)
    if cand is not None:
        obj = _try_json(cand)
        if obj is not None:
            call = _tool_call_from_dict(obj)
            if call:
                return ParseResult(kind="tool_call", tool_call=call)

    # Nothing JSON-shaped matched a tool call — plain text answer.
    return ParseResult(kind="no_tool", text=text)

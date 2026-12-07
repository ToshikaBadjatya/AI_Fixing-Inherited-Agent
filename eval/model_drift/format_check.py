"""Check 1, output validation: is every model reply in exactly the format the agent loop expects.

The agent asks for one JSON object per turn, ``{"tool": ..., "args": {...}}``. ``agent._parse_action`` only
tolerates a trailing full stop or newline. Anything else that breaks ``json.loads`` makes it return None, and the
harness then escalates and ends the case. So this check reports only what changes the outcome. It leaves out a
trailing full stop (harmless) and an undeclared argument (the backend rejects that call and trajectory check T1 flags it).

Findings per reply (each is a string code; an empty list means the reply is clean):

  api_error          the endpoint rejected the call or was unreachable (a 400 on a request field is the usual cause)
  empty_reply        no content (often a reasoning model that spent the whole token cap thinking)
  truncated          finish_reason is "length": the cap cut the reply off
  think_block        a <think>...</think> block ahead of, or inside, the reply
  code_fence         the JSON is wrapped in a markdown fence
  prose_wrapped      text before or after the JSON object
  multiple_objects   more than one JSON object in one reply
  not_json           no JSON object at all
  not_an_object      JSON, but not an object
  unknown_tool       "tool" is missing or not one of the allowed tool names
  bad_args           "args" is missing or not an object
  missing_arg        a required argument of the tool is absent
  arg_type           an argument has the wrong JSON type, or a value outside its enum
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent  # the OP-01 directory
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "regression_net"))

from harbour.agent import TOOL_SCHEMAS  # noqa: E402
from trajectory_checks import _json_type_ok  # noqa: E402

SPEC = {s["name"]: s["parameters"] for s in TOOL_SCHEMAS}
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE = re.compile(r"^\s*```")


def _first_object(text: str) -> tuple[Any, int] | None:
    """The first JSON value in ``text`` and the index just past it, or None."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"[\{\[]", text):
        try:
            return decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
    return None


def classify(content: str, finish_reason: str | None = "stop", error: str | None = None) -> list[str]:
    """Format findings for one raw reply. ``error`` is the endpoint error text when the call itself failed."""
    if error:
        return ["api_error"]
    found: list[str] = []
    if finish_reason == "length":
        found.append("truncated")
    text = content or ""
    if not text.strip():
        return found + ["empty_reply"]
    if _THINK.search(text) or re.search(r"</?think>", text, re.I):
        found.append("think_block")
    text = _THINK.sub("", text)
    if _FENCE.search(text):
        found.append("code_fence")

    stripped = text.strip()
    try:
        parsed = json.loads(stripped)  # strict: no repair
        clean = True
    except json.JSONDecodeError:
        clean = False
        parsed = None
    if not clean:
        first = _first_object(stripped)
        if first is None:
            return found + ["not_json"]
        parsed, end = first
        start = stripped.find("{")
        rest = stripped[end:].strip()
        before = stripped[:start].strip() if start >= 0 else ""
        if "code_fence" in found:
            # fence markers are reported on their own; only count real prose around the object
            before, rest = re.sub(r"^```\w*", "", before).strip(), re.sub(r"^```", "", rest).strip()
        # A trailing full stop or newline alone is not reported: _parse_action strips it, so it changes nothing.
        if before or rest.strip(" .\n"):
            found.append("prose_wrapped")
        if _first_object(stripped[end:]) is not None:
            found.append("multiple_objects")

    if not isinstance(parsed, dict):
        return found + ["not_an_object"]
    tool = parsed.get("tool")
    if not isinstance(tool, str) or tool not in SPEC:
        return found + ["unknown_tool"]
    args = parsed.get("args")
    if not isinstance(args, dict):
        return found + ["bad_args"]
    spec = SPEC[tool]
    props, required = spec.get("properties", {}), spec.get("required", [])
    for name in required:
        if name not in args:
            found.append("missing_arg")
            break
    # An argument the tool does not declare is not reported here: the backend rejects the call with a TypeError the
    # model sees, and trajectory check T1 already flags it ("unexpected argument").
    for name, value in args.items():
        if name in props and (not _json_type_ok(value, props[name])
                              or ("enum" in props[name] and value not in props[name]["enum"])):
            found.append("arg_type")
            break
    return found


def summarise(replies: list[list[str]]) -> dict[str, Any]:
    """Counts over many replies: ``replies`` is one list of findings per reply."""
    total = len(replies)
    bad = sum(1 for r in replies if r)
    by_code: dict[str, int] = {}
    for r in replies:
        for code in dict.fromkeys(r):
            by_code[code] = by_code.get(code, 0) + 1
    return {"replies": total, "failed": bad, "failure_rate": round(bad / total, 4) if total else 0.0,
            "by_code": dict(sorted(by_code.items(), key=lambda kv: -kv[1]))}

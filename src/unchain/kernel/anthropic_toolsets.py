"""Anthropic tool-set wire projection (``computer_toolset_20260801``).

A tool set is declared once in ``tools`` but the model calls its members as
separate ``tool_use`` blocks: ``name`` is the member (for example
``left_click``), ``toolset_name`` names the set, and ``input`` carries only the
member's parameters. Every ``tool_result`` for a member must echo the same
``toolset_name``.

Unchain executes one host tool per set. The canonical durable ``ToolCall``
therefore uses the set name as the tool name and folds the member into the
arguments::

    ToolCall(name="computer",
             arguments={"action": "left_click", "coordinate": [10, 20],
                        "toolset_name": "computer"})

``toolset_name`` inside the arguments is the marker that the call came from a
tool set; without it a call is an ordinary tool call and is never projected
back into tool-set form. The projection is exact in both directions so the
durable compiler, the replay semantic check and the wire contract agree.

Only registered tool-set names are admitted (closed): an unknown
``toolset_name`` from a provider response is a protocol error, not an ordinary
tool call.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

from .types import ToolCall

COMPUTER_TOOLSET_TYPE = "computer_toolset_20260801"
COMPUTER_TOOLSET_NAME = "computer"

# Tool-set names the host can execute. Closed admission: anything else fails.
ANTHROPIC_TOOLSET_NAMES = frozenset({COMPUTER_TOOLSET_NAME})
# Tool-set declarations are nameless on the wire; this is their stable name.
ANTHROPIC_TOOLSET_NAME_BY_TYPE = {COMPUTER_TOOLSET_TYPE: COMPUTER_TOOLSET_NAME}

TOOLSET_NAME_KEY = "toolset_name"
TOOLSET_MEMBER_KEY = "action"
_HOST_ROUTING_KEYS = frozenset(
    {TOOLSET_NAME_KEY, TOOLSET_MEMBER_KEY, "type", "actions", "provider", "protocol"}
)

# Anthropic's documented text for members skipped after an earlier failure.
TOOLSET_SKIPPED_TEXT = (
    "Not executed: an earlier computer action in this turn failed."
)
TOOLSET_SKIPPED_RESULT_KEY = "toolset_skipped"
TOOLSET_OUTCOME_KEY = "anthropic_toolset_outcome"


def anthropic_toolset_schema_name(schema: Any, provider: Any) -> str | None:
    """Stable internal name for a nameless Anthropic tool-set declaration."""

    if str(provider or "").strip().lower() not in {"anthropic", "hyperspace"}:
        return None
    if not isinstance(schema, Mapping) or "name" in schema:
        return None
    return ANTHROPIC_TOOLSET_NAME_BY_TYPE.get(schema.get("type"))


class AnthropicToolsetError(ValueError):
    """A tool-set block or call does not match the tool-set contract."""


def tool_call_from_toolset_block(block: Mapping[str, Any]) -> ToolCall:
    """Fold one member ``tool_use`` block into the canonical host ToolCall."""

    toolset_name = block.get(TOOLSET_NAME_KEY)
    if not isinstance(toolset_name, str) or toolset_name not in ANTHROPIC_TOOLSET_NAMES:
        raise AnthropicToolsetError(
            f"Anthropic tool_use names unsupported toolset {toolset_name!r}"
        )
    call_id = block.get("id")
    member = block.get("name")
    member_input = block.get("input")
    if not isinstance(call_id, str) or not call_id:
        raise AnthropicToolsetError("Anthropic toolset tool_use is missing id")
    if not isinstance(member, str) or not member:
        raise AnthropicToolsetError("Anthropic toolset tool_use is missing name")
    if not isinstance(member_input, Mapping):
        raise AnthropicToolsetError("Anthropic toolset tool_use input must be an object")
    if _HOST_ROUTING_KEYS.intersection(member_input):
        # Only the outer member determines which host action and protocol run.
        raise AnthropicToolsetError(
            "Anthropic toolset tool_use input uses a reserved key"
        )
    arguments = {
        TOOLSET_MEMBER_KEY: member,
        **copy.deepcopy(dict(member_input)),
        TOOLSET_NAME_KEY: toolset_name,
    }
    return ToolCall(call_id=call_id, name=toolset_name, arguments=arguments)


def toolset_name_for_call(name: Any, arguments: Any) -> str | None:
    """Return the tool-set name when ``(name, arguments)`` is a folded member."""

    if not isinstance(arguments, Mapping):
        return None
    toolset_name = arguments.get(TOOLSET_NAME_KEY)
    if not isinstance(toolset_name, str) or name != toolset_name:
        return None
    if toolset_name not in ANTHROPIC_TOOLSET_NAMES:
        return None
    member = arguments.get(TOOLSET_MEMBER_KEY)
    if not isinstance(member, str) or not member:
        return None
    return toolset_name


def is_toolset_call(tool_call: Any) -> bool:
    return (
        toolset_name_for_call(
            getattr(tool_call, "name", None),
            getattr(tool_call, "arguments", None),
        )
        is not None
    )


def toolset_tool_use_block(
    *,
    call_id: str,
    name: Any,
    arguments: Any,
) -> dict[str, Any] | None:
    """Project a folded call back to its native member ``tool_use`` block.

    Returns ``None`` for an ordinary (non-tool-set) call.
    """

    toolset_name = toolset_name_for_call(name, arguments)
    if toolset_name is None:
        return None
    member_input = {
        key: copy.deepcopy(value)
        for key, value in dict(arguments).items()
        if key not in {TOOLSET_MEMBER_KEY, TOOLSET_NAME_KEY}
    }
    return {
        "type": "tool_use",
        "id": call_id,
        "name": arguments[TOOLSET_MEMBER_KEY],
        TOOLSET_NAME_KEY: toolset_name,
        "input": member_input,
    }


def toolset_result_is_error(tool_result: Any) -> bool:
    """Whether a host result for a tool-set member must be sent as an error."""

    if not isinstance(tool_result, Mapping):
        return True
    if tool_result.get(TOOLSET_SKIPPED_RESULT_KEY) is True:
        return True
    if tool_result.get("denied") is True:
        return True
    if tool_result.get("ok") is False:
        return True
    return "error" in tool_result


def toolset_skipped_result(tool_name: str) -> dict[str, Any]:
    return {
        "ok": False,
        TOOLSET_SKIPPED_RESULT_KEY: True,
        "tool": tool_name,
        "result": TOOLSET_SKIPPED_TEXT,
    }


def toolset_outcome(result: Any) -> str | None:
    if isinstance(result, Mapping) and result.get(TOOLSET_SKIPPED_RESULT_KEY) is True:
        return "skipped"
    return "error" if toolset_result_is_error(result) else None


def apply_toolset_outcome(result: Any, outcome: Any) -> Any:
    """Keep protocol control facts independent of a paged or redacted output."""
    if outcome == "skipped":
        return toolset_skipped_result(COMPUTER_TOOLSET_NAME)
    if outcome == "error":
        payload = dict(result) if isinstance(result, Mapping) else {"result": result}
        payload["ok"] = False
        return payload
    return result


def batch_has_failed_toolset_result(result_messages: Any, toolset_name: str) -> bool:
    """True when an earlier result of this model turn failed for the set."""

    if not isinstance(result_messages, (list, tuple)):
        return False
    for message in result_messages:
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, (list, tuple)):
            continue
        for block in content:
            if (
                isinstance(block, Mapping)
                and block.get("type") == "tool_result"
                and block.get(TOOLSET_NAME_KEY) == toolset_name
                and block.get("is_error") is True
            ):
                return True
    return False


__all__ = [
    "ANTHROPIC_TOOLSET_NAMES",
    "ANTHROPIC_TOOLSET_NAME_BY_TYPE",
    "anthropic_toolset_schema_name",
    "AnthropicToolsetError",
    "COMPUTER_TOOLSET_NAME",
    "COMPUTER_TOOLSET_TYPE",
    "TOOLSET_MEMBER_KEY",
    "TOOLSET_NAME_KEY",
    "TOOLSET_SKIPPED_RESULT_KEY",
    "TOOLSET_SKIPPED_TEXT",
    "batch_has_failed_toolset_result",
    "is_toolset_call",
    "tool_call_from_toolset_block",
    "toolset_name_for_call",
    "toolset_result_is_error",
    "toolset_skipped_result",
    "toolset_tool_use_block",
]

"""Contract tests for Anthropic ``computer_toolset_20260801`` members.

Producer: the real Anthropic SDK stream parser (``AnthropicModelIO``).
Consumers: the host ``computer`` tool, the canonical compiler, the replay
semantic check and the closed Messages input contract.
"""

from __future__ import annotations

import copy
import importlib
import json

import anthropic
import pytest

from unchain.context.compiler import _native_tool_call_messages
from unchain.context.coordinator import (
    ContextCompileCoordinatorError,
    _validate_semantic_tool_call_group,
)
from unchain.kernel.provider_replay import ProviderReplayFrameError
from unchain.kernel.types import ToolCall
from unchain.providers import AnthropicModelIO
from unchain.kernel.anthropic_toolsets import (
    COMPUTER_TOOLSET_TYPE,
    TOOLSET_SKIPPED_TEXT,
    AnthropicToolsetError,
    tool_call_from_toolset_block,
    toolset_tool_use_block,
)
from unchain.providers.context_assembler import _rehydrate, _segments_for
from unchain.providers.message_contract import (
    ProviderMessageContractError,
    validate_anthropic_messages,
)
from unchain.runtime import build_runtime_loop
from unchain.tools import Toolkit
from unchain.tools.messages import AnthropicMessageBuilder
from unchain.tools.tool import Tool


httpx = importlib.import_module(next(
    base.__module__.split(".")[0]
    for base in anthropic.DefaultHttpxClient.__mro__
    if base.__name__ == "Client"
    and base.__module__.split(".")[0] in {"httpx", "httpx2"}
))

_TOOLSET_SPEC = {"type": COMPUTER_TOOLSET_TYPE, "configs": {"zoom": {"enabled": False}}}


def _sse(events: list[dict]) -> bytes:
    return b"".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode("utf-8")
        for event in events
    )


def _message_start(message_id: str) -> dict:
    return {
        "type": "message_start",
        "message": {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 9, "output_tokens": 0},
        },
    }


def _toolset_turn(members: list[tuple[str, str, dict]]) -> bytes:
    events = [_message_start("msg_toolset")]
    for index, (call_id, member, member_input) in enumerate(members):
        events.extend([
            {
                "type": "content_block_start",
                "index": index,
                "content_block": {
                    "type": "tool_use",
                    "id": call_id,
                    "name": member,
                    "toolset_name": "computer",
                    "input": {},
                },
            },
            {
                "type": "content_block_delta",
                "index": index,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": json.dumps(member_input),
                },
            },
            {"type": "content_block_stop", "index": index},
        ])
    events.extend([
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 12},
        },
        {"type": "message_stop"},
    ])
    return _sse(events)


def _final_text_turn() -> bytes:
    return _sse([
        _message_start("msg_done"),
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 1},
        },
        {"type": "message_stop"},
    ])


def _client_factory(responses: list[bytes], observed: list[dict]):
    bodies = list(responses)

    def handler(request):
        body = json.loads(request.content)
        body["__beta_header__"] = request.headers.get("anthropic-beta")
        observed.append(body)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=bodies.pop(0),
        )

    def factory(**kwargs):
        return anthropic.Anthropic(
            **kwargs,
            http_client=anthropic.DefaultHttpxClient(transport=httpx.MockTransport(handler)),
        )

    return factory


def _computer_toolkit(calls: list[dict], *, fail_on: str | None = None) -> Toolkit:
    def computer(**arguments):
        calls.append(copy.deepcopy(arguments))
        if arguments.get("action") == fail_on:
            return {"ok": False, "result": f"{fail_on} failed"}
        if arguments.get("action") == "screenshot":
            return {
                "ok": True,
                "content_blocks": [
                    {"type": "text", "text": "screenshot 4x2"},
                    {"type": "image", "media_type": "image/png", "data_b64": "aGVsbG8="},
                ],
            }
        return {"ok": True, "result": "OK"}

    toolkit = Toolkit()
    toolkit.register(
        Tool(
            name="computer",
            description="Control the computer.",
            func=computer,
            parameters=[],
            provider_native_specs={"anthropic": copy.deepcopy(_TOOLSET_SPEC)},
        )
    )
    return toolkit


def _run(members, *, fail_on=None):
    observed: list[dict] = []
    calls: list[dict] = []
    model_io = AnthropicModelIO(
        model="claude-opus-5-5",
        api_key="fixture",
        client_factory=_client_factory([_toolset_turn(members), _final_text_turn()], observed),
    )
    loop = build_runtime_loop(model_io=model_io)
    result = loop.run(
        [{"role": "user", "content": "click it"}],
        provider="anthropic",
        model="claude-opus-5-5",
        toolkit=_computer_toolkit(calls, fail_on=fail_on),
        max_iterations=3,
    )
    return result, observed, calls


def test_members_fold_into_computer_calls_and_replay_with_exact_wire_shape():
    result, observed, calls = _run([
        ("toolu_click", "left_click", {"coordinate": [3, 1], "text": "shift"}),
        ("toolu_shot", "screenshot", {}),
    ])

    assert result.status == "completed"
    assert calls == [
        {"action": "left_click", "coordinate": [3, 1], "text": "shift", "toolset_name": "computer"},
        {"action": "screenshot", "toolset_name": "computer"},
    ]
    first_tools = observed[0]["tools"]
    assert first_tools == [{**_TOOLSET_SPEC, "cache_control": {"type": "ephemeral"}}]
    # The tool set needs no beta header (computer-use-2025-11-24 is legacy).
    assert observed[0]["__beta_header__"] is None

    assistant, results = observed[1]["messages"][-2:]
    tool_uses = [block for block in assistant["content"] if block["type"] == "tool_use"]
    # Exact key sets: the toolset member form, never a folded ``computer`` call.
    assert [set(block) for block in tool_uses] == [
        {"type", "id", "name", "toolset_name", "input"},
        {"type", "id", "name", "toolset_name", "input"},
    ]
    assert [(b["name"], b["toolset_name"], b["input"]) for b in tool_uses] == [
        ("left_click", "computer", {"coordinate": [3, 1], "text": "shift"}),
        ("screenshot", "computer", {}),
    ]
    tool_results = [block for block in results["content"] if block["type"] == "tool_result"]
    assert [set(block) - {"cache_control"} for block in tool_results] == [
        {"type", "tool_use_id", "toolset_name", "content"},
        {"type", "tool_use_id", "toolset_name", "content"},
    ]
    assert [block["toolset_name"] for block in tool_results] == ["computer", "computer"]
    assert tool_results[1]["content"][1]["type"] == "image"
    validate_anthropic_messages(observed[1]["messages"])
    assert observed[1]["__beta_header__"] is None


def test_failed_member_stops_the_turn_and_answers_skipped_members():
    result, observed, calls = _run(
        [
            ("toolu_a", "left_click", {"coordinate": [1, 1]}),
            ("toolu_b", "type", {"text": "secret"}),
            ("toolu_c", "key", {"text": "Return"}),
        ],
        fail_on="left_click",
    )

    assert result.status == "completed"
    # Only the failed member reached the host; the rest never executed.
    assert [call["action"] for call in calls] == ["left_click"]
    tool_results = [
        block
        for block in observed[1]["messages"][-1]["content"]
        if block["type"] == "tool_result"
    ]
    assert [block["tool_use_id"] for block in tool_results] == ["toolu_a", "toolu_b", "toolu_c"]
    assert all(block["is_error"] is True for block in tool_results)
    assert all(block["toolset_name"] == "computer" for block in tool_results)
    assert tool_results[1]["content"] == [{"type": "text", "text": TOOLSET_SKIPPED_TEXT}]
    assert tool_results[2]["content"] == [{"type": "text", "text": TOOLSET_SKIPPED_TEXT}]


def test_ordinary_tool_failure_does_not_skip_other_tools():
    builder = AnthropicMessageBuilder()
    message = builder.build_tool_result_messages(
        tool_call=ToolCall(call_id="t1", name="demo", arguments={"action": "x"}),
        tool_result={"ok": False},
    )
    block = message[0]["content"][0]
    assert "toolset_name" not in block and "is_error" not in block


def test_fold_and_project_are_exact_inverses():
    block = {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "scroll",
        "toolset_name": "computer",
        "input": {"coordinate": [5, 6], "scroll_direction": "down", "scroll_amount": 3},
    }
    call = tool_call_from_toolset_block(block)
    assert call.name == "computer"
    assert call.arguments == {
        "action": "scroll",
        "coordinate": [5, 6],
        "scroll_direction": "down",
        "scroll_amount": 3,
        "toolset_name": "computer",
    }
    assert toolset_tool_use_block(
        call_id=call.call_id, name=call.name, arguments=call.arguments
    ) == block
    # A plain call never projects into tool-set form.
    assert toolset_tool_use_block(
        call_id="t", name="computer", arguments={"action": "screenshot"}
    ) is None
    assert toolset_tool_use_block(
        call_id="t", name="other", arguments={"action": "x", "toolset_name": "computer"}
    ) is None


@pytest.mark.parametrize(
    "mutation",
    [
        {"toolset_name": "browser"},
        {"input": {"action": "left_click"}},
        {"input": {"toolset_name": "computer"}},
        {"input": []},
        {"name": ""},
    ],
)
def test_fold_rejects_unknown_or_ambiguous_members(mutation):
    block = {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "left_click",
        "toolset_name": "computer",
        "input": {},
    }
    block.update(mutation)
    with pytest.raises(AnthropicToolsetError):
        tool_call_from_toolset_block(block)


def test_closed_contract_admits_only_registered_toolset_names():
    good = [
        {"role": "assistant", "content": [{
            "type": "tool_use", "id": "t1", "name": "screenshot",
            "toolset_name": "computer", "input": {},
        }]},
        {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "t1",
            "toolset_name": "computer", "content": "OK",
        }]},
    ]
    validate_anthropic_messages(good)
    for index in (0, 1):
        bad = copy.deepcopy(good)
        bad[index]["content"][0]["toolset_name"] = "browser"
        with pytest.raises(ProviderMessageContractError, match="unsupported toolset_name"):
            validate_anthropic_messages(bad)
    unknown = copy.deepcopy(good)
    unknown[0]["content"][0]["toolset"] = "computer"
    with pytest.raises(ProviderMessageContractError, match="unknown fields: toolset"):
        validate_anthropic_messages(unknown)


def test_canonical_compiler_matches_the_native_replay_frame():
    members = [
        {"type": "tool_use", "id": "toolu_1", "name": "left_click",
         "toolset_name": "computer", "input": {"coordinate": [1, 2]}},
        {"type": "tool_use", "id": "toolu_2", "name": "screenshot",
         "toolset_name": "computer", "input": {}},
    ]
    thinking = {"type": "thinking", "thinking": "plan", "signature": "sig"}
    items = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [thinking, *members]},
    ]
    calls = [tool_call_from_toolset_block(block) for block in members]
    canonical = [{"role": "user", "content": "go"}]
    canonical.extend(
        _native_tool_call_messages("anthropic", [({}, call) for call in calls])
    )
    assert canonical[1]["content"] == members
    results = {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": block["id"],
         "toolset_name": "computer", "content": "OK"}
        for block in members
    ]}
    canonical.append(results)

    rebuilt = _rehydrate(
        "anthropic", canonical, _segments_for("anthropic.messages.v1", items)
    )

    assert rebuilt[1]["content"] == [thinking, *members]
    assert rebuilt[-1] == results


def test_replay_semantic_check_compares_folded_calls():
    members = [
        {"type": "tool_use", "id": "toolu_1", "name": "type",
         "toolset_name": "computer", "input": {"text": "hi"}},
    ]
    expected = [(
        "toolu_1",
        "computer",
        {"action": "type", "text": "hi", "toolset_name": "computer"},
    )]
    _validate_semantic_tool_call_group(
        provider="anthropic",
        assistant_messages=[{"role": "assistant", "content": members}],
        expected_calls=expected,
    )
    drifted = copy.deepcopy(members)
    drifted[0]["input"]["text"] = "changed"
    with pytest.raises(ContextCompileCoordinatorError):
        _validate_semantic_tool_call_group(
            provider="anthropic",
            assistant_messages=[{"role": "assistant", "content": drifted}],
            expected_calls=expected,
        )
    unknown = copy.deepcopy(members)
    unknown[0]["toolset_name"] = "browser"
    with pytest.raises(ContextCompileCoordinatorError):
        _validate_semantic_tool_call_group(
            provider="anthropic",
            assistant_messages=[{"role": "assistant", "content": unknown}],
            expected_calls=expected,
        )


def test_unregistered_toolset_from_stream_fails_before_any_tool_runs():
    observed: list[dict] = []
    calls: list[dict] = []
    turn = _toolset_turn([("toolu_x", "navigate", {"url": "https://example.com"})])
    turn = turn.replace(b'"toolset_name": "computer"', b'"toolset_name": "browser"')
    model_io = AnthropicModelIO(
        model="claude-opus-5-5",
        api_key="fixture",
        client_factory=_client_factory([turn], observed),
    )
    loop = build_runtime_loop(model_io=model_io)
    with pytest.raises(ProviderReplayFrameError, match="unsupported toolset"):
        loop.run(
            [{"role": "user", "content": "go"}],
            provider="anthropic",
            model="claude-opus-5-5",
            toolkit=_computer_toolkit(calls),
            max_iterations=2,
        )
    assert calls == []
    assert len(observed) == 1

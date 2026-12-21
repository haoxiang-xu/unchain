"""#272 SEQ-272-01: a tool-set member batch across a cold approval resume.

Turn 1 returns two ``computer`` members. The first needs approval, so the run
suspends. A fresh runtime (cold restart over the same durable stores) denies
it. The second member must then be skipped without a new approval or any
execution, and the continuation request must carry the exact native member
history rebuilt from the durable journal.

An approved member can also fail during execution. Result redaction and
managed output projection must preserve the stop decision across that resume.
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.context_v2.test_context_provider_turn_cross_provider import _runtime
from unchain.context.runtime import ContextToolPreparationPolicyResult
from unchain.context.tool_executor import DurableToolCompletionDraft
from unchain.memory import InMemorySessionStore, KernelMemoryRuntime
from unchain.providers import AnthropicModelIO
from unchain.kernel.anthropic_toolsets import TOOLSET_SKIPPED_TEXT
from unchain.providers.message_contract import validate_anthropic_messages
from unchain.runtime import build_runtime_loop
from unchain.tools import Toolkit
from unchain.tools.tool import Tool

_MEMBERS = [
    ("toolu_click", "left_click", {"coordinate": [4, 5]}),
    ("toolu_type", "type", {"text": "after click"}),
]


def _member_events():
    events = [SimpleNamespace(
        type="message_start", message=SimpleNamespace(usage={"input_tokens": 3, "output_tokens": 0}),
    )]
    for index, (call_id, name, member_input) in enumerate(_MEMBERS):
        events += [
            SimpleNamespace(
                type="content_block_start",
                index=index,
                content_block=SimpleNamespace(
                    type="tool_use", id=call_id, name=name,
                    toolset_name="computer", input={},
                ),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=index,
                delta=SimpleNamespace(type="input_json_delta", partial_json=json.dumps(member_input)),
            ),
            SimpleNamespace(type="content_block_stop", index=index),
        ]
    events.append(SimpleNamespace(type="message_delta", usage={"input_tokens": 3, "output_tokens": 2}))
    return events


def _text_events():
    return [
        SimpleNamespace(type="message_start", message=SimpleNamespace(usage={"input_tokens": 3, "output_tokens": 0})),
        SimpleNamespace(type="content_block_start", index=0, content_block=SimpleNamespace(type="text", text="")),
        SimpleNamespace(type="content_block_delta", index=0, delta=SimpleNamespace(type="text_delta", text="stopped")),
        SimpleNamespace(type="content_block_stop", index=0),
        SimpleNamespace(type="message_delta", usage={"input_tokens": 3, "output_tokens": 1}),
    ]


class _Stream:
    def __init__(self, events):
        self._events = list(events)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self._events)


def _model_io(send_calls):
    class _Messages:
        def stream(self, **kwargs):
            send_calls.append(copy.deepcopy(kwargs))
            return _Stream(_member_events() if len(send_calls) == 1 else _text_events())

    class _Client:
        messages = _Messages()

    model_io = AnthropicModelIO(
        model="claude-opus-5-5",
        api_key="test-key",
        client_factory=lambda **_kwargs: _Client(),
        default_payloads={},
        model_capabilities={},
    )
    model_io.fetch_turn = lambda request: (_ for _ in ()).throw(AssertionError("legacy path"))
    return model_io


def _toolkit(invocations):
    def computer(**arguments):
        invocations.append(copy.deepcopy(arguments))
        return {"ok": True, "result": "OK"}

    toolkit = Toolkit()
    toolkit.register(Tool(
        name="computer",
        description="Control the computer.",
        func=computer,
        parameters=[],
        requires_confirmation=True,
        provider_native_specs={"anthropic": {"type": "computer_toolset_20260801"}},
    ))
    return toolkit


def _loop(tmp_path, send_calls, session_store):
    runtime = _runtime(tmp_path)
    loop = build_runtime_loop(
        harnesses=list(runtime.build_harnesses()),
        model_io=_model_io(send_calls),
        memory_runtime=KernelMemoryRuntime.from_config(store=session_store),
        semantic_context_owner=runtime.owner_id,
    )
    return loop, runtime


def test_cold_denial_skips_remaining_members_and_replays_native_history(tmp_path):
    send_calls: list[dict] = []
    invocations: list[dict] = []
    session_store = InMemorySessionStore()

    first_loop, first_runtime = _loop(tmp_path, send_calls, session_store)
    suspended = first_loop.run(
        messages=[{"role": "user", "content": "click then type"}],
        callback=first_runtime.compose_event_callback(None),
        session_id="toolset-cold",
        provider="anthropic",
        model="claude-opus-5-5",
        toolkit=_toolkit(invocations),
        run_id="attempt-toolset-cold",
        max_iterations=3,
    )
    assert suspended.status == "awaiting_interaction"
    assert len(send_calls) == 1
    assert send_calls[0]["tools"][0]["type"] == "computer_toolset_20260801"

    resumed_loop, resumed_runtime = _loop(tmp_path, send_calls, session_store)
    resumed = resumed_loop.resume_interaction(
        session_id="toolset-cold",
        response={"approved": False, "reason": "not now"},
        callback=resumed_runtime.compose_event_callback(None),
        toolkit=_toolkit(invocations),
    )

    # The denied member never ran, and the skipped member needed no second
    # approval: the run continued straight to the provider.
    assert resumed.status == "completed", resumed.status
    assert invocations == []
    assert len(send_calls) == 2

    messages = send_calls[1]["messages"]
    validate_anthropic_messages(messages)
    assistant = next(
        m for m in messages
        if m["role"] == "assistant" and isinstance(m["content"], list)
        and any(b.get("type") == "tool_use" for b in m["content"])
    )
    uses = [b for b in assistant["content"] if b["type"] == "tool_use"]
    assert uses == [
        {"type": "tool_use", "id": call_id, "name": name,
         "toolset_name": "computer", "input": member_input}
        for call_id, name, member_input in _MEMBERS
    ]
    results = [
        b for m in messages if m["role"] == "user" and isinstance(m["content"], list)
        for b in m["content"] if b.get("type") == "tool_result"
    ]
    assert [b["tool_use_id"] for b in results] == ["toolu_click", "toolu_type"]
    assert all(b["toolset_name"] == "computer" and b["is_error"] is True for b in results)
    assert results[1]["content"] == [{"type": "text", "text": TOOLSET_SKIPPED_TEXT}]


@pytest.mark.parametrize("managed_output", [False, True])
def test_approved_member_failure_stops_batch_after_completion_hook(tmp_path, managed_output):
    send_calls: list[dict] = []
    invocations: list[str] = []
    prepared_members: list[str] = []
    completed_members: list[str] = []
    session_store = InMemorySessionStore()

    def computer(
        action: str, coordinate: list[int] | None = None, text: str = ""
    ) -> dict:
        invocations.append(action)
        return {"ok": False, "result": "local input unavailable"}

    def before_tool_call(*, tool_call, **_kwargs):
        prepared_members.append(tool_call.call_id)
        return ContextToolPreparationPolicyResult(arguments=tool_call.arguments)

    def after_tool_call(*, request, raw_draft, **_kwargs):
        completed_members.append(request.call_id)
        return DurableToolCompletionDraft(
            result={"result": "diagnostic recorded"},
            should_observe=raw_draft.should_observe,
        )

    def build_loop():
        runtime = replace(
            _runtime(tmp_path),
            tool_output_management_active=managed_output,
            tool_preparation_policy=before_tool_call,
            tool_completion_policy=after_tool_call,
        )
        loop = build_runtime_loop(
            harnesses=list(runtime.build_harnesses()),
            model_io=_model_io(send_calls),
            memory_runtime=KernelMemoryRuntime.from_config(store=session_store),
            semantic_context_owner=runtime.owner_id,
        )
        return loop, runtime

    toolkit = Toolkit()
    toolkit.register(Tool.from_callable(
        computer,
        description="Test the computer protocol without a desktop.",
        parameters=[
            {"name": "action", "type_": "string", "required": True},
            {"name": "coordinate", "type_": "array", "items": {"type": "integer"}},
            {"name": "text", "type_": "string"},
        ],
        requires_confirmation=True,
        provider_native_specs={"anthropic": {"type": "computer_toolset_20260801"}},
    ))

    first_loop, first_runtime = build_loop()
    suspended = first_loop.run(
        messages=[{"role": "user", "content": "click then type"}],
        callback=first_runtime.compose_event_callback(None),
        session_id="toolset-hook",
        provider="anthropic",
        model="claude-opus-5-5",
        toolkit=toolkit,
        run_id="attempt-toolset-hook",
        max_iterations=3,
    )
    assert suspended.status == "awaiting_interaction"
    assert invocations == []

    resumed_loop, resumed_runtime = build_loop()
    resumed = resumed_loop.resume_interaction(
        session_id="toolset-hook",
        response={"approved": True},
        callback=resumed_runtime.compose_event_callback(None),
        toolkit=toolkit,
    )

    assert resumed.status == "completed", resumed.status
    assert invocations == ["left_click"]
    assert set(prepared_members) == {"toolu_click"}
    assert completed_members == ["toolu_click"]
    assert len(send_calls) == 2
    messages = send_calls[1]["messages"]
    validate_anthropic_messages(messages)
    results = [
        block
        for message in messages
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "tool_result"
    ]
    assert [block["tool_use_id"] for block in results] == ["toolu_click", "toolu_type"]
    assert all(block["toolset_name"] == "computer" and block["is_error"] is True for block in results)
    assert "diagnostic recorded" in results[0]["content"][0]["text"]
    assert "local input unavailable" not in results[0]["content"][0]["text"]
    assert results[1]["content"] == [{"type": "text", "text": TOOLSET_SKIPPED_TEXT}]

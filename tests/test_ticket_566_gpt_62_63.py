"""#566: GPT-6.2 Astra/Sol and GPT-6.3 Astra catalog, wire and replay contract.

OpenAI documents 1,050,000 context and 128,000 output tokens for all three
models, text and image input through the Responses API, and rejects
``reasoning.effort: none`` on GPT-6.2. GPT-6.3 Astra also accepts audio and
video (via ``video_read``) and a beta persistent-reasoning mode; neither is
admitted by this catalog entry. GPT-6.2 and later drop reasoning items after a
prefix edit, so replay must keep earlier input unchanged.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import httpx
import pytest
from openai import OpenAI

# Import context before prepared_request_factory to complete its package imports.
import unchain.context.tool_catalog  # noqa: F401
from unchain.agent import Agent, MemoryModule, ToolsModule
from unchain.memory import JsonFileSessionStore, MemoryManager
from unchain.providers import ModelTurnRequest, OpenAIModelIO
from unchain.providers.prepared_request_factory import (
    resolve_prepared_provider_request_payload,
)
from unchain.runtime.payloads import load_default_payloads, load_model_capabilities
from unchain.tools import Toolkit
from tests.test_provider_replay import (
    _openai_factory,
    _openai_previous_response_fallback_factory,
)
import tests.test_ticket_387_replay as ticket_387


MODELS = ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra")
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
ALLOWED_PAYLOAD_KEYS = [
    "instructions",
    "max_output_tokens",
    "truncation",
    "store",
    "include",
    "reasoning",
    "tool_choice",
]
WIRE_KEYS = {
    "model", "input", "instructions", "max_output_tokens", "truncation",
    "store", "include", "reasoning", "stream", "tools",
}


@pytest.mark.parametrize("model", MODELS)
def test_models_have_exact_capability_and_default_records(model):
    assert load_model_capabilities()[model] == {
        "provider": "openai",
        "max_context_window_tokens": 1_050_000,
        "max_output_tokens": 128_000,
        "supports_tools": True,
        "supports_response_format": True,
        "supports_previous_response_id": True,
        "supports_reasoning": True,
        "reasoning_efforts": EFFORTS,
        "default_reasoning_effort": "medium",
        "input_modalities": ["text", "image"],
        "input_source_types": {"image": ["url", "base64"]},
        "allowed_payload_keys": ALLOWED_PAYLOAD_KEYS,
    }
    assert load_default_payloads()[model] == {
        "instructions": "",
        "max_output_tokens": 128_000,
        "truncation": "auto",
        "store": False,
        "include": [],
        "reasoning": {"effort": "medium"},
    }


@pytest.mark.parametrize("model", MODELS)
def test_unadmitted_efforts_modalities_and_persistent_reasoning_are_not_declared(model):
    capabilities = load_model_capabilities()[model]
    # GPT-6.2 rejects `none`; `minimal` is undocumented for all three.
    assert not {"none", "minimal"} & set(capabilities["reasoning_efforts"])
    # GPT-6.3 audio/video are separate product decisions, not admitted here.
    assert not {"audio", "video", "file", "pdf"} & set(capabilities["input_modalities"])
    assert set(capabilities["input_source_types"]) == {"image"}
    # Persistent reasoning needs `background`, a hosted `clock` tool and
    # `reasoning.experimental`; no catalog surface may advertise or admit it.
    assert not {"background", "tools", "conversation", "previous_response_id"} & set(
        capabilities["allowed_payload_keys"]
    )
    serialized = json.dumps(
        [capabilities, load_default_payloads()[model]], sort_keys=True
    )
    for marker in ("persistent", "experimental", "deadline", "clock", "video_read"):
        assert marker not in serialized


def _model_io(model, client_factory=lambda **_kwargs: None):
    return OpenAIModelIO(
        model=model,
        api_key="test-key",
        client_factory=client_factory,
        default_payloads=load_default_payloads(),
        model_capabilities=load_model_capabilities(),
    )


@pytest.mark.parametrize("model,effort", [(m, e) for m in MODELS for e in EFFORTS])
def test_declared_efforts_prepare_exact_payload_without_sampling_or_background(model, effort):
    prepared = resolve_prepared_provider_request_payload(
        model_io=_model_io(model),
        request=ModelTurnRequest(
            messages=[{"role": "user", "content": "hello"}],
            payload={
                "reasoning": {"effort": effort},
                "temperature": 0.1,
                "top_p": 0.2,
                "top_logprobs": 3,
                "background": True,
                "unknown_setting": {"should": "drop"},
            },
        ),
    )

    expected = {
        "instructions": "",
        "max_output_tokens": 128_000,
        "truncation": "auto",
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "reasoning": {"effort": effort},
    }
    assert prepared["request_model"] == model
    assert prepared["effective_payload"] == expected
    assert set(prepared["effective_payload"]) == set(expected)


@pytest.mark.parametrize("model,effort", [(m, e) for m in MODELS for e in EFFORTS])
def test_pinned_openai_sdk_serializes_each_declared_effort(model, effort):
    observed = []

    def handle(request):
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        assert body == {
            "model": model, "input": "hello", "max_output_tokens": 64,
            "reasoning": {"effort": effort}, "stream": False,
        }
        observed.append(body)
        return httpx.Response(
            200, json={"id": "resp-serialized", "object": "response", "output": []}
        )

    transport = httpx.MockTransport(handle)
    with OpenAI(api_key="fixture", http_client=httpx.Client(transport=transport)) as client:
        client.responses.create(model=model, input="hello", max_output_tokens=64,
                                reasoning={"effort": effort}, stream=False)
    assert len(observed) == 1


def _assert_prefix_kept(previous, current):
    """GPT-6.2+ drops reasoning when earlier input changes; replay must append."""
    assert current[: len(previous)] == previous


@pytest.mark.parametrize("model", MODELS)
def test_cold_resume_replays_reasoning_in_an_unchanged_prefix(tmp_path, model):
    effects, wires = [], []

    def demo_tool(x: int):
        effects.append(x)
        return x + 1

    def agent(outputs):
        make_client = _openai_factory(outputs, wires)

        def factory(**settings):
            client = make_client(**settings)
            send = client.responses.create

            def strict_send(**wire):
                assert set(wire) == WIRE_KEYS
                assert wire["model"] == model
                assert wire["reasoning"] == {"effort": "medium"}
                assert wire["max_output_tokens"] == 128_000
                assert wire["store"] is False
                assert wire["include"] == ["reasoning.encrypted_content"]
                return send(**wire)

            client.responses.create = strict_send
            return client

        memory = MemoryManager(store=JsonFileSessionStore(tmp_path))
        return Agent(
            name="ticket-566-cold-replay", provider="openai", model=model,
            modules=(ToolsModule(tools=(demo_tool,)), MemoryModule(memory=memory)),
            model_io_factory=lambda spec, context: OpenAIModelIO(
                model=model, api_key="fixture", client_factory=factory
            ),
        ), memory

    first, memory = agent([ticket_387._outputs("openai", "tool")])
    stopped = first.run(
        "call a tool", session_id="s566", max_iterations=1,
        payload={"temperature": 0.2, "top_p": 0.5, "background": True, "unknown": True},
    )
    assert stopped.status == "max_iterations"
    assert effects == [2]
    assert memory.store.load("s566")["execution_checkpoint"]["replay_frame"]["complete"] is True

    resumed, new_memory = agent([
        ticket_387._outputs("openai", "tool", "call-2"),
        ticket_387._outputs("openai", "done"),
        ticket_387._outputs("openai", "second answer"),
    ])
    completed = resumed.run("continue", session_id="s566", max_iterations=3)
    assert completed.status == "completed"
    assert effects == [2, 2]
    assert "cipher-call-1" in json.dumps(wires[1]["input"])
    assert "execution_checkpoint" not in new_memory.store.load("s566")

    followup = resumed.run("second normal message", session_id="s566", max_iterations=2)
    assert followup.status == "completed"
    assert effects == [2, 2]
    assert len(wires) == 4
    # Across the checkpoint, the cold resume and each tool hop of one run,
    # earlier input items (including encrypted reasoning) are never rewritten.
    _assert_prefix_kept(wires[0]["input"], wires[1]["input"])
    _assert_prefix_kept(wires[1]["input"], wires[2]["input"])
    assert [item.get("type") for item in wires[2]["input"]].count("reasoning") == 2
    # A new user message replays the completed history as a semantic projection
    # (identified #566 limitation, identical for every OpenAI catalog model):
    # earlier-turn reasoning items are not resent, so GPT-6.2+ treats it as a
    # prefix edit. No turn content may be lost or reordered.
    followup_input = wires[3]["input"]
    assert [
        (item.get("role"), item.get("type"), item.get("call_id"))
        for item in followup_input[1:]
    ] == [
        ("user", None, None),
        (None, "function_call", "call-1"),
        (None, "function_call_output", "call-1"),
        ("user", None, None),
        (None, "function_call", "call-2"),
        (None, "function_call_output", "call-2"),
        ("assistant", None, None),
        ("user", None, None),
    ]
    assert followup_input[-1]["content"] == "second normal message"


@pytest.mark.parametrize("model", MODELS)
def test_checkpoint_survives_interpreter_restart(tmp_path, model):
    for phase in (0, 1):
        subprocess.run([
            sys.executable, "-c",
            "import sys; from tests.test_ticket_387_replay import _process_phase; "
            "_process_phase(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]))",
            str(tmp_path), "openai", model, str(phase),
        ], cwd=Path(__file__).resolve().parents[1], env=dict(os.environ),
            check=True, capture_output=True, text=True)


@pytest.mark.parametrize("model", MODELS)
def test_catalog_identity_and_defaults_reach_verified_durable_wire(model):
    ticket_387.test_catalog_identity_and_defaults_reach_verified_durable_wire(
        "openai", model, "medium"
    )


@pytest.mark.parametrize("model", MODELS)
def test_previous_response_failure_falls_back_to_full_replay_with_reasoning(model):
    captured, events = [], []
    delta = {"type": "function_call_output", "call_id": "call_1", "output": '{"value":2}'}
    full_fallback = [
        {"role": "user", "content": "call the tool"},
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque", "summary": []},
        {"type": "function_call", "id": "fc_1", "call_id": "call_1",
         "name": "demo_tool", "arguments": "{}"},
        delta,
    ]
    turn = _model_io(
        model, _openai_previous_response_fallback_factory(captured)
    ).fetch_turn(ModelTurnRequest(
        messages=[delta], previous_response_id="missing_response",
        fallback_messages=copy.deepcopy(full_fallback),
        callback=events.append, toolkit=Toolkit(),
    ))

    assert len(captured) == 2
    assert captured[0]["model"] == captured[1]["model"] == model
    assert captured[0]["previous_response_id"] == "missing_response"
    assert "previous_response_id" not in captured[1]
    # The fallback is the complete, unedited local history with reasoning.
    assert captured[1]["input"] == full_fallback
    assert captured[1]["reasoning"] == {"effort": "medium"}
    assert captured[1]["include"] == ["reasoning.encrypted_content"]
    assert any(event["type"] == "previous_response_id_fallback" for event in events)
    assert turn.provider_replay_frame["complete"] is True
    assert turn.provider_replay_frame["items"][:4] == full_fallback

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.context_v2.test_context_runtime_factory import (
    _Journal,
    _bundle,
    _context,
    _current_input,
)
from tests.context_v2.test_subagent_production_handoff import (
    _DurableInputInspectingChild,
    _handoff_runtime,
)
from unchain.agent import Agent
from unchain.agent.modules import ContextModule, ContextShadowModule
from unchain.context.factory import DurableContextRuntimeFactory
from unchain.context.runtime import ContextRuntime
from unchain.context.task_state_runtime import TaskStateContextRuntime
from unchain.durability import is_durable_persistence_failure
from unchain.execution import ExecutionCancelledError, ExecutionRuntime
from unchain.kernel.types import ToolCall
from unchain.memory import InMemorySessionStore
from unchain.subagents.executor import SubagentExecutor
from unchain.subagents.completion import SubagentHandoffContractError
from unchain.subagents.plugin import SubagentToolPlugin
from unchain.subagents.types import SubagentPolicy, SubagentResult, SubagentState


def _durable_invocation(runtime_type):
    execution_id = "lifecycle-execution"
    journal = _Journal(execution_id)
    bundles = {}

    def build(attempt):
        bundle = _bundle(attempt, journal=journal)
        bundles[(attempt.generation.execution_id, attempt.attempt_id)] = bundle
        return bundle

    def current_input(context, attempt):
        assert attempt.attempt_id == "parent-run", "child input was not prepared"
        return _current_input(context, attempt)

    runtime = _handoff_runtime(
        runtime_type,
        owner_id="lifecycle-context",
        execution_factory=DurableContextRuntimeFactory(
            bundle_builder=build,
            generation_resolver=lambda _context, _execution: "lifecycle-generation",
            current_input_resolver=current_input,
        ),
    )
    parent = _context(
        session_id=execution_id,
        run_id="parent-run",
        current_input=None,
    )
    runtime.build_harnesses()[0].build_delta(parent)
    parent_bundle = bundles[(execution_id, "parent-run")]
    parent_bundle.durable_event_sink(
        {
            "type": "tool_call",
            "run_id": "parent-run",
            "iteration": 0,
            "tool_name": "delegate_to_subagent",
            "call_id": "lifecycle-call",
            "arguments": {"target": "researcher", "task": "exact durable task"},
            "source_provider": "openai",
        }
    )
    plugin = SubagentToolPlugin(
        parent_agent=Agent(
            name="parent",
            provider="openai",
            modules=(ContextModule(runtime=runtime),),
        ),
        templates=(),
        policy=SubagentPolicy(),
        executor=SubagentExecutor(),
    )
    child = _DurableInputInspectingChild(runtime, bundles, execution_id)
    kwargs = {
        "agent": child,
        "mode": "delegate",
        "child_id": child.name,
        "lineage": ["parent", child.name],
        "template_name": None,
        "session_id": f"{execution_id}:{child.name}",
        "parent_context_v2_execution_id": execution_id,
        "memory_namespace": "",
        "input_messages": "exact durable task",
        "max_iterations": 2,
        "child_run_id": plugin._build_child_run_id(
            session_id=execution_id,
            child_id=child.name,
            parent_run_id="parent-run",
            call_id="lifecycle-call",
        ),
        "completion_sink": runtime.prepare_subagent_completion_sink(
            parent,
            call_id="lifecycle-call",
        ),
    }
    return runtime, parent, plugin, child, kwargs, journal


def _prepare(kwargs):
    return kwargs["completion_sink"].prepare_input(
        **{
            name: kwargs[name]
            for name in (
                "child_run_id", "child_id", "mode", "lineage",
                "template_name", "input_messages",
            )
        }
    )


@pytest.mark.parametrize("runtime_type", [ContextRuntime, TaskStateContextRuntime])
def test_prepared_unstarted_child_can_retry_without_duplicate_input(runtime_type):
    runtime, _parent, plugin, child, kwargs, journal = _durable_invocation(runtime_type)
    first = _prepare(kwargs)
    event_count = len(journal.events)

    assert _prepare(kwargs) == first
    assert len(journal.events) == event_count
    assert child.calls == 0
    assert runtime.prepared_subagent_input(kwargs["child_run_id"]) == first.prepared

    result = plugin._run_child(**kwargs)

    assert result.status == "completed"
    assert child.calls == 1
    assert plugin._run_child(**kwargs) == result
    assert child.calls == 1


@pytest.mark.parametrize("runtime_type", [ContextRuntime, TaskStateContextRuntime])
def test_started_child_without_completion_cannot_be_reexecuted(runtime_type):
    runtime, _parent, plugin, child, kwargs, _journal = _durable_invocation(runtime_type)
    prepared = _prepare(kwargs)
    child_bundle = runtime.bind_prepared_subagent_input(prepared.prepared.child_run_id)
    child_bundle.durable_event_sink(
        {"type": "run_started", "run_id": kwargs["child_run_id"], "iteration": 0}
    )

    with pytest.raises(RuntimeError, match="already started") as caught:
        plugin._run_child(**kwargs)

    assert is_durable_persistence_failure(caught.value)
    assert child.calls == 0


@pytest.mark.parametrize("runtime_type", [ContextRuntime, TaskStateContextRuntime])
def test_cancelled_completed_child_replay_rechecks_live_guard(runtime_type):
    _runtime, _parent, plugin, child, kwargs, journal = _durable_invocation(runtime_type)
    plugin._run_child(**kwargs)
    event_count = len(journal.events)
    execution = ExecutionRuntime(InMemorySessionStore())
    guard = execution.acquire("lifecycle-execution", "parent-owner")
    execution.request_cancel("lifecycle-execution", "parent-owner", reason="user_stop")
    try:
        with pytest.raises(ExecutionCancelledError):
            plugin._run_child(**{**kwargs, "execution_guard": guard})
    finally:
        guard.release()

    assert child.calls == 1
    assert len(journal.events) == event_count


@pytest.mark.parametrize("runtime_type", [ContextRuntime, TaskStateContextRuntime])
def test_completed_child_replay_rejects_changed_parent_execution(runtime_type):
    _runtime, _parent, plugin, child, kwargs, journal = _durable_invocation(runtime_type)
    plugin._run_child(**kwargs)
    event_count = len(journal.events)

    with pytest.raises(RuntimeError):
        plugin._run_child(
            **{**kwargs, "parent_context_v2_execution_id": "different-execution"}
        )

    assert child.calls == 1
    assert len(journal.events) == event_count


@pytest.mark.parametrize("runtime_type", [ContextRuntime, TaskStateContextRuntime])
@pytest.mark.parametrize("changed_field", ["child_run_id", "child_id", "mode", "lineage", "template_name", "call_id", "parent_attempt", "input_messages"])
def test_durable_child_rejects_preparation_for_different_invocation(
    runtime_type, changed_field,
):
    _runtime, _parent, plugin, child, kwargs, _journal = _durable_invocation(runtime_type)
    preparation = _prepare(kwargs)
    changes = {
        "child_run_id": "different-child-run",
        "child_id": "different-child",
        "mode": "worker",
        "lineage": ("other-parent", child.name),
        "template_name": "different-template",
        "call_id": "different-call",
        "parent_attempt": replace(preparation.prepared.parent_attempt, attempt_id="other-parent"),
        "input_messages": ({"role": "user", "content": "different task"},),
    }
    prepared_changes = {changed_field: changes[changed_field]}
    if changed_field == "child_id":
        prepared_changes["lineage"] = ("parent", "different-child")
    invalid = replace(preparation, prepared=replace(preparation.prepared, **prepared_changes))
    sink = SimpleNamespace(
        parent_attempt=kwargs["completion_sink"].parent_attempt,
        call_id=kwargs["completion_sink"].call_id,
        prepare_input=lambda **_kwargs: invalid,
        record=kwargs["completion_sink"].record,
    )

    with pytest.raises(SubagentHandoffContractError) as caught:
        plugin._run_child(**{**kwargs, "completion_sink": sink})

    assert caught.value.phase == "preparation"
    assert caught.value.missing_capabilities == (
        "exact_task_input" if changed_field == "input_messages" else "exact_input_identity",
    )
    assert child.calls == 0


@pytest.mark.parametrize("runtime_type", [ContextRuntime, TaskStateContextRuntime])
@pytest.mark.parametrize("invalid_kind", ["untyped_preparation", "different_recovered_child"])
def test_durable_child_requires_typed_preparation_and_exact_recovered_child(
    runtime_type, invalid_kind,
):
    _runtime, _parent, plugin, child, kwargs, _journal = _durable_invocation(runtime_type)
    preparation = _prepare(kwargs)
    if invalid_kind == "untyped_preparation":
        invalid = SimpleNamespace(execution_id=preparation.execution_id, recovered_result=None)
    else:
        invalid = replace(
            preparation,
            recovered_result=SubagentResult(
                mode=kwargs["mode"], agent_name="different-child",
                template_name=kwargs["template_name"], status="completed",
                lineage=kwargs["lineage"],
            ),
        )
    sink = SimpleNamespace(
        parent_attempt=kwargs["completion_sink"].parent_attempt,
        call_id=kwargs["completion_sink"].call_id,
        prepare_input=lambda **_kwargs: invalid,
        record=kwargs["completion_sink"].record,
    )

    with pytest.raises(SubagentHandoffContractError) as caught:
        plugin._run_child(**{**kwargs, "completion_sink": sink})

    assert caught.value.phase == "preparation"
    assert child.calls == 0


@pytest.mark.parametrize("missing", ["prepare_input", "record", "sink", "harness", "provider"])
def test_factory_context_rejects_incomplete_completion_binding(monkeypatch, missing):
    runtime, parent, plugin, child, kwargs, _journal = _durable_invocation(ContextRuntime)
    sink = kwargs["completion_sink"]
    replacement = SimpleNamespace(
        parent_attempt=sink.parent_attempt, call_id=sink.call_id,
        prepare_input=sink.prepare_input, record=sink.record,
    )
    if missing in {"prepare_input", "record"}:
        setattr(replacement, missing, None)
    if missing == "sink":
        replacement = None
    monkeypatch.setattr(
        ContextModule,
        "prepare_subagent_completion_sink",
        None if missing == "provider" else lambda *_args, **_kwargs: replacement,
    )
    context = SimpleNamespace(harness_context=None if missing == "harness" else parent)

    with pytest.raises(SubagentHandoffContractError) as caught:
        plugin._subagent_completion_sink(
            context,
            ToolCall(call_id="lifecycle-call", name="delegate_to_subagent", arguments={}),
            child,
        )

    details = caught.value.to_dict()
    assert set(details) == {
        "code", "phase", "missing_capabilities", "provider_type", "sink_type",
    }
    assert details["code"] == "subagent_handoff_contract_invalid"
    assert details["phase"]
    assert details["missing_capabilities"]
    assert "exact durable task" not in str(details)
    assert child.calls == 0


def test_disabled_shadow_keeps_legacy_no_completion_sink():
    runtime, parent, plugin, child, _kwargs, _journal = _durable_invocation(ContextRuntime)
    plugin.parent_agent = Agent(
        name="parent", provider="openai",
        modules=(ContextShadowModule(runtime=runtime, enabled=False),),
    )

    assert plugin._subagent_completion_sink(
        SimpleNamespace(harness_context=parent),
        ToolCall(call_id="legacy-call", name="delegate_to_subagent", arguments={}),
        child,
    ) is None


def _route_child_ids(route, *, call_id, parent_run_id):
    plugin = SubagentToolPlugin(
        parent_agent=Agent(name="parent", provider="openai"),
        templates=(),
        policy=SubagentPolicy(
            allow_dynamic_delegate=True,
            allow_dynamic_workers=True,
            handoff_requires_template=False,
        ),
        executor=SubagentExecutor(),
    )
    captured = []
    plugin._build_subagent = lambda **kwargs: (
        SimpleNamespace(name=kwargs["child_id"]), "ephemeral", None,
    )

    def run_child(**kwargs):
        captured.append((kwargs["child_id"], kwargs["child_run_id"]))
        return SubagentResult(
            mode=kwargs["mode"], agent_name=kwargs["child_id"],
            template_name=None, status="completed", output="done",
            lineage=kwargs["lineage"],
        )

    plugin._run_child = run_child
    context = SimpleNamespace(
        state=SimpleNamespace(subagent_state=SubagentState()),
        session_id="route-session", run_id=parent_run_id, memory_namespace="",
        iteration=1, event={}, callback=None, loop=None, execution_guard=None,
        latest_messages=lambda: [{"role": "user", "content": "work"}],
    )
    arguments = {"target": "researcher", "task": "work", "reason": "work"}
    if route == "_worker_batch":
        arguments["tasks"] = [{"task": "first"}, {"task": "second"}]
    if route == "_send_agent_message":
        spawned = plugin._spawn_agent_thread(
            tool_call=ToolCall(call_id="spawn-thread", name="spawn_agent_thread", arguments=arguments),
            context=context,
        )
        context.state.subagent_state = spawned.state_updates["subagent_state"]
        thread_id = spawned.tool_result["thread_id"]
        arguments = {"recipient": thread_id, "content": "follow up"}
        captured.clear()
    getattr(plugin, route)(
        tool_call=ToolCall(call_id=call_id, name=route.removeprefix("_"), arguments=arguments),
        context=context,
    )
    assert captured, "route must reach the actual child invocation boundary"
    return sorted(captured)


@pytest.mark.parametrize(
    "route",
    ["_delegate", "_handoff", "_worker_batch", "_spawn_agent_thread", "_send_agent_message", "_return_handoff_to_subagent"],
)
def test_every_child_route_binds_invocation_to_parent_run_and_call(route):
    first = _route_child_ids(route, call_id="first-call", parent_run_id="parent-run")
    same = _route_child_ids(route, call_id="first-call", parent_run_id="parent-run")
    second = _route_child_ids(route, call_id="second-call", parent_run_id="parent-run")
    other_parent = _route_child_ids(route, call_id="first-call", parent_run_id="other-parent-run")

    assert first == same
    assert [child for child, _run in first] == [child for child, _run in second]
    all_ids = [run for invocation in (first, second, other_parent) for _child, run in invocation]
    assert len(all_ids) == len(set(all_ids))


def _lifecycle_tool_context(parent):
    return SimpleNamespace(
        state=parent.state, harness_context=parent,
        session_id="lifecycle-execution", run_id="parent-run", memory_namespace="",
        iteration=0, event={}, callback=None, loop=None, execution_guard=None,
        latest_messages=lambda: [{"role": "user", "content": "exact durable task"}],
    )


@pytest.mark.parametrize("runtime_type", [ContextRuntime, TaskStateContextRuntime])
@pytest.mark.parametrize("cached_binding", ["earlier_call", "earlier_parent"])
def test_cached_completion_sink_is_rejected_before_preparing_current_child(
    monkeypatch, runtime_type, cached_binding,
):
    _runtime, parent, plugin, child, kwargs, journal = _durable_invocation(runtime_type)
    bound = kwargs["completion_sink"]
    prepare_calls = []

    def prepare_input(**arguments):
        prepare_calls.append(arguments)
        return bound.prepare_input(**arguments)

    cached = SimpleNamespace(
        parent_attempt=(
            replace(bound.parent_attempt, attempt_id="earlier-parent")
            if cached_binding == "earlier_parent" else bound.parent_attempt
        ),
        call_id="earlier-call" if cached_binding == "earlier_call" else bound.call_id,
        prepare_input=prepare_input, record=bound.record,
    )
    monkeypatch.setattr(
        ContextModule, "prepare_subagent_completion_sink",
        lambda *_args, **_kwargs: cached,
    )
    monkeypatch.setattr(plugin, "_build_subagent", lambda **_kwargs: (child, "ephemeral", None))
    event_count = len(journal.events)

    outcome = plugin.execute(
        tool_call=ToolCall(
            call_id="lifecycle-call", name="delegate_to_subagent",
            arguments={"target": "researcher", "task": "exact durable task"},
        ),
        context=_lifecycle_tool_context(parent),
    )

    diagnostic = outcome.tool_result["contract_error"]
    assert diagnostic["code"] == "subagent_handoff_contract_invalid"
    assert diagnostic["phase"] == "admission"
    assert diagnostic["missing_capabilities"] == ["current_tool_intent"]
    assert prepare_calls == []
    assert child.calls == 0
    assert len(journal.events) == event_count


def test_mixed_worker_batch_admits_child_only_context_before_any_sibling_executes(monkeypatch):
    runtime, parent, plugin, _child, _kwargs, _journal = _durable_invocation(ContextRuntime)
    plugin.parent_agent = Agent(name="parent", provider="openai")
    plugin.policy = SubagentPolicy(allow_dynamic_workers=True)
    effects = []
    entered_executor = []

    def build_child(**arguments):
        modules = (ContextModule(runtime=runtime),) if arguments["target"] == "durable" else ()

        def run(*_args, **_kwargs):
            effects.append(arguments["target"])
            raise AssertionError("invalid batch allowed a sibling child to execute")

        return SimpleNamespace(
            name=arguments["child_id"], spec=SimpleNamespace(modules=modules), run=run,
        ), "ephemeral", None

    original_execute = SubagentExecutor.execute_batch

    def execute_batch(self, **arguments):
        entered_executor.append(True)
        return original_execute(self, **arguments)

    monkeypatch.setattr(plugin, "_build_subagent", build_child)
    monkeypatch.setattr(SubagentExecutor, "execute_batch", execute_batch)

    outcome = plugin.execute(
        tool_call=ToolCall(
            call_id="mixed-batch", name="spawn_worker_batch",
            arguments={"tasks": [
                {"target": "ordinary", "task": "first worker"},
                {"target": "durable", "task": "second worker"},
            ]},
        ),
        context=_lifecycle_tool_context(parent),
    )

    assert outcome.tool_result["contract_error"]["missing_capabilities"] == ["completion_provider"]
    assert entered_executor == []
    assert effects == []


def test_worker_invalid_preparation_preserves_original_structured_error_and_stops_pending_sibling(
    monkeypatch,
):
    import unchain.subagents.plugin as plugin_module

    runtime, parent, plugin, _child, _kwargs, _journal = _durable_invocation(ContextRuntime)
    plugin.policy = SubagentPolicy(allow_dynamic_workers=True)
    plugin.executor = SubagentExecutor(max_parallel_workers=1)
    tasks = [
        {"target": "researcher", "task": "invalid first worker"},
        {"target": "researcher", "task": "pending second worker"},
    ]
    runtime.persist_event({
        "type": "tool_call", "run_id": "parent-run", "iteration": 1,
        "tool_name": "spawn_worker_batch", "call_id": "invalid-worker-call",
        "arguments": {"tasks": tasks}, "source_provider": "openai",
    })
    prepared_children = []
    child_effects = []
    validation_errors = []
    propagated_errors = []
    batch_failures = []
    original_resolve = ContextModule.prepare_subagent_completion_sink

    def invalid_provider(self, harness_context, *, call_id):
        bound = original_resolve(self, harness_context, call_id=call_id)

        def prepare_input(**arguments):
            prepared_children.append(arguments["child_id"])
            produced = bound.prepare_input(**arguments)
            # The durable producer runs, but its provider violates the exact
            # return-type contract. No child may consume this result.
            return SimpleNamespace(
                prepared=produced.prepared, execution_id=produced.execution_id,
                recovered_result=produced.recovered_result,
            )

        return SimpleNamespace(
            parent_attempt=bound.parent_attempt, call_id=bound.call_id,
            prepare_input=prepare_input, record=bound.record,
        )

    def build_child(**arguments):
        def run(*_args, **_kwargs):
            child_effects.append(arguments["child_id"])
            raise AssertionError("invalid preparation reached a child")

        return SimpleNamespace(name=arguments["child_id"], run=run), "ephemeral", None

    original_validate = plugin_module.validate_input_preparation

    def validate_input_preparation(*args, **kwargs):
        try:
            return original_validate(*args, **kwargs)
        except SubagentHandoffContractError as error:
            validation_errors.append(error)
            raise

    original_execute = SubagentExecutor.execute_batch

    def execute_batch(self, **arguments):
        batch_failures.append(arguments["failure_event"])
        try:
            return original_execute(self, **arguments)
        except SubagentHandoffContractError as error:
            propagated_errors.append(error)
            raise

    monkeypatch.setattr(ContextModule, "prepare_subagent_completion_sink", invalid_provider)
    monkeypatch.setattr(plugin, "_build_subagent", build_child)
    monkeypatch.setattr(plugin_module, "validate_input_preparation", validate_input_preparation)
    monkeypatch.setattr(SubagentExecutor, "execute_batch", execute_batch)

    outcome = plugin.execute(
        tool_call=ToolCall(
            call_id="invalid-worker-call", name="spawn_worker_batch",
            arguments={"tasks": tasks},
        ),
        context=_lifecycle_tool_context(parent),
    )

    assert len(validation_errors) == len(propagated_errors) == 1
    error = validation_errors[0]
    assert propagated_errors[0] is error
    assert outcome.tool_result == {
        "tool": "spawn_worker_batch", "error": str(error),
        "contract_error": error.to_dict(),
    }
    assert error.code == "subagent_handoff_contract_invalid"
    assert error.phase == "preparation"
    assert error.missing_capabilities == ("typed_input_preparation",)
    assert prepared_children == ["parent.researcher.1"]
    assert child_effects == []
    assert len(batch_failures) == 1 and batch_failures[0].is_set()


def test_worker_executor_preserves_durable_failure_priority_over_contract_failure():
    import threading
    from unchain.durability import mark_durable_persistence_failure

    contract = SubagentHandoffContractError(
        phase="preparation", missing_capabilities=("typed_input_preparation",),
    )
    durable = mark_durable_persistence_failure(RuntimeError("synthetic durable failure"))
    rendezvous = threading.Barrier(2)
    failure_event = threading.Event()
    entered = []

    def run_item(index, _item):
        entered.append(index)
        assert index < 2, "pending sibling executed after a contract failure"
        rendezvous.wait(timeout=2)
        if index == 0:
            raise contract
        assert failure_event.wait(timeout=2)
        raise durable

    with pytest.raises(RuntimeError) as caught:
        SubagentExecutor(max_parallel_workers=2).execute_batch(
            items=[{}, {}, {}], run_item=run_item, failure_event=failure_event,
        )

    assert caught.value is durable
    assert is_durable_persistence_failure(caught.value)
    assert sorted(entered) == [0, 1]

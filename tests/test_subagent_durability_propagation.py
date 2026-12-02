"""Conformance for the Context and durability capabilities carried to children."""

from types import SimpleNamespace

import pytest

from unchain.agent.modules import DurabilityModule
from unchain.agent.modules.propagation import ChildModuleRequest, resolve_child_modules
from unchain.context.factory import DurableContextRuntimeFactory
from unchain.context.runtime import ContextRuntime, ContextSubagentCompletionSink
from unchain.context.task_state_runtime import (
    TaskStateContextRuntime,
    TaskStateContextSubagentCompletionSink,
)
from unchain.memory import InMemorySessionStore, KernelMemoryRuntime
from unchain.subagents.completion import durable_handoff_required


def _module():
    return DurabilityModule(
        runtime=KernelMemoryRuntime.from_config(store=InMemorySessionStore()),
    )


def _resolve(parent, children=(), disabled=frozenset()):
    return resolve_child_modules(
        parent_modules=(parent,), child_modules=children,
        request=ChildModuleRequest(
            parent_agent_name="parent", child_agent_name="child",
            disabled_module_keys=disabled,
        ),
    )


def test_ephemeral_children_keep_the_exact_durability_runtime():
    parent = _module()

    assert _resolve(parent, disabled=frozenset({"memory"})) == (parent,)
    assert _resolve(parent)[0].runtime is parent.runtime
    assert _resolve(parent, (DurabilityModule(runtime=parent.runtime),))[0].runtime is parent.runtime


def test_different_child_durability_is_rejected_before_running():
    with pytest.raises(ValueError, match="exact parent durability runtime"):
        _resolve(_module(), (_module(),))


def test_duplicate_durability_is_rejected_instead_of_selecting_one():
    parent = _module()
    with pytest.raises(ValueError, match="duplicate module key"):
        _resolve(parent, (parent, parent))


def test_explicit_durability_disable_remains_distinct_from_memory_disable():
    assert _resolve(_module(), disabled=frozenset({"durability"})) == ()


def test_bootstrap_module_holding_context_runtime_is_not_a_completion_provider():
    # Production mounts a task-state bootstrap module beside ContextModule.
    # Merely holding the same runtime does not make it another provider.
    def unexpected_bind(_attempt):
        raise AssertionError("classification must not construct a bundle")

    runtime = ContextRuntime.from_factory(
        owner_id="factory-context",
        execution_factory=DurableContextRuntimeFactory(
            bundle_builder=unexpected_bind,
            generation_resolver=lambda _context, _execution: "generation",
            current_input_resolver=lambda _context, _attempt: None,
        ),
    )
    bootstrap = SimpleNamespace(runtime=runtime, name="pinned_task_state_bootstrap")

    assert durable_handoff_required((bootstrap,)) is False


def test_official_context_runtime_matrix_uses_one_complete_lifecycle():
    pending = [ContextRuntime]
    official = set()
    while pending:
        runtime_type = pending.pop()
        if runtime_type in official or not runtime_type.__module__.startswith("unchain."):
            continue
        official.add(runtime_type)
        pending.extend(runtime_type.__subclasses__())

    # Adding an official subtype requires updating its behavioral matrix too.
    assert official == {ContextRuntime, TaskStateContextRuntime}
    for runtime_type in official:
        assert runtime_type.prepare_subagent_completion_sink is ContextRuntime.prepare_subagent_completion_sink
    assert TaskStateContextSubagentCompletionSink is ContextSubagentCompletionSink
    assert callable(ContextSubagentCompletionSink.prepare_input)
    assert callable(ContextSubagentCompletionSink.record)

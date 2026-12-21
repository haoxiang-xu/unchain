"""The complete durable child-input/completion boundary.

Legacy recording-only observers are deliberately separate from this protocol.
Official factory-backed Context modules must provide the whole lifecycle before
a child can execute; individual capabilities are not optional fallbacks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ..context.subagent_input import SubagentInputPreparation
    from ..journal import AttemptRef
    from .types import SubagentResult


@runtime_checkable
class DurableSubagentCompletionSink(Protocol):
    parent_attempt: AttemptRef
    call_id: str

    def prepare_input(
        self, *, child_run_id: str, child_id: str, mode: str,
        lineage: list[str], template_name: str | None,
        input_messages: str | list[dict[str, Any]],
    ) -> SubagentInputPreparation:
        """Prepare the exact child input before dispatch or recovery."""

    def record(self, *, child_run_id: str, result: SubagentResult) -> Any:
        """Persist the completion bound to the prepared child invocation."""


class SubagentHandoffContractError(RuntimeError):
    """A required child lifecycle capability is absent or incompatible."""

    code = "subagent_handoff_contract_invalid"

    def __init__(
        self, *, phase: str, missing_capabilities: tuple[str, ...],
        provider: Any = None, sink: Any = None,
    ) -> None:
        self.phase = phase
        self.missing_capabilities = tuple(missing_capabilities)
        self.provider_type = type(provider).__name__ if provider is not None else ""
        self.sink_type = type(sink).__name__ if sink is not None else ""
        super().__init__(
            f"{self.code}: phase={phase}; "
            f"missing={','.join(self.missing_capabilities)}; "
            f"provider={self.provider_type}; sink={self.sink_type}"
        )

    def to_dict(self) -> dict[str, Any]:
        # No prompt, task text, exception text or provider credentials.
        return {
            "code": self.code,
            "phase": self.phase,
            "missing_capabilities": list(self.missing_capabilities),
            "provider_type": self.provider_type,
            "sink_type": self.sink_type,
        }


def durable_handoff_required(modules) -> bool:
    from ..context.runtime import ContextRuntime

    return any(
        bool(getattr(module, "subagent_completion_provider_enabled", True))
        and (
            getattr(module, "propagation_key", None) == "context"
            or hasattr(module, "prepare_subagent_completion_sink")
        )
        and isinstance(getattr(module, "runtime", None), ContextRuntime)
        and module.runtime.execution_factory is not None
        for module in modules
    )


def validate_completion_sink(
    sink, *, required: bool, provider=None, expected_call_id: str | None = None,
    expected_parent_attempt_id: str | None = None,
    expected_execution_id: str | None = None,
):
    if sink is None:
        if required:
            raise SubagentHandoffContractError(
                phase="admission", missing_capabilities=("completion_sink",),
                provider=provider,
            )
        return None
    methods = ("prepare_input", "record") if required else ("record",)
    missing = tuple(name for name in methods if not callable(getattr(sink, name, None)))
    if required:
        from ..journal import AttemptRef

        if not isinstance(getattr(sink, "parent_attempt", None), AttemptRef):
            missing += ("parent_attempt",)
        if not isinstance(getattr(sink, "call_id", None), str) or not sink.call_id.strip():
            missing += ("call_id",)
        if not missing and (
            (expected_call_id is not None and sink.call_id != expected_call_id)
            or (expected_parent_attempt_id is not None
                and sink.parent_attempt.attempt_id != expected_parent_attempt_id)
            or (expected_execution_id is not None
                and sink.parent_attempt.generation.execution_id != expected_execution_id)
        ):
            missing += ("current_tool_intent",)
    if missing:
        raise SubagentHandoffContractError(
            phase="admission", missing_capabilities=missing,
            provider=provider, sink=sink,
        )
    return sink


def validate_input_preparation(
    preparation, *, sink, child_run_id: str, child_id: str, mode: str,
    lineage: list[str], template_name: str | None,
    input_messages: str | list[dict[str, Any]], parent_runtime_context=None,
):
    from ..context.subagent_input import PreparedSubagentInput, SubagentInputPreparation
    from ..journal.models import _thaw_json
    from .types import SubagentResult

    def reject(capability: str):
        raise SubagentHandoffContractError(
            phase="preparation", missing_capabilities=(capability,), sink=sink,
        )

    if type(preparation) is not SubagentInputPreparation:
        reject("typed_input_preparation")
    prepared = preparation.prepared
    if type(prepared) is not PreparedSubagentInput:
        reject("typed_prepared_input")
    if (
        prepared.child_run_id != child_run_id
        or prepared.child_id != child_id
        or prepared.mode != mode
        or prepared.lineage != tuple(lineage)
        or prepared.template_name != template_name
        or prepared.parent_attempt != sink.parent_attempt
        or prepared.call_id != sink.call_id
    ):
        reject("exact_input_identity")
    expected_messages = (
        [{"role": "user", "content": input_messages}]
        if isinstance(input_messages, str) else input_messages
    )
    if _thaw_json(prepared.input_messages) != expected_messages:
        reject("exact_task_input")
    if parent_runtime_context is not None:
        identity = parent_runtime_context.identity
        if (
            prepared.execution_id != identity.execution_id
            or prepared.parent_attempt.attempt_id != identity.attempt_id
        ):
            reject("exact_parent_identity")
    recovered = preparation.recovered_result
    if recovered is not None and (
        type(recovered) is not SubagentResult
        or recovered.agent_name != child_id
        or recovered.mode != mode
        or recovered.lineage != list(lineage)
        or recovered.template_name != template_name
    ):
        reject("exact_recovered_completion")
    return preparation


def contract_error_details(error: Exception) -> dict[str, Any]:
    original = getattr(error, "original", error)
    return {"contract_error": original.to_dict()} if isinstance(original, SubagentHandoffContractError) else {}

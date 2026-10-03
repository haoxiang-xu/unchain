from unchain.runtime.runtime_protocol import runtime_protocol_manifest


def test_loaded_runtime_advertises_the_complete_skeleton_contract():
    manifest = runtime_protocol_manifest()
    protocol = next((p for p in manifest["protocols"] if p["id"] == "skeleton_execution"), None)
    assert protocol is not None
    assert set(protocol) == {"id", "major", "minor", "features"}
    assert (protocol["major"], protocol["minor"]) == (1, 0)
    assert set(protocol["features"]) == {
        "code_python_v1", "draft_diagnostics_v1", "durable_exclusive_dag_v2",
        "end_only_root_completion_v1", "explicit_bindings_v1", "hook_phase_receipts_v1",
        "kernel_profiles_v1", "legacy_conversion_v1", "non_llm_workflow_v1",
        "pinned_workflow_calls_v1", "skill_read_v1", "structured_output_v1",
        "subagent_graphs_v1", "tool_call_v1",
    }

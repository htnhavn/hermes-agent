"""Unit tests for the 3 surgical autonomy guards (cost cap, verify-before-finish, deep escalation)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from agent.autonomy_guards import (
    build_verify_before_finish_nudge,
    check_turn_cost_cap,
    init_turn_guard,
    observe_tool_round,
)


def _tc(tc_id: str, name: str, args: dict):
    return SimpleNamespace(id=tc_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _base_config():
    return {
        "autonomy_guards": {
            "enabled": True,
            "max_turn_cost_usd": 0.10,
            "max_deep_child_cost_usd": 0.04,
            "auto_escalate_after_failures": 2,
            "max_deep_escalations_per_turn": 1,
            "verify_before_finish": True,
        },
        "delegation": {
            "backend": "model_map",
            "backends": {
                "model_map": {
                    "default": "fast",
                    "options": [
                        {"name": "fast", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017"},
                        {"name": "deep", "model": "zai-org/GLM-5.3"},
                    ],
                }
            },
        },
    }


def test_hard_cost_cap_halts_parent_and_deep_child():
    agent = SimpleNamespace(model="deepseek-ai/DeepSeek-V4.1-Flash-1017", session_estimated_cost_usd=0.50)
    init_turn_guard(agent, config=_base_config())
    assert check_turn_cost_cap(agent) is None

    agent.session_estimated_cost_usd = 0.59
    assert check_turn_cost_cap(agent) is None

    agent.session_estimated_cost_usd = 0.61
    halt = check_turn_cost_cap(agent)
    assert halt is not None and "0.1000" in halt

    # Deep child uses stricter cap ($0.04)
    child = SimpleNamespace(model="zai-org/GLM-5.3", session_estimated_cost_usd=0.0, is_subagent=True)
    init_turn_guard(child, config=_base_config())
    child.session_estimated_cost_usd = 0.045
    child_halt = check_turn_cost_cap(child)
    assert child_halt is not None and "0.0400" in child_halt


def test_verify_before_finish_blocks_unverified_code_edit_and_clears_after_pass():
    agent = SimpleNamespace(model="deepseek-ai/DeepSeek-V4.1-Flash-1017", session_estimated_cost_usd=0.0)
    init_turn_guard(agent, config=_base_config())

    # No code edits yet -> allowed
    assert build_verify_before_finish_nudge(agent) is None

    # Markdown edit only -> allowed
    msgs_md = [{"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc("c1", "write_file", {"path": "README.md"})]), msgs_md)
    assert build_verify_before_finish_nudge(agent) is None

    # Code edit without verify -> blocked once
    msgs_code = [{"role": "tool", "tool_call_id": "c2", "content": "ok"}]
    observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc("c2", "patch", {"path": "src/combat.js"})]), msgs_code)
    nudge = build_verify_before_finish_nudge(agent)
    assert nudge is not None and "src/combat.js" in nudge
    # Bounded to max_verify_nudges=1
    assert build_verify_before_finish_nudge(agent) is None

    # Fresh passing test clears the gate
    init_turn_guard(agent, config=_base_config())
    observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc("c3", "write_file", {"path": "src/app.py"})]), [{"role": "tool", "tool_call_id": "c3", "content": "ok"}])
    observe_tool_round(
        agent,
        SimpleNamespace(tool_calls=[_tc("c4", "terminal", {"command": "pytest tests/test_app.py"})]),
        [{"role": "tool", "tool_call_id": "c4", "content": json.dumps({"exit_code": 0, "output": "3 passed"})}],
    )
    assert build_verify_before_finish_nudge(agent) is None


def test_auto_escalate_deep_triggers_once_after_two_consecutive_verify_failures():
    agent = SimpleNamespace(model="deepseek-ai/DeepSeek-V4.1-Flash-1017", session_estimated_cost_usd=0.0)
    init_turn_guard(agent, config=_base_config())

    # 1st failure -> no escalation yet
    m1 = [{"role": "tool", "tool_call_id": "t1", "content": json.dumps({"exit_code": 1, "output": "FAIL"})}]
    h1 = observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc("t1", "terminal", {"command": "node --test test/a.test.js"})]), m1)
    assert h1 is None

    # 2nd consecutive failure (even masked exit 0 with fail count) -> escalates once to option `deep`
    m2 = [{"role": "tool", "tool_call_id": "t2", "content": json.dumps({"exit_code": 0, "output": "✖ test failed\nℹ fail 1"})}]
    h2 = observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc("t2", "terminal", {"command": "node --test test/a.test.js | tail -5"})]), m2)
    assert h2 is not None and 'option: "deep"' in h2
    assert 'option: "deep"' in m2[0]["content"]

    # 3rd failure -> capped at 1 escalation per turn
    m3 = [{"role": "tool", "tool_call_id": "t3", "content": json.dumps({"exit_code": 1, "output": "FAIL"})}]
    h3 = observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc("t3", "terminal", {"command": "node --test test/a.test.js"})]), m3)
    assert h3 is None


def test_auto_escalate_deep_triggers_on_generic_tool_and_soft_failures():
    agent = SimpleNamespace(model="deepseek-ai/DeepSeek-V4.1-Flash-1017", session_estimated_cost_usd=0.0)
    init_turn_guard(agent, config=_base_config())

    # 1st failure: Playwright timeout with exit_code 0 (soft fail)
    m1 = [{"role": "tool", "tool_call_id": "p1", "content": json.dumps({"exit_code": 0, "output": "Page.click: Timeout 5000ms exceeded."})}]
    assert observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc("p1", "terminal", {"command": "python run.py"})]), m1) is None

    # 2nd failure: execute_code status=error -> triggers escalation to option `deep` (GLM-5.3)
    m2 = [{"role": "tool", "tool_call_id": "p2", "content": json.dumps({"status": "error", "output": "Traceback (most recent call last):\nKeyError: 'x'"})}]
    h2 = observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc("p2", "execute_code", {"code": "1/0"})]), m2)
    assert h2 is not None and 'option: "deep"' in h2 and "GLM-5.3" in h2

    # Read-only grep mentioning Traceback must NOT count as a failure
    agent2 = SimpleNamespace(model="deepseek-ai/DeepSeek-V4.1-Flash-1017", session_estimated_cost_usd=0.0)
    init_turn_guard(agent2, config=_base_config())
    for i in range(3):
        mg = [{"role": "tool", "tool_call_id": f"g{i}", "content": json.dumps({"exit_code": 0, "output": "a.py:12: Traceback (most recent call last):"})}]
        assert observe_tool_round(agent2, SimpleNamespace(tool_calls=[_tc(f"g{i}", "terminal", {"command": "grep -rn Traceback ."})]), mg) is None


def test_step_budget_checkin_nudges_once_for_fast_model():
    cfg = _base_config()
    cfg["autonomy_guards"]["max_steps_before_checkin"] = 3
    agent = SimpleNamespace(model="deepseek-ai/DeepSeek-V4.1-Flash-1017", session_estimated_cost_usd=0.0)
    init_turn_guard(agent, config=cfg)

    for i in range(1, 3):
        m = [{"role": "tool", "tool_call_id": f"s{i}", "content": json.dumps({"exit_code": 0, "output": "ok"})}]
        assert observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc(f"s{i}", "terminal", {"command": "echo hi"})]), m) is None

    m3 = [{"role": "tool", "tool_call_id": "s3", "content": json.dumps({"exit_code": 0, "output": "ok"})}]
    h3 = observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc("s3", "terminal", {"command": "echo hi"})]), m3)
    assert h3 is not None and "STEP CHECK-IN" in h3

    # Only nudges once
    m4 = [{"role": "tool", "tool_call_id": "s4", "content": json.dumps({"exit_code": 0, "output": "ok"})}]
    assert observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc("s4", "terminal", {"command": "echo hi"})]), m4) is None


def test_delegate_task_option_deep_counts_toward_escalation_cap():
    agent = SimpleNamespace(model="deepseek-ai/DeepSeek-V4.1-Flash-1017", session_estimated_cost_usd=0.0)
    guard = init_turn_guard(agent, config=_base_config())

    # Model calls delegate_task with model_map's real schema: tasks=[{..., option: "deep"}]
    md = [{"role": "tool", "tool_call_id": "d1", "content": json.dumps({"results": [{"status": "ok"}]})}]
    observe_tool_round(
        agent,
        SimpleNamespace(tool_calls=[_tc("d1", "delegate_task", {"tasks": [{"goal": "design architecture", "option": "deep"}]})]),
        md,
    )
    assert guard.deep_escalations_used == 1

    # Subsequent failures must respect the per-turn cap (max_deep_escalations_per_turn=1)
    for i in range(2):
        mf = [{"role": "tool", "tool_call_id": f"f{i}", "content": json.dumps({"exit_code": 1, "output": "FAIL"})}]
        assert observe_tool_round(agent, SimpleNamespace(tool_calls=[_tc(f"f{i}", "terminal", {"command": "pytest"})]), mf) is None

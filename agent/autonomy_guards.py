"""Lightweight per-turn autonomy & budget guards for the htnhavn/hermes-agent fork.

Three surgical runtime invariants kept in one isolated module so upstream merges stay clean:
  1. Hard per-turn USD cost ceiling (`max_turn_cost_usd` / `max_deep_child_cost_usd`).
  2. Anti-simulation verify-before-finish fallback when code was mutated without a fresh
     passing verification command (complements native `agent.verify_on_stop`).
  3. Bounded 1-shot escalation hint to route `deep` (e.g. GLM-5.3) after 2 consecutive
     verify/test failures when `delegation.backend == "model_map"` defines a `deep` route.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("agent.autonomy_guards")

_MUTATION_TOOLS = frozenset({"write_file", "patch", "apply_patch"})
_CODE_EXT_RE = re.compile(
    r"\.(?:js|cjs|mjs|ts|tsx|jsx|py|rs|go|java|kt|swift|c|cc|cpp|h|hpp|rb|php|sh|zsh|bash|json|toml|ya?ml|html?|css|scss|sql)$",
    re.IGNORECASE,
)
_VERIFY_CMD_RE = re.compile(
    r"\b(?:npm\s+(?:--?\S+\s+)*(?:test|run\s+(?:--?\S+\s+)*(?:test|verify|check|lint|build|typecheck))"
    r"|yarn\s+(?:test|lint|build)|pnpm\s+(?:test|lint|build)"
    r"|node\s+(?:--test|--check)"
    r"|pytest|python3?\s+-m\s+(?:pytest|unittest)"
    r"|cargo\s+(?:test|check|clippy|build)"
    r"|go\s+(?:test|vet|build)"
    r"|tsc\b|eslint\b|vitest\b|jest\b|mocha\b|rspec\b|make\s+(?:test|check))\b",
    re.IGNORECASE,
)
_MASKED_FAIL_RE = re.compile(
    r"(?:^\s*[✖✗]\s+|\bFAIL(?:ED)?\b|\bfail\s+[1-9]\d*\b|AssertionError|Traceback \(most recent call last\)|SyntaxError:)",
    re.MULTILINE,
)
_READ_ONLY_INSPECT_CMD_RE = re.compile(
    r"^\s*(?:grep|egrep|fgrep|rg|ag|git\s+(?:log|diff|show|status|grep)|cat|head|tail|sed\s+-n|awk|find|ls|wc)\b",
    re.IGNORECASE,
)
_TOOL_SOFT_FAIL_RE = re.compile(
    r"(?:Traceback \(most recent call last\):|Timeout\s+\d+ms\s+exceeded|Command timed out|\[Command interrupted\]|Edit approval denied|AssertionError|SyntaxError:)",
    re.IGNORECASE,
)
_FAILURE_TRACKED_TOOLS = frozenset({
    "terminal", "execute_code", "patch", "write_file", "apply_patch",
    "browser_exec", "browser_navigate", "browser_click", "browser_type",
})


@dataclass
class TurnAutonomyGuard:
    enabled: bool = True
    max_turn_cost_usd: float = 0.15
    max_deep_child_cost_usd: float = 0.06
    auto_escalate_after_failures: int = 2
    max_deep_escalations_per_turn: int = 1
    max_steps_before_checkin: int = 20
    verify_before_finish: bool = True
    max_verify_nudges: int = 1
    has_deep_route: bool = False

    start_cost_usd: float = 0.0
    step_index: int = 0
    last_code_edit_step: int = -1
    last_verify_pass_step: int = -1
    mutated_code_paths: list[str] = field(default_factory=list)
    consecutive_verify_failures: int = 0
    consecutive_tool_failures: int = 0
    deep_escalations_used: int = 0
    step_checkin_nudges_used: int = 0
    verify_nudges_used: int = 0
    cost_cap_hit: bool = False


def _load_guard_config(config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    if config is None:
        try:
            from hermes_cli.config import load_config_readonly

            config = load_config_readonly()
        except Exception:
            config = {}
    return config if isinstance(config, dict) else {}


def _has_model_map_deep_route(config: dict[str, Any]) -> bool:
    delg = config.get("delegation")
    if not isinstance(delg, dict) or delg.get("backend") != "model_map":
        return False
    backends = delg.get("backends")
    if not isinstance(backends, dict):
        return False
    mm = backends.get("model_map")
    if not isinstance(mm, dict):
        return False
    opts = mm.get("options")
    if not isinstance(opts, list):
        return False
    return any(isinstance(o, dict) and str(o.get("name") or "").strip().lower() == "deep" for o in opts)


def _is_deep_flagship_model(model_name: str) -> bool:
    low = str(model_name or "").lower()
    return any(tok in low for tok in ("glm-5", "claude-opus", "claude-sonnet", "gpt-5", "o3", "gemini-2.5-pro"))


def init_turn_guard(agent: Any, config: Optional[dict[str, Any]] = None) -> TurnAutonomyGuard:
    """Initialize per-turn guard state on ``agent`` at turn entry."""
    cfg = _load_guard_config(config)
    section = cfg.get("autonomy_guards") if isinstance(cfg.get("autonomy_guards"), dict) else {}

    enabled = bool(section.get("enabled", True))
    max_turn = float(section.get("max_turn_cost_usd", 0.15) or 0.0)
    max_deep = float(section.get("max_deep_child_cost_usd", 0.06) or 0.0)
    escalate_after = max(1, int(section.get("auto_escalate_after_failures", 2) or 2))
    max_esc = max(0, int(section.get("max_deep_escalations_per_turn", 1)))
    max_steps = max(0, int(section.get("max_steps_before_checkin", 20) if section.get("max_steps_before_checkin") is not None else 20))
    verify_finish = bool(section.get("verify_before_finish", True))

    start_cost = float(getattr(agent, "session_estimated_cost_usd", 0.0) or 0.0)
    guard = TurnAutonomyGuard(
        enabled=enabled,
        max_turn_cost_usd=max(0.0, max_turn),
        max_deep_child_cost_usd=max(0.0, max_deep),
        auto_escalate_after_failures=escalate_after,
        max_deep_escalations_per_turn=max_esc,
        max_steps_before_checkin=max_steps,
        verify_before_finish=verify_finish,
        has_deep_route=_has_model_map_deep_route(cfg),
        start_cost_usd=start_cost,
    )
    agent._autonomy_guard = guard
    return guard


def check_turn_cost_cap(agent: Any) -> Optional[str]:
    """Return a halt message if this turn's estimated USD spend hit its hard ceiling."""
    guard: Optional[TurnAutonomyGuard] = getattr(agent, "_autonomy_guard", None)
    if guard is None or not guard.enabled:
        return None
    is_child = bool(getattr(agent, "is_subagent", False) or getattr(agent, "_is_delegated_child", False))
    model = str(getattr(agent, "model", "") or "")
    limit = guard.max_deep_child_cost_usd if (is_child and _is_deep_flagship_model(model)) else guard.max_turn_cost_usd
    if limit <= 0:
        return None

    now_cost = float(getattr(agent, "session_estimated_cost_usd", 0.0) or 0.0)
    spent = max(0.0, now_cost - guard.start_cost_usd)
    if spent >= limit:
        guard.cost_cap_hit = True
        logger.warning(
            "Autonomy cost guard halted turn: spent=$%.4f >= limit=$%.4f (model=%s, child=%s)",
            spent, limit, model, is_child,
        )
        return (
            f"⛔ Đã dừng turn tự động vì chi phí ước tính chạm trần an toàn "
            f"(${spent:.4f} / ${limit:.4f}, model={model or 'active'}). "
            f"Hãy kiểm tra tiến độ hiện tại hoặc tăng `autonomy_guards.max_turn_cost_usd` trong ~/.hermes/config.yaml nếu muốn chạy tiếp."
        )
    return None


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _extract_terminal_exit_code(content: str) -> Optional[int]:
    if not content:
        return None
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict) and "exit_code" in parsed and parsed["exit_code"] is not None:
            return int(parsed["exit_code"])
    except Exception:
        pass
    m = re.search(r'"exit_code"\s*:\s*(-?\d+)|exit[_\s]code\s*[:=]\s*(-?\d+)', content, re.IGNORECASE)
    if m:
        val = m.group(1) or m.group(2)
        try:
            return int(val)
        except Exception:
            return None
    return None


def _is_code_path(raw_path: str) -> bool:
    p = str(raw_path or "").strip()
    if not p:
        return False
    return bool(_CODE_EXT_RE.search(Path(p).name))


def _is_generic_tool_failure(name: str, args: dict[str, Any], tcontent: str) -> bool:
    if name not in _FAILURE_TRACKED_TOOLS or not tcontent:
        return False
    parsed: Optional[dict[str, Any]] = None
    try:
        obj = json.loads(tcontent)
        if isinstance(obj, dict):
            parsed = obj
    except Exception:
        parsed = None

    if name == "terminal":
        cmd = str(args.get("command") or "")
        exit_code = _extract_terminal_exit_code(tcontent)
        if exit_code is not None and exit_code != 0:
            return True
        if not _READ_ONLY_INSPECT_CMD_RE.search(cmd) and _TOOL_SOFT_FAIL_RE.search(tcontent):
            return True
        return False

    if name == "execute_code":
        if parsed is not None:
            if str(parsed.get("status") or "").lower() == "error":
                return True
            if parsed.get("exit_code") not in (None, 0):
                return True
        return bool(_TOOL_SOFT_FAIL_RE.search(tcontent))

    if parsed is not None:
        if parsed.get("success") is False:
            return True
        err = parsed.get("error")
        if isinstance(err, str) and err.strip():
            return True
    return bool(_TOOL_SOFT_FAIL_RE.search(tcontent))


def observe_tool_round(agent: Any, assistant_message: Any, messages: list[dict[str, Any]]) -> Optional[str]:
    """Update mutation/verify/failure counters after a tool round.

    When consecutive verify/tool failures hit the threshold and route `deep` is configured,
    appends a concise 1-shot escalation hint onto the last tool result (preserving role
    alternation and KV-cache stability) and returns the injected hint string.
    """
    guard: Optional[TurnAutonomyGuard] = getattr(agent, "_autonomy_guard", None)
    if guard is None or not guard.enabled:
        return None

    tool_calls = getattr(assistant_message, "tool_calls", None) or []
    if not tool_calls:
        return None

    guard.step_index += 1
    # Map tool_call_id -> latest tool result message in this round
    results_by_id: dict[str, dict[str, Any]] = {}
    for msg in reversed(messages[-len(tool_calls) - 4:]):
        if isinstance(msg, dict) and msg.get("role") == "tool" and msg.get("tool_call_id"):
            results_by_id.setdefault(str(msg["tool_call_id"]), msg)

    last_tool_msg: Optional[dict[str, Any]] = None
    saw_verify_fail = False
    saw_verify_pass = False
    saw_any_tool_fail = False
    saw_any_tracked_tool = False

    for tc in tool_calls:
        fn = getattr(tc, "function", None)
        name = str(getattr(fn, "name", "") or "")
        args = _parse_args(getattr(fn, "arguments", None))
        tc_id = str(getattr(tc, "id", "") or "")
        tmsg = results_by_id.get(tc_id)
        if tmsg is not None:
            last_tool_msg = tmsg
        tcontent = str(tmsg.get("content", "") if isinstance(tmsg, dict) else "")

        if name in _FAILURE_TRACKED_TOOLS:
            saw_any_tracked_tool = True
            if _is_generic_tool_failure(name, args, tcontent):
                saw_any_tool_fail = True

        if name in _MUTATION_TOOLS:
            target = str(args.get("path") or args.get("file_path") or "")
            if not target or _is_code_path(target):
                guard.last_code_edit_step = guard.step_index
                if target and target not in guard.mutated_code_paths:
                    guard.mutated_code_paths.append(target)

        elif name == "delegate_task":
            tasks = args.get("tasks") if isinstance(args.get("tasks"), list) else []
            used_deep = any(
                isinstance(item, dict)
                and str(item.get("option") or item.get("route") or "").strip().lower() == "deep"
                for item in tasks
            )
            if not used_deep:
                top_opt = str(args.get("option") or args.get("route") or args.get("model_route") or "").strip().lower()
                used_deep = top_opt == "deep"
            if used_deep:
                guard.deep_escalations_used += 1

        elif name == "terminal":
            cmd = str(args.get("command") or "")
            if _VERIFY_CMD_RE.search(cmd):
                exit_code = _extract_terminal_exit_code(tcontent)
                masked_fail = (exit_code in (0, None)) and bool(_MASKED_FAIL_RE.search(tcontent))
                if (exit_code is not None and exit_code != 0) or masked_fail:
                    saw_verify_fail = True
                else:
                    saw_verify_pass = True

    if saw_verify_pass and not saw_verify_fail:
        guard.last_verify_pass_step = guard.step_index
        guard.consecutive_verify_failures = 0
    elif saw_verify_fail:
        guard.consecutive_verify_failures += 1

    if saw_any_tool_fail or saw_verify_fail:
        guard.consecutive_tool_failures += 1
    elif saw_any_tracked_tool:
        guard.consecutive_tool_failures = 0

    is_child = bool(getattr(agent, "is_subagent", False) or getattr(agent, "_is_delegated_child", False))
    is_flagship = _is_deep_flagship_model(str(getattr(agent, "model", "") or ""))
    failure_streak = max(guard.consecutive_verify_failures, guard.consecutive_tool_failures)

    # Mod 3: Auto-escalate to route `deep` (GLM-5.3) after N consecutive verify OR tool failures
    if (
        not is_child
        and not is_flagship
        and guard.has_deep_route
        and failure_streak >= guard.auto_escalate_after_failures
        and guard.deep_escalations_used < guard.max_deep_escalations_per_turn
    ):
        guard.deep_escalations_used += 1
        kind = "Verification/tests" if guard.consecutive_verify_failures >= guard.auto_escalate_after_failures else "Tool execution"
        hint = (
            "\n\n[AUTONOMY GUARD — SENIOR ESCALATION]\n"
            f"{kind} failed {failure_streak} times consecutively. "
            "Stop blind retries: call `delegate_task` ONCE with `tasks: [{goal, context, option: \"deep\"}]` (GLM-5.3) for a concise "
            "1-shot root-cause diagnosis & fix plan (pass the exact failing output and touched file paths), "
            "then apply the fix yourself and re-verify. If blocked by missing user input/access, stop and ask the user."
        )
        if isinstance(last_tool_msg, dict) and isinstance(last_tool_msg.get("content"), str):
            last_tool_msg["content"] = last_tool_msg["content"] + hint
        logger.info("Autonomy guard issued 1-shot `deep` escalation hint (kind=%s, failures=%d)", kind, failure_streak)
        return hint

    # Mod 4: Step-budget check-in so a fast worker cannot spin 40+ tool rounds blindly
    if (
        not is_child
        and not is_flagship
        and guard.max_steps_before_checkin > 0
        and guard.step_index >= guard.max_steps_before_checkin
        and guard.step_checkin_nudges_used == 0
    ):
        guard.step_checkin_nudges_used += 1
        extra = (
            " or call `delegate_task` ONCE with `tasks: [{goal, context, option: \"deep\"}]` (GLM-5.3) for a concise unblock plan"
            if guard.has_deep_route and guard.deep_escalations_used < guard.max_deep_escalations_per_turn
            else ""
        )
        hint = (
            "\n\n[AUTONOMY GUARD — STEP CHECK-IN]\n"
            f"You have run {guard.step_index} tool rounds in this single turn. "
            "Pause and check against the user's original request: do NOT keep writing one-off scripts or looping. "
            f"Either wrap up and verify the real deliverable now, stop and ask the user 1 concrete question{extra}."
        )
        if isinstance(last_tool_msg, dict) and isinstance(last_tool_msg.get("content"), str):
            last_tool_msg["content"] = last_tool_msg["content"] + hint
        logger.info("Autonomy guard issued step check-in hint (step=%d)", guard.step_index)
        return hint

    return None


def build_verify_before_finish_nudge(agent: Any) -> Optional[str]:
    """Mod 2: Block simulated progress when code was edited after the last passing verify."""
    guard: Optional[TurnAutonomyGuard] = getattr(agent, "_autonomy_guard", None)
    if guard is None or not guard.enabled or not guard.verify_before_finish:
        return None
    if guard.cost_cap_hit or guard.verify_nudges_used >= guard.max_verify_nudges:
        return None
    if guard.last_code_edit_step <= guard.last_verify_pass_step:
        return None

    guard.verify_nudges_used += 1
    files_preview = ", ".join(guard.mutated_code_paths[:6]) or "edited code files"
    return (
        f"[AUTONOMY GUARD — VERIFY BEFORE FINISH] You modified code ({files_preview}) "
        "without a passing verification command after your last edit. Run a targeted syntax/test "
        "command in `terminal` now and report only the real observed output before concluding."
    )

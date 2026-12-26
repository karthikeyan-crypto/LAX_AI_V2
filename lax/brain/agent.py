"""Bounded Multi-Step Agent Orchestrator for LAX (Plan-Validate-Execute-Verify-Recover).

Implements the 15-phase hybrid agent lifecycle (bounded to `max_steps` tool calls per user request, default 5 in `config.toml`):
1. Receive the user's request.
2. Understand the intended goal (blocking negative commands and hypothetical questions).
3. Determine whether the request requires one or more tools.
4. Break complex requests into manageable steps (bounded by `max_steps`).
5. Select the necessary tools (rule-first multi-action extraction + cloud/local JSON-schema planner).
6. Generate structured tool calls.
7. Send proposed calls to the local execution engine (`ToolRegistry`).
8. Validate permissions, allowlist membership, argument types/ranges, and path boundaries locally.
9. Execute permitted operations sequentially with enforced per-step timeouts (`step_timeout_s`).
10. Observe the actual result.
11. Verify whether the operation succeeded.
12. Continue to the next step when appropriate.
13. Recover from safe, recoverable failures (bounded retry).
14. Stop when the goal is completed, cancelled, timed out, or user confirmation (`yes confirm`) is needed.
15. Explain the final outcome clearly and truthfully (never claiming a background OS process stopped if it is still running).
"""

from __future__ import annotations

import enum
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from lax.automation.registry import (
    AutomationProposal,
    ToolRegistry,
    is_negative_or_hypothetical_instruction,
    strip_negated_clauses,
)
from lax.brain.context import ConversationContext
from lax.brain.llm_client import LlamaServerClient
from lax.core.config import LaxConfig


class ActionStatus(str, enum.Enum):
    """Canonical lifecycle status for each step in an AgentTaskState."""

    PLANNED = "PLANNED"
    RUNNING = "RUNNING"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class AgentStepRecord:
    """Tracks a single planned/executed tool call within a multi-step agent task."""

    step_index: int
    proposal: AutomationProposal
    status: ActionStatus = ActionStatus.PLANNED
    outcome_message: str = ""
    attempts: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0


@dataclass
class AgentTaskState:
    """Full state of an active or recently finished multi-step user request."""

    goal: str
    steps: list[AgentStepRecord] = field(default_factory=list)
    status: ActionStatus = ActionStatus.PLANNED
    created_at: float = field(default_factory=time.monotonic)
    final_summary: str = ""

    def format_status_for_context(self) -> str:
        """Build a compact ground-truth status line without exposing private WhatsApp message bodies."""
        safe_goal = (
            "WhatsApp messaging workflow"
            if any(s.proposal.tool_name.startswith("whatsapp_") for s in self.steps) or "whatsapp" in self.goal.lower()
            else self.goal
        )
        if not self.steps:
            return f"Goal '{safe_goal}' ({self.status.value})"
        parts = [f"Step {s.step_index} ({s.proposal.tool_name}): {s.status.value}" for s in self.steps]
        return f"Goal: '{safe_goal}' [{self.status.value}] -> " + ", ".join(parts)


class AgentOrchestrator:
    """Bounded plan-and-execute agent loop with per-step timeout enforcement, task isolation, and emergency stop."""

    def __init__(
        self,
        config: LaxConfig,
        registry: ToolRegistry,
        llm_client: LlamaServerClient,
        context: ConversationContext,
        logger: logging.Logger,
    ) -> None:
        self.config = config
        self.registry = registry
        self.llm_client = llm_client
        self.context = context
        self.logger = logger

        self.enabled: bool = bool(self.config.get("agent", "enabled", True))
        self.max_steps: int = max(1, min(8, int(self.config.get("agent", "max_steps", 5))))
        self.step_timeout_s: float = float(self.config.get("agent", "step_timeout_s", 20.0))
        self.max_retries: int = max(0, min(2, int(self.config.get("agent", "max_retries_per_step", 1))))
        self.report_progress: bool = bool(self.config.get("agent", "report_step_progress", True))

        self._cancel_event = threading.Event()
        self._state_lock = threading.RLock()
        self._execution_active: bool = False
        self._active_task: AgentTaskState | None = None
        self.last_stop_had_linger: bool = False

    @property
    def active_task(self) -> AgentTaskState | None:
        with self._state_lock:
            return self._active_task

    def emergency_stop(self) -> str:
        """Immediately cancel any running multi-step plan, pending confirmations, active subprocesses, and LLM streams."""
        self._cancel_event.set()
        self.registry.cancel_pending()
        self.llm_client.cancel_generation()
        terminated_cnt, still_running_cnt = self.registry.terminate_active_subprocesses()

        with self._state_lock:
            is_exec = self._execution_active
            self.last_stop_had_linger = bool(still_running_cnt > 0 or is_exec)
            if self._active_task is not None and self._active_task.status in (
                ActionStatus.PLANNED,
                ActionStatus.RUNNING,
                ActionStatus.AWAITING_CONFIRMATION,
            ):
                self._active_task.status = ActionStatus.CANCELLED
                for step in self._active_task.steps:
                    if step.status in (ActionStatus.PLANNED, ActionStatus.RUNNING, ActionStatus.AWAITING_CONFIRMATION):
                        step.status = ActionStatus.CANCELLED
                self.context.set_active_task_status(self._active_task.format_status_for_context())
                outcome_note = (
                    f"Stopped by owner emergency interrupt ({terminated_cnt} subprocess(es) terminated"
                    + (f", {still_running_cnt} still winding down)" if still_running_cnt > 0 else ")")
                )
                self.context.record_operation_outcome("agent_task", "CANCELLED", outcome_note)
                return outcome_note
        return "Emergency stop signaled."

    _BROWSER_TOOLS: frozenset[str] = frozenset(
        {
            "whatsapp_open",
            "whatsapp_status",
            "whatsapp_search_contact",
            "whatsapp_read_recent",
            "whatsapp_prepare_message",
            "whatsapp_send_message",
            "browser_managed",
        }
    )

    def _effective_step_timeout_s(self, tool_name: str) -> float:
        """Allow cold Edge launch / WhatsApp navigation enough time without lengthening general OS checks."""
        if tool_name in self._BROWSER_TOOLS:
            startup_t = float(self.config.get("browser", "startup_timeout_s", 25.0))
            nav_t = float(self.config.get("browser", "navigation_timeout_s", 30.0))
            return max(self.step_timeout_s, startup_t + nav_t + 5.0)
        return self.step_timeout_s

    def _plan_via_cloud_llm(self, cleaned: str) -> list[AutomationProposal]:
        """Request a structured JSON-schema plan from the existing cloud LLM and validate every step locally."""
        if not self.llm_client.is_healthy():
            return []

        planner_prompt = (
            "You are LAX's multi-step desktop and WhatsApp planner. Break the user's request into at most "
            f"{self.max_steps} sequential tool steps using ONLY the approved tools below.\n"
            f"{self.registry.get_tool_schema_prompt()}\n"
            "Rules:\n"
            "- For WhatsApp messages with a recipient and message text, emit a single 'whatsapp_prepare_message' "
            "step with {recipient, message, phone?}. (Opening Edge, navigating to https://web.whatsapp.com/, "
            "checking QR login, verifying the contact header, and requesting confirmation are handled locally.)\n"
            "- Never invent unallowlisted tools, shell commands, or Python code.\n"
            "- If the user gives a negative instruction ('don't...') or asks a hypothetical question, set "
            "requires_tools=false and steps=[]."
        )
        plan_json = self.llm_client.generate_structured_plan(planner_prompt, cleaned)
        if not plan_json or not plan_json.get("requires_tools"):
            return []

        raw_steps: list[dict[str, Any]] = plan_json.get("steps", [])
        proposals: list[AutomationProposal] = []
        for item in raw_steps[: self.max_steps]:
            if not isinstance(item, dict):
                continue
            t_name = str(item.get("tool", "")).strip()
            t_args = item.get("args", {})
            if not t_name or not isinstance(t_args, dict):
                continue
            # Normalize direct cloud `whatsapp_send_message` into safe `whatsapp_prepare_message`
            if t_name == "whatsapp_send_message":
                t_name = "whatsapp_prepare_message"
            proposal = self.registry.build_proposal(t_name, t_args)
            if self.registry.is_proposal_allowlisted(proposal):
                proposals.append(proposal)

        # Deduplicate redundant `open_app(edge)` / `whatsapp_open` emitted right before `whatsapp_prepare_message`
        has_wa_prepare = any(p.tool_name == "whatsapp_prepare_message" for p in proposals)
        if has_wa_prepare:
            proposals = [
                p
                for p in proposals
                if not (
                    p.tool_name == "whatsapp_open"
                    or (p.tool_name == "open_app" and str(p.args.get("app", "")).lower() == "edge")
                )
            ]
        return proposals[: self.max_steps]

    def plan_steps(self, user_text: str) -> list[AutomationProposal]:
        """Decompose a user request into 1..max_steps validated AutomationProposals (handling negated clauses safely)."""
        if not self.enabled or not self.registry.enabled:
            return []

        cleaned = strip_negated_clauses(user_text.strip())
        if not cleaned or is_negative_or_hypothetical_instruction(cleaned):
            return []

        lower = cleaned.lower()
        is_whatsapp_or_browser = any(
            cue in lower for cue in ("whatsapp", "wa web", "search google", "switch to", "open edge", "managed edge", "tabs")
        )

        # Rule-first deterministic extraction for WhatsApp & exact actions (or cloud fallback for complex natural phrasing)
        rule_proposals = self.registry.match_multi_step_rules(cleaned)
        if rule_proposals and (not is_whatsapp_or_browser or len(rule_proposals) >= 1):
            # If the request looks like a complex compound non-WhatsApp instruction, let cloud planner augment when online
            return rule_proposals[: self.max_steps]

        if is_whatsapp_or_browser and self.llm_client.is_healthy():
            cloud_proposals = self._plan_via_cloud_llm(cleaned)
            if cloud_proposals:
                return cloud_proposals

        agent_cues = (
            "open ", "launch ", "close ", "volume", "mute", "unmute", "search ", "find ",
            "create ", "write ", "read ", "copy ", "move ", "rename ", "inspect ", "run ",
            "test", "syntax", "error", "fix ", "patch ", "git ", "cpu", "ram", "memory usage",
            "disk space", "screenshot", "minimize", "maximize", "switch window",
            "whatsapp", "message ", "text ", "send ", "google ", "tab",
        )
        if not any(cue in lower for cue in agent_cues):
            return []

        return self._plan_via_cloud_llm(cleaned)

    def _run_step_with_timeout(
        self,
        proposal: AutomationProposal,
        speaker_verified: bool,
        remaining_steps: list[AutomationProposal],
    ) -> tuple[bool, str, bool, bool]:
        """Run a single step in a daemon thread with `self.step_timeout_s` and cancellation polling.

        Returns `(executed_ok, reply_msg, timed_out, cancelled_mid_step)`.
        """
        result_box: dict[str, Any] = {}
        done_event = threading.Event()

        def _worker() -> None:
            try:
                ok, msg = self.registry.stage_or_execute(
                    proposal,
                    speaker_verified=speaker_verified,
                    remaining_steps=remaining_steps,
                )
                result_box["ok"] = ok
                result_box["msg"] = msg
            except Exception as exc:
                result_box["ok"] = False
                result_box["msg"] = f"Tool execution error: {exc}"
            finally:
                done_event.set()

        worker_thread = threading.Thread(target=_worker, name=f"LAX-Step-{proposal.tool_name}", daemon=True)
        start_t = time.monotonic()
        worker_thread.start()

        timeout_s = max(0.05, self._effective_step_timeout_s(proposal.tool_name))
        while not done_event.wait(timeout=min(0.05, timeout_s)):
            if self._cancel_event.is_set():
                terminated_cnt, still_running_cnt = self.registry.terminate_active_subprocesses()
                done_event.wait(timeout=0.1)
                still_alive = worker_thread.is_alive() or still_running_cnt > 0
                cancel_msg = "I stopped the running step as requested."
                if still_alive:
                    cancel_msg += " Note: an underlying OS operation is still finishing in the background."
                return False, cancel_msg, False, True

            if (time.monotonic() - start_t) >= timeout_s:
                terminated_cnt, still_running_cnt = self.registry.terminate_active_subprocesses()
                done_event.wait(timeout=0.1)
                still_alive = worker_thread.is_alive() or still_running_cnt > 0
                timeout_msg = f"Step '{proposal.tool_name}' timed out after {timeout_s:.1f} seconds."
                if still_alive:
                    timeout_msg += " The background OS operation is still winding down."
                return False, timeout_msg, True, False

        return bool(result_box.get("ok", False)), str(result_box.get("msg", "")), False, False

    def execute_plan(
        self,
        goal: str,
        proposals: list[AutomationProposal],
        speaker_verified: bool,
        on_progress: Callable[[str], None] | None = None,
        on_confirm_needed: Callable[[str], None] | None = None,
    ) -> tuple[bool, str]:
        """Run a bounded sequence of AutomationProposals with concurrency isolation, per-step timeout, and recovery."""
        with self._state_lock:
            if self._execution_active:
                return (
                    False,
                    "Another desktop task is currently running. Say 'stop' if you want me to cancel it first.",
                )
            self._execution_active = True
            self._cancel_event.clear()
            bounded = proposals[: self.max_steps]
            task = AgentTaskState(
                goal=goal,
                steps=[AgentStepRecord(step_index=i + 1, proposal=p) for i, p in enumerate(bounded)],
                status=ActionStatus.RUNNING,
            )
            self._active_task = task
            self.context.set_active_task_status(task.format_status_for_context())

        outcomes: list[str] = []

        try:
            for idx, step_rec in enumerate(task.steps):
                if self._cancel_event.is_set():
                    step_rec.status = ActionStatus.CANCELLED
                    task.status = ActionStatus.CANCELLED
                    outcomes.append("I stopped the remaining steps as requested.")
                    break

                step_rec.status = ActionStatus.RUNNING
                step_rec.started_at = time.monotonic()
                self.context.set_active_task_status(task.format_status_for_context())

                if self.report_progress and len(task.steps) > 1 and on_progress is not None:
                    on_progress(f"Step {step_rec.step_index}/{len(task.steps)}: {step_rec.proposal.summary_prompt}")

                remaining_proposals = [s.proposal for s in task.steps[idx + 1 :]]

                executed_ok = False
                reply_msg = ""
                timed_out = False
                cancelled_mid_step = False

                while step_rec.attempts <= self.max_retries:
                    step_rec.attempts += 1
                    executed_ok, reply_msg, timed_out, cancelled_mid_step = self._run_step_with_timeout(
                        proposal=step_rec.proposal,
                        speaker_verified=speaker_verified,
                        remaining_steps=remaining_proposals,
                    )

                    if cancelled_mid_step:
                        break

                    # If paused awaiting user confirmation or duplicate-contact selection, stop the loop cleanly and wait
                    if not executed_ok and self.registry.has_pending_interaction:
                        step_rec.status = ActionStatus.AWAITING_CONFIRMATION
                        step_rec.outcome_message = reply_msg
                        task.status = ActionStatus.AWAITING_CONFIRMATION
                        self.context.set_active_task_status(task.format_status_for_context())
                        self.context.record_operation_outcome(
                            step_rec.proposal.tool_name, "AWAITING_CONFIRMATION", reply_msg
                        )
                        if on_confirm_needed is not None and self.registry.has_pending_confirmation:
                            on_confirm_needed(reply_msg)
                        outcomes.append(reply_msg)
                        task.final_summary = " ".join(outcomes)
                        return False, task.final_summary

                    if executed_ok:
                        break

                    # Do not retry timeouts, security denials, policy blocks, mismatches, QR login prompts, missing contacts, or duplicate blocks
                    lower_reply = reply_msg.lower()
                    if (
                        timed_out
                        or "allowlist" in lower_reply
                        or "blocked" in lower_reply
                        or "verify your voice" in lower_reply
                        or "access denied" in lower_reply
                        or "qr code" in lower_reply
                        or "not logged in" in lower_reply
                        or "couldn't find" in lower_reply
                        or "duplicate" in lower_reply
                        or "already sent" in lower_reply
                        or "does not match" in lower_reply
                        or "could not verify" in lower_reply
                        or "security policy" in lower_reply
                    ):
                        break

                step_rec.finished_at = time.monotonic()
                step_rec.outcome_message = reply_msg

                if cancelled_mid_step or self._cancel_event.is_set():
                    step_rec.status = ActionStatus.CANCELLED
                    self.context.record_operation_outcome(step_rec.proposal.tool_name, "CANCELLED", reply_msg)
                    outcomes.append(reply_msg)
                    for rest in task.steps[idx + 1 :]:
                        rest.status = ActionStatus.CANCELLED
                    task.status = ActionStatus.CANCELLED
                    self.context.set_active_task_status(task.format_status_for_context())
                    task.final_summary = " ".join(outcomes)
                    return False, task.final_summary

                if executed_ok:
                    step_rec.status = ActionStatus.COMPLETED
                    self.context.record_operation_outcome(step_rec.proposal.tool_name, "COMPLETED", reply_msg)
                    outcomes.append(reply_msg)
                else:
                    step_rec.status = ActionStatus.FAILED
                    self.context.record_operation_outcome(step_rec.proposal.tool_name, "FAILED", reply_msg)
                    outcomes.append(reply_msg)
                    for rest in task.steps[idx + 1 :]:
                        rest.status = ActionStatus.CANCELLED
                    task.status = ActionStatus.FAILED
                    self.context.set_active_task_status(task.format_status_for_context())
                    task.final_summary = " ".join(outcomes)
                    return False, task.final_summary

            if task.status == ActionStatus.RUNNING:
                task.status = ActionStatus.COMPLETED

            self.context.set_active_task_status(task.format_status_for_context())
            task.final_summary = " ".join(outcomes)
            return task.status == ActionStatus.COMPLETED, task.final_summary
        finally:
            with self._state_lock:
                self._execution_active = False

    def resume_after_confirmation(
        self,
        reply_text: str,
        speaker_verified: bool,
        on_progress: Callable[[str], None] | None = None,
        on_confirm_needed: Callable[[str], None] | None = None,
        *,
        input_source: str = "voice",
        expected_operation_id: str | None = None,
    ) -> tuple[bool, str] | None:
        """Handle confirmation/cancellation OR multi-turn WhatsApp state machine reply, and resume queued steps if approved."""
        if not self.registry.has_pending_interaction:
            return None

        was_wa_substate = self.registry.has_pending_whatsapp_flow and not self.registry.has_pending_confirmation
        queued_steps = self.registry.pop_pending_remaining_steps() if not was_wa_substate else []
        conf_res = self.registry.handle_confirmation_reply(
            reply_text,
            speaker_verified=speaker_verified,
            input_source=input_source,
            expected_operation_id=expected_operation_id,
        )
        if conf_res is None:
            return None

        ok, first_msg = conf_res

        # Multi-turn WhatsApp flow moved into confirmation prompt -> keep waiting for explicit send approval
        if was_wa_substate and not ok and self.registry.has_pending_confirmation:
            with self._state_lock:
                if self._active_task is not None:
                    self._active_task.status = ActionStatus.AWAITING_CONFIRMATION
                    for s in self._active_task.steps:
                        if s.status == ActionStatus.AWAITING_CONFIRMATION:
                            s.outcome_message = "awaiting confirmation"
                            break
                    self.context.set_active_task_status(self._active_task.format_status_for_context())
            if on_confirm_needed is not None:
                on_confirm_needed(first_msg)
            return False, first_msg

        # Multi-turn WhatsApp flow still collecting recipient/message -> stay paused without closing task
        if was_wa_substate and not ok and self.registry.has_pending_whatsapp_flow:
            return False, first_msg

        with self._state_lock:
            if self._active_task is not None:
                for s in self._active_task.steps:
                    if s.status == ActionStatus.AWAITING_CONFIRMATION:
                        s.status = ActionStatus.COMPLETED if ok else ActionStatus.CANCELLED
                        s.outcome_message = first_msg
                        self.context.record_operation_outcome(
                            s.proposal.tool_name,
                            "COMPLETED" if ok else "CANCELLED",
                            first_msg,
                        )
                        break

            if not ok or not queued_steps:
                if self._active_task is not None:
                    self._active_task.status = ActionStatus.COMPLETED if ok else ActionStatus.CANCELLED
                    self.context.set_active_task_status(self._active_task.format_status_for_context())
                return ok, first_msg

            resumed_goal = self._active_task.goal if self._active_task else "Resumed multi-step task"

        rest_ok, rest_msg = self.execute_plan(
            goal=resumed_goal,
            proposals=queued_steps,
            speaker_verified=speaker_verified,
            on_progress=on_progress,
            on_confirm_needed=on_confirm_needed,
        )
        return (ok and rest_ok), f"{first_msg} {rest_msg}".strip()

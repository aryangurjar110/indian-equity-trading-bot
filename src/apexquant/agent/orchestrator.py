"""Bounded Multi-Step Autonomous Agent Orchestrator with Checkpointing and Replanning."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .contracts import (
    AgentEventRecord,
    AgentTaskRecord,
    AgentTaskState,
    MemoryKind,
    ToolExecutionResult,
)
from .memory import AgentMemoryStore
from .planner import DynamicPlanner
from .providers import ModelProvider
from .security import AgentPolicyGuard, sanitize_external_text, sanitize_payload
from .storage import AgentPersistenceStore
from .tools import ToolRegistry
from .verifier import SelfEvaluatorVerifier


class AgentOrchestrator:
    """Executes persistent multi-step goals through typed tools with self-verification and recovery."""

    def __init__(
        self,
        store: AgentPersistenceStore,
        memory: AgentMemoryStore,
        registry: ToolRegistry,
        planner: DynamicPlanner,
        llm_provider: Optional[ModelProvider] = None,
    ) -> None:
        self.store = store
        self.memory = memory
        self.registry = registry
        self.planner = planner
        self.llm_provider = llm_provider
        self.verifier = SelfEvaluatorVerifier()

    def _emit(
        self,
        task_id: str,
        event_type: str,
        summary: str,
        level: str = "INFO",
        step_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.store.append_event(
            AgentEventRecord(
                event_id=f"EVT_{uuid.uuid4().hex[:12]}",
                task_id=task_id,
                event_type=event_type,  # type: ignore[arg-type]
                level=level,  # type: ignore[arg-type]
                step_id=step_id,
                tool_name=tool_name,
                summary=summary,
                payload=payload or {},
            )
        )

    def _check_control_interrupt(self, task_id: str) -> Optional[AgentTaskState]:
        """Polls persistent DB to respect asynchronous operator cancel or pause immediately."""
        latest = self.store.get_task(task_id)
        if not latest:
            return AgentTaskState.CANCELLED
        if latest.state in (AgentTaskState.CANCELLED, AgentTaskState.PAUSED):
            return latest.state
        return None

    def run_task(self, task: AgentTaskRecord, worker_id: str = "worker-local") -> AgentTaskRecord:
        """Executes a single AgentTaskRecord from QUEUED/PLANNING/RETRYING through COMPLETED."""
        t_start = time.monotonic()
        ok_policy, policy_err, inj_hits = AgentPolicyGuard.validate_objective(task.objective)
        if not ok_policy:
            task.state = AgentTaskState.FAILED
            task.error = policy_err
            task.completed_at = datetime.now(timezone.utc)
            self.store.save_task(task)
            self._emit(task.task_id, "ERROR", f"Policy rejection: {policy_err}", level="ERROR")
            return task

        if inj_hits:
            self._emit(
                task.task_id,
                "WARNING",
                f"Sanitized {len(inj_hits)} suspicious instruction-like segment(s) from objective.",
                level="WARNING",
            )

        clean_obj, _ = sanitize_external_text(task.objective, max_len=1800)

        # 1. Retrieve verified historical context & write initial working memory
        relevant_mem = self.memory.retrieve_relevant(clean_obj, limit=5)
        self.memory.write(
            kind=MemoryKind.WORKING,
            subject=task.task_id,
            namespace=task.task_id,
            content={"objective": clean_obj, "relevant_memories_count": len(relevant_mem), "step_summaries": []},
            provenance="orchestrator_working",
            confidence=0.8,
            epistemic_status="SYSTEM",
        )

        # 2. PLANNING PHASE (skipped cleanly when resuming from checkpoint!)
        if task.plan is None:
            task.state = AgentTaskState.PLANNING
            self.store.save_task(task)
            self._emit(
                task.task_id,
                "REASONING_SUMMARY",
                f"Decomposing goal '{clean_obj[:90]}' across {len(self.registry.list_specs())} available tools and {len(relevant_mem)} memory records.",
            )
            plan, llm_used = self.planner.create_plan(
                objective=clean_obj,
                budget=task.budget,
                symbol_hint=task.symbol_hint,
                use_mock=task.use_mock,
                memory_context=relevant_mem,
                llm_calls_used=task.llm_calls_used,
            )
            task.plan = plan
            task.llm_calls_used = llm_used
            self.store.save_task(task)
            self._emit(
                task.task_id,
                "PLAN",
                plan.rationale_summary,
                payload={"planner_mode": plan.planner_mode, "steps": [s.model_dump(mode="json") for s in plan.steps]},
            )
        else:
            self._emit(
                task.task_id,
                "REASONING_SUMMARY",
                f"Resuming persisted plan (rev {task.plan.revision}) from checkpoint step {task.checkpoint_step}.",
            )

        # 3. RUNNING PHASE
        task.state = AgentTaskState.RUNNING
        self.store.save_task(task)
        step_results: List[ToolExecutionResult] = []
        per_task_counts: Dict[str, int] = {}
        seen_signatures: set[str] = set()
        task_ctx: Dict[str, Any] = {
            "task_id": task.task_id,
            "use_mock": task.use_mock,
            "step_results": step_results,
            "memory": relevant_mem,
        }

        replan_loop_active = True
        while replan_loop_active:
            replan_loop_active = False
            assert task.plan is not None
            completed_ids = {s.step_id for s in task.plan.steps if s.status == "COMPLETED"}

            for idx, step in enumerate(task.plan.steps):
                if step.status in ("COMPLETED", "SKIPPED"):
                    continue

                ctrl = self._check_control_interrupt(task.task_id)
                if ctrl is not None:
                    task.state = ctrl
                    self.store.save_task(task)
                    self._emit(task.task_id, "STATE_CHANGE", f"Execution halted smoothly due to operator {ctrl.value}.", level="WARNING")
                    return task

                if (time.monotonic() - t_start) > task.budget.timeout_seconds:
                    task.state = AgentTaskState.FAILED
                    task.error = f"Task wall-clock timeout ({task.budget.timeout_seconds:.0f}s) exceeded."
                    task.completed_at = datetime.now(timezone.utc)
                    self.store.save_task(task)
                    self._emit(task.task_id, "ERROR", task.error, level="ERROR")
                    return task

                if task.tool_calls_used >= task.budget.max_tool_calls:
                    self._emit(task.task_id, "WARNING", f"Reached max_tool_calls budget ({task.budget.max_tool_calls}); stopping early.", level="WARNING")
                    break

                # Enforce dependencies
                if any(dep not in completed_ids for dep in step.depends_on):
                    # Check if a required dependency explicitly failed
                    failed_deps = [
                        s.step_id for s in task.plan.steps
                        if s.step_id in step.depends_on and s.status == "FAILED"
                    ]
                    if failed_deps:
                        step.status = "SKIPPED"
                        step.error = f"Skipped due to failed prerequisite step(s): {', '.join(failed_deps)}"
                        self._emit(task.task_id, "WARNING", step.error, level="WARNING", step_id=step.step_id)
                        continue

                # Prevent identical repetitive tool loop calls
                sig = f"{step.tool_name}:{json.dumps(step.arguments, sort_keys=True)}"
                if sig in seen_signatures:
                    step.status = "SKIPPED"
                    self._emit(task.task_id, "WARNING", f"Skipped duplicate call {step.tool_name} to prevent redundant loop.", level="WARNING", step_id=step.step_id)
                    continue
                seen_signatures.add(sig)

                step.status = "RUNNING"
                self.store.save_task(task)
                self._emit(
                    task.task_id,
                    "TOOL_CALL",
                    f"[{step.step_id}] Calling tool {step.tool_name}: {step.purpose}",
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    payload={"arguments": sanitize_payload(step.arguments)},
                )

                res = self.registry.execute(
                    tool_name=step.tool_name,
                    step_id=step.step_id,
                    arguments=step.arguments,
                    task_context=task_ctx,
                    per_task_counts=per_task_counts,
                )
                task.tool_calls_used += 1
                step_results.append(res)
                task_ctx["step_results"] = step_results

                step_ok, step_warnings = self.verifier.evaluate_step(res)
                if step_ok:
                    step.status = "COMPLETED"
                    step.output_summary = res.summary
                    completed_ids.add(step.step_id)
                    self._emit(
                        task.task_id,
                        "TOOL_RESULT",
                        f"[{step.step_id}] {res.summary} ({res.elapsed_ms:.0f}ms)",
                        level="SUCCESS",
                        step_id=step.step_id,
                        tool_name=step.tool_name,
                        payload={"data_source_type": res.data_source_type, "warnings": step_warnings},
                    )
                    # Record verified strategy evaluation metrics when backtest succeeds
                    if step.tool_name == "run_controlled_backtest" and res.output.get("total_trades") is not None:
                        self.memory.record_strategy_evaluation(
                            strategy_name=str(res.output.get("strategy", "trend_following")),
                            symbol=str(res.output.get("symbol", "UNKNOWN")),
                            regime="historical_eval",
                            oos_return_pct=float(res.output.get("total_return_pct") or 0.0),
                            benchmark_return_pct=float(res.output.get("benchmark_return_pct") or 0.0),
                            oos_sharpe=float(res.output.get("sharpe_ratio") or 0.0),
                            trades_count=int(res.output.get("total_trades") or 0),
                            win_rate_pct=float(res.output.get("win_rate_pct") or 0.0),
                            dataset_version=str(res.output.get("dataset_version") or ""),
                        )
                else:
                    step.status = "FAILED"
                    step.error = res.error or res.status
                    self._emit(
                        task.task_id,
                        "ERROR" if step.required else "WARNING",
                        f"[{step.step_id}] {step.tool_name} failed: {step.error}",
                        level="ERROR" if step.required else "WARNING",
                        step_id=step.step_id,
                        tool_name=step.tool_name,
                    )

                task.checkpoint_step = idx + 1
                self.store.save_task(task)

            # Check adaptive replanning if any step failed and budget remains
            rev_plan = self.planner.replan(task.plan, step_results, task.budget)
            if rev_plan is not None:
                task.plan = rev_plan
                self.store.save_task(task)
                self._emit(
                    task.task_id,
                    "REPLAN",
                    rev_plan.rationale_summary,
                    level="WARNING",
                    payload={"revision": rev_plan.revision},
                )
                replan_loop_active = True

        # 4. VERIFYING PHASE
        task.state = AgentTaskState.VERIFYING
        self.store.save_task(task)
        assert task.plan is not None
        ver = self.verifier.verify_task_completion(task.plan, step_results)
        task.verification = ver
        self._emit(
            task.task_id,
            "VERIFICATION",
            f"Verification {'PASSED' if ver.verification_passed else 'PARTIAL'} (completeness={ver.completeness_score:.0%}, issues={len(ver.issues)}, contradicting={len(ver.contradicting_evidence)}).",
            level="SUCCESS" if ver.verification_passed else "WARNING",
            payload=ver.model_dump(mode="json"),
        )

        # Build structured verified final result
        report_res = next((r.output for r in reversed(step_results) if r.tool_name == "generate_research_report" and r.success), None)
        final_conclusion = self._build_final_conclusion(task, ver, step_results, report_res)
        task.result = final_conclusion
        task.state = AgentTaskState.COMPLETED if (ver.verification_passed or ver.completeness_score >= 0.5) else AgentTaskState.FAILED
        if task.state == AgentTaskState.FAILED:
            task.error = "; ".join(ver.issues[:3]) or "Required steps failed verification."
        task.completed_at = datetime.now(timezone.utc)
        self.store.save_task(task)

        # Persist to long-term task_history & verified_knowledge memory
        self.memory.write(
            kind=MemoryKind.TASK_HISTORY,
            subject=task.symbol_hint or (task.plan.detected_symbols[0] if task.plan.detected_symbols else "NSE"),
            content={
                "task_id": task.task_id,
                "objective": task.objective,
                "state": task.state.value,
                "completeness": ver.completeness_score,
                "summary": final_conclusion.get("executive_summary", ""),
                "tools_used": [r.tool_name for r in step_results if r.success],
            },
            provenance=f"agent_task:{task.task_id}",
            confidence=ver.completeness_score,
            epistemic_status="VERIFIED_OUTCOME" if ver.verification_passed else "MODEL_ESTIMATE",
        )
        if ver.observed_facts and ver.data_trustworthy:
            self.memory.write(
                kind=MemoryKind.VERIFIED_KNOWLEDGE,
                subject=task.plan.detected_symbols[0] if task.plan.detected_symbols else "NSE_MARKET",
                content={"facts": ver.observed_facts[:6], "contradictions": ver.contradicting_evidence[:4]},
                provenance=f"agent_verifier:{task.task_id}",
                confidence=0.85 if not task.use_mock else 0.3,
                epistemic_status="OBSERVED_MARKET_DATA" if not task.use_mock else "RESEARCH_HYPOTHESIS",
            )

        self._emit(
            task.task_id,
            "CONCLUSION",
            final_conclusion["executive_summary"],
            level="SUCCESS" if task.state == AgentTaskState.COMPLETED else "ERROR",
            payload={"state": task.state.value, "completeness_score": ver.completeness_score},
        )
        return task

    @staticmethod
    def _build_final_conclusion(
        task: AgentTaskRecord,
        ver: Any,
        results: List[ToolExecutionResult],
        report_output: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        ok_tools = [r.tool_name for r in results if r.success]
        exec_summary = (
            f"Completed {len(ok_tools)}/{len(results)} step(s) for '{task.objective[:80]}'. "
            f"Observed facts: {len(ver.observed_facts)}, Model/Sim findings: {len(ver.model_estimates)}, "
            f"Contradictions/Limits: {len(ver.contradicting_evidence)}."
        )
        return {
            "task_id": task.task_id,
            "objective": task.objective,
            "executive_summary": exec_summary,
            "observed_facts": ver.observed_facts,
            "statistical_associations": ver.statistical_associations,
            "model_estimates": ver.model_estimates,
            "hypotheses": ver.hypotheses,
            "contradicting_evidence": ver.contradicting_evidence,
            "limitations": ver.limitations,
            "verification_passed": ver.verification_passed,
            "completeness_score": ver.completeness_score,
            "report": report_output or {},
            "step_outputs": [
                {
                    "step_id": r.step_id,
                    "tool_name": r.tool_name,
                    "success": r.success,
                    "status": r.status,
                    "elapsed_ms": r.elapsed_ms,
                    "data_source_type": r.data_source_type,
                    "summary": r.summary,
                    "output": r.output,
                    "error": r.error,
                }
                for r in results
            ],
        }

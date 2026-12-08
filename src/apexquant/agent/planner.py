"""Dynamic Goal-Driven Planner and Adaptive Replanner with Deterministic Fallback."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .contracts import AgentBudget, ExecutionPlan, PlanStep, ToolExecutionResult
from .providers import DeterministicHeuristicProvider, ModelProvider
from .security import sanitize_external_text
from .tools import ToolRegistry

_PLANNER_SYSTEM_PROMPT = """You are an autonomous quantitative planning coordinator for Indian Equities (ApexQuant).
Decompose the operator objective into an ordered list of tool calls using ONLY registered tool names.
NEVER ask to place real-money orders, run shell code, or bypass RiskEngine controls.
Prefer short, high-signal steps starting with data/news inspection and ending with generate_research_report."""


class _LLMPlanStepDraft(BaseModel):
    step_id: str
    tool_name: str
    purpose: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    depends_on: List[str] = Field(default_factory=list)
    required: bool = True


class _LLMPlanDraft(BaseModel):
    rationale_summary: str
    detected_symbols: List[str] = Field(default_factory=list)
    steps: List[_LLMPlanStepDraft] = Field(default_factory=list)


class DynamicPlanner:
    """Combines structured LLM task decomposition with deterministic tool validation and fallback."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        llm_provider: Optional[ModelProvider] = None,
        heuristic_provider: Optional[DeterministicHeuristicProvider] = None,
    ) -> None:
        self.registry = tool_registry
        self.llm_provider = llm_provider
        self.heuristic = heuristic_provider or DeterministicHeuristicProvider()

    def create_plan(
        self,
        objective: str,
        budget: AgentBudget,
        symbol_hint: Optional[str] = None,
        use_mock: bool = False,
        memory_context: Optional[List[Dict[str, Any]]] = None,
        llm_calls_used: int = 0,
    ) -> tuple[ExecutionPlan, int]:
        """Creates a policy-validated ExecutionPlan, returning (plan, new_llm_calls)."""
        specs = self.registry.list_specs()
        allowed_tools = {s.name for s in specs}
        clean_obj, _ = sanitize_external_text(objective, max_len=1800)

        if self.llm_provider and self.llm_provider.is_available() and llm_calls_used < budget.max_llm_calls:
            catalog_text = json.dumps(
                [
                    {"name": s.name, "description": s.description, "category": s.category}
                    for s in specs
                ]
            )
            mem_text = json.dumps(memory_context[:4]) if memory_context else "[]"
            prompt = (
                f"Objective: {clean_obj}\n"
                f"Symbol Hint: {symbol_hint or 'None'}\n"
                f"Use Synthetic Sample Data Only: {use_mock}\n"
                f"Max Steps Allowed: {budget.max_steps}\n"
                f"Relevant Prior Verified Memory: {mem_text}\n"
                f"Registered Tools: {catalog_text}\n"
                "Build a strict multi-step ExecutionPlan using only registered tools."
            )
            llm_calls_used += 1
            draft = self.llm_provider.generate_structured(
                prompt=prompt,
                system_prompt=_PLANNER_SYSTEM_PROMPT,
                response_schema=_LLMPlanDraft,
                task_tier="planning",
            )
            if draft and draft.steps:
                validated_steps: List[PlanStep] = []
                seen_ids: set[str] = set()
                for idx, st in enumerate(draft.steps[: budget.max_steps], start=1):
                    if st.tool_name not in allowed_tools:
                        continue
                    sid = st.step_id.strip() or f"step_{idx}"
                    if sid in seen_ids:
                        sid = f"step_{idx}"
                    seen_ids.add(sid)
                    args = dict(st.arguments or {})
                    if use_mock and st.tool_name in {
                        "scan_nse_market",
                        "fetch_market_data",
                        "technical_indicator_snapshot",
                        "detect_market_regime",
                        "evaluate_strategies",
                        "run_controlled_backtest",
                        "test_statistical_hypothesis",
                        "evaluate_quant_model",
                        "assess_trade_risk",
                    }:
                        args["use_mock"] = True
                    validated_steps.append(
                        PlanStep(
                            step_id=sid,
                            tool_name=st.tool_name,
                            purpose=st.purpose[:300],
                            arguments=args,
                            depends_on=[d for d in st.depends_on if d in seen_ids],
                            required=st.required,
                        )
                    )
                if validated_steps:
                    if not any(s.tool_name == "generate_research_report" for s in validated_steps) and len(validated_steps) < budget.max_steps:
                        validated_steps.append(
                            PlanStep(
                                step_id=f"step_{len(validated_steps) + 1}",
                                tool_name="generate_research_report",
                                purpose="Compile evidence-separated final summary",
                                arguments={"objective": clean_obj, "symbol": symbol_hint or (draft.detected_symbols[0] if draft.detected_symbols else None)},
                                depends_on=[s.step_id for s in validated_steps],
                            )
                        )
                    return (
                        ExecutionPlan(
                            objective=clean_obj,
                            planner_mode="llm_structured",
                            rationale_summary=draft.rationale_summary[:500],
                            detected_symbols=draft.detected_symbols,
                            steps=validated_steps,
                        ),
                        llm_calls_used,
                    )

        plan = self.heuristic.build_plan(
            objective=clean_obj,
            available_tools=specs,
            symbol_hint=symbol_hint,
            use_mock=use_mock,
        )
        if len(plan.steps) > budget.max_steps:
            # Always keep report step last when bounding steps
            report_steps = [s for s in plan.steps if s.tool_name == "generate_research_report"]
            non_report = [s for s in plan.steps if s.tool_name != "generate_research_report"][: max(1, budget.max_steps - 1)]
            if report_steps:
                non_report.append(report_steps[0])
            plan.steps = non_report
        return plan, llm_calls_used

    def replan(
        self,
        plan: ExecutionPlan,
        results: List[ToolExecutionResult],
        budget: AgentBudget,
    ) -> Optional[ExecutionPlan]:
        """Builds a bounded recovery revision if data retrieval failed or scanner discovered concrete candidates."""
        if plan.revision > budget.max_replans:
            return None

        failed = [r for r in results if not r.success]
        if not failed:
            return None

        new_steps = [s.model_copy(deep=True) for s in plan.steps]
        changed = False

        # Adaptive recovery when market feed unavailable during live OHLCV pull -> inspect diagnostics & switch optional steps cleanly
        failed_names = {r.tool_name for r in failed}
        if "fetch_live_quotes" in failed_names or "fetch_market_data" in failed_names:
            for st in new_steps:
                if st.status == "FAILED" and st.required:
                    st.required = False
                    changed = True
            if not any(s.tool_name == "system_diagnostics" for s in new_steps) and len(new_steps) < budget.max_steps:
                new_steps.insert(
                    max(0, len(new_steps) - 1),
                    PlanStep(
                        step_id=f"replan_diag_{plan.revision}",
                        tool_name="system_diagnostics",
                        purpose="Diagnose data provider availability cleanly after fetch failure",
                        arguments={},
                        depends_on=[],
                        required=False,
                    ),
                )
                changed = True

        # Propagate top discovered symbol from scanner into generic pending steps if applicable
        scan_ok = [r for r in results if r.tool_name == "scan_nse_market" and r.success and r.output.get("candidates")]
        if scan_ok:
            top_sym = scan_ok[0]["output"]["candidates"][0].get("symbol") if isinstance(scan_ok[0], dict) else scan_ok[0].output["candidates"][0].get("symbol")
            if top_sym:
                for st in new_steps:
                    if st.status == "PENDING" and "symbol" in st.arguments and st.arguments["symbol"] == "RELIANCE.NS" and top_sym != "RELIANCE.NS":
                        st.arguments["symbol"] = top_sym
                        changed = True

        if not changed:
            return None

        return ExecutionPlan(
            objective=plan.objective,
            planner_mode=plan.planner_mode,
            rationale_summary=f"Replanned (rev {plan.revision + 1}) to recover from {', '.join(sorted(failed_names))}.",
            detected_symbols=plan.detected_symbols,
            steps=new_steps,
            revision=plan.revision + 1,
        )

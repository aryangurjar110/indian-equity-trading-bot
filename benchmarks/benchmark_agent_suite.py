"""Reproducible Quantitative & Autonomous Agent Benchmark Suite."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apexquant.agent import (  # noqa: E402
    AgentBackgroundWorker,
    AgentMemoryStore,
    AgentPersistenceStore,
    GeminiModelProvider,
    build_default_tool_registry,
)
from indian_equity_agent.ai_engine.gemini_analyst import GeminiMarketAnalyst  # noqa: E402


def run_agent_benchmarks() -> dict:
    results = {"measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "benchmarks": {}}

    # 1. Baseline 1-shot legacy analyst vs multi-step autonomous agent pipeline (offline mock data)
    legacy = GeminiMarketAnalyst(api_key="")
    t0 = time.perf_counter()
    legacy_out = legacy.analyze("RELIANCE.NS", {"close": 2900.0, "rsi_14": 58.0, "adx": 24.0})
    legacy_s = round(time.perf_counter() - t0, 5)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        store = AgentPersistenceStore(db_path=tmp / "bench_agent.db", postgres_dsn="")
        mem = AgentMemoryStore(store)
        reg = build_default_tool_registry()
        worker = AgentBackgroundWorker(
            store=store,
            memory=mem,
            registry=reg,
            llm_provider=GeminiModelProvider(api_key=""),
            max_concurrency=2,
        )

        # Single multi-step autonomous research pipeline
        t1 = time.perf_counter()
        task = worker.submit_task(
            objective="Analyze RELIANCE.NS volatility regime, evaluate strategies, and run backtest.",
            symbol_hint="RELIANCE.NS",
            use_mock=True,
        )
        done = worker.process_next_sync()
        agent_s = round(time.perf_counter() - t1, 4)

        results["benchmarks"]["legacy_1shot_vs_autonomous_multistep"] = {
            "legacy_1shot_fallback": {
                "elapsed_s": legacy_s,
                "steps_executed": 1,
                "action": legacy_out.action,
                "verified_report": False,
            },
            "autonomous_agent_multistep": {
                "elapsed_s": agent_s,
                "task_id": task.task_id,
                "state": done.state.value if done else "NONE",
                "steps_planned": len(done.plan.steps) if (done and done.plan) else 0,
                "tool_calls_used": done.tool_calls_used if done else 0,
                "verification_passed": bool(done.verification and done.verification.verification_passed) if done else False,
            },
        }

        # 2. Startup crash recovery benchmark (recovering 5 interrupted tasks)
        for i in range(5):
            cr = worker.submit_task(f"Check system diagnostics #{i}", use_mock=True)
            cr.state = done.state.__class__("RUNNING")
            cr.worker_id = f"crashed-worker-{i}"
            store.save_task(cr)

        t2 = time.perf_counter()
        recovered = store.recover_interrupted_tasks("recovery-worker")
        rec_s = round(time.perf_counter() - t2, 5)
        results["benchmarks"]["crash_recovery_5_tasks"] = {
            "recovered_count": len(recovered),
            "elapsed_s": rec_s,
        }

        # 3. 3-task batch worker execution throughput
        for sym in ("TCS.NS", "INFY.NS", "SBIN.NS"):
            worker.submit_task(f"Check portfolio state and scan {sym}", symbol_hint=sym, use_mock=True)
        t3 = time.perf_counter()
        ran = 0
        while True:
            nxt = worker.process_next_sync()
            if nxt is None:
                break
            ran += 1
        batch_s = round(time.perf_counter() - t3, 4)
        results["benchmarks"]["queued_worker_batch"] = {
            "tasks_processed": ran,
            "elapsed_s": batch_s,
            "throughput_tasks_per_sec": round(ran / max(1e-4, batch_s), 2),
        }

    return results


if __name__ == "__main__":
    print(json.dumps(run_agent_benchmarks(), indent=2))

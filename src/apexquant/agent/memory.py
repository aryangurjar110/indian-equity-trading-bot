"""Versioned, integrity-verified 5-tier memory architecture with OOS strategy promotion gates."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from .contracts import MemoryEntry, MemoryKind
from .security import sanitize_payload
from .storage import AgentPersistenceStore


def _compute_entry_checksum(kind: MemoryKind, subject: str, version: int, content: Dict[str, Any]) -> str:
    canonical = json.dumps(
        {"kind": kind.value, "subject": subject, "version": version, "content": content},
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", text.lower()) if len(t) >= 2}


class AgentMemoryStore:
    """Manages working scratchpads, task history, user config, verified knowledge, and strategy performance."""

    MAX_WORKING_PER_TASK = 50
    DEFAULT_TTL_DAYS = {
        MemoryKind.WORKING: 1,
        MemoryKind.TASK_HISTORY: 90,
        MemoryKind.USER_CONFIG: 3650,
        MemoryKind.VERIFIED_KNOWLEDGE: 180,
        MemoryKind.STRATEGY_PERFORMANCE: 365,
    }

    def __init__(self, store: AgentPersistenceStore) -> None:
        self.store = store

    def write(
        self,
        kind: MemoryKind,
        subject: str,
        content: Dict[str, Any],
        namespace: str = "default",
        provenance: str = "agent_verified",
        confidence: float = 0.7,
        epistemic_status: str = "OBSERVED_MARKET_DATA",
        version: int = 1,
        ttl_days: Optional[int] = None,
    ) -> MemoryEntry:
        """Persists a sanitized, SHA-256 checksummed memory record."""
        clean_content = sanitize_payload(content)
        checksum = _compute_entry_checksum(kind, subject, version, clean_content)
        now = datetime.now(timezone.utc)
        ttl = self.DEFAULT_TTL_DAYS.get(kind, 90) if ttl_days is None else ttl_days
        exp = (now + timedelta(days=ttl)) if ttl > 0 else None
        entry = MemoryEntry(
            memory_id=f"MEM_{kind.value[:4].upper()}_{uuid.uuid4().hex[:12]}",
            kind=kind,
            namespace=namespace,
            subject=subject,
            version=version,
            content=clean_content,
            provenance=provenance,
            confidence=max(0.0, min(1.0, float(confidence))),
            epistemic_status=epistemic_status,
            checksum_sha256=checksum,
            created_at=now,
            expires_at=exp,
        )
        return self.store.save_memory(entry)

    @staticmethod
    def verify_integrity(entry: MemoryEntry) -> bool:
        """Verifies stored SHA-256 digest matches canonical entry payload cleanly."""
        expected = _compute_entry_checksum(entry.kind, entry.subject, entry.version, entry.content)
        return bool(entry.checksum_sha256) and expected == entry.checksum_sha256

    def retrieve_relevant(
        self,
        query: str,
        kinds: Optional[List[MemoryKind]] = None,
        limit: int = 6,
    ) -> List[Dict[str, Any]]:
        """Retrieves integrity-verified relevant memories without leaking unverified scratchpads."""
        target_kinds = kinds or [MemoryKind.VERIFIED_KNOWLEDGE, MemoryKind.STRATEGY_PERFORMANCE, MemoryKind.TASK_HISTORY]
        q_toks = _tokenize(query)
        scored: List[Tuple[float, MemoryEntry]] = []
        now = datetime.now(timezone.utc)

        for k in target_kinds:
            for item in self.store.list_memory(kind=k, limit=40):
                if item.expires_at and item.expires_at <= now:
                    continue
                if not self.verify_integrity(item):
                    continue
                blob = f"{item.subject} {json.dumps(item.content)}"
                i_toks = _tokenize(blob)
                overlap = len(q_toks & i_toks) / max(1, len(q_toks | i_toks)) if q_toks and i_toks else 0.0
                score = overlap + (0.15 * item.confidence)
                if overlap > 0 or not q_toks:
                    scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        out: List[Dict[str, Any]] = []
        for s, item in scored[:limit]:
            out.append(
                {
                    "memory_id": item.memory_id,
                    "kind": item.kind.value,
                    "subject": item.subject,
                    "version": item.version,
                    "epistemic_status": item.epistemic_status,
                    "provenance": item.provenance,
                    "confidence": item.confidence,
                    "relevance": round(s, 3),
                    "content": item.content,
                    "integrity_verified": True,
                }
            )
        return out

    def record_strategy_evaluation(
        self,
        strategy_name: str,
        symbol: str,
        regime: str,
        oos_return_pct: float,
        benchmark_return_pct: float,
        oos_sharpe: float,
        trades_count: int,
        win_rate_pct: float,
        dataset_version: str = "",
    ) -> Tuple[MemoryEntry, bool, str]:
        """Records strategy OOS outcome and enforces strict promotion gate before endorsing change."""
        lift = round(oos_return_pct - benchmark_return_pct, 3)
        promotable = trades_count >= 5 and lift > 0.0 and oos_sharpe > 0.25
        rationale = (
            f"Promoted: OOS lift={lift:+.2f}%, Sharpe={oos_sharpe:.2f}, trades={trades_count}"
            if promotable
            else f"Not promoted (baseline gate): OOS lift={lift:+.2f}%, Sharpe={oos_sharpe:.2f}, trades={trades_count}"
        )
        entry = self.write(
            kind=MemoryKind.STRATEGY_PERFORMANCE,
            subject=f"{strategy_name}:{symbol}:{regime}",
            content={
                "strategy": strategy_name,
                "symbol": symbol,
                "regime": regime,
                "oos_return_pct": round(oos_return_pct, 3),
                "benchmark_return_pct": round(benchmark_return_pct, 3),
                "excess_vs_benchmark_pct": lift,
                "oos_sharpe": round(oos_sharpe, 3),
                "trades_count": int(trades_count),
                "win_rate_pct": round(win_rate_pct, 2),
                "dataset_version": dataset_version,
                "promoted": promotable,
                "promotion_note": rationale,
            },
            provenance="walk_forward_backtest",
            confidence=min(0.95, 0.35 + 0.04 * min(15, trades_count)),
            epistemic_status="HISTORICAL_SIMULATION",
        )
        return entry, promotable, rationale

    def list_entries(self, kind: Optional[MemoryKind] = None, limit: int = 50) -> List[Dict[str, Any]]:
        self.store.prune_expired_memory()
        rows = self.store.list_memory(kind=kind, limit=limit)
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "memory_id": r.memory_id,
                    "kind": r.kind.value,
                    "namespace": r.namespace,
                    "subject": r.subject,
                    "version": r.version,
                    "epistemic_status": r.epistemic_status,
                    "provenance": r.provenance,
                    "confidence": r.confidence,
                    "integrity_verified": self.verify_integrity(r),
                    "created_at": r.created_at.isoformat(),
                    "content": r.content,
                }
            )
        return out

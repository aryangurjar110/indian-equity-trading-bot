"""Chronological multi-asset TimeSlice clock eliminating future bar access."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Dict, Iterator, List, Tuple

from ..core.schemas import Bar


class EventClock:
    """Aligns multi-symbol bar series onto a strictly monotonic chronological clock."""

    def __init__(self, bars_by_symbol: Dict[str, List[Bar]]):
        self._slices: Dict[datetime, Dict[str, Bar]] = defaultdict(dict)
        for symbol, bars in bars_by_symbol.items():
            for b in bars:
                self._slices[b.timestamp][symbol] = b
        self.timestamps: List[datetime] = sorted(self._slices.keys())

    def __len__(self) -> int:
        return len(self.timestamps)

    def iter_slices(self) -> Iterator[Tuple[datetime, Dict[str, Bar]]]:
        """Yields (timestamp, symbol->Bar) pairs in strict chronological order."""
        for ts in self.timestamps:
            yield ts, self._slices[ts]

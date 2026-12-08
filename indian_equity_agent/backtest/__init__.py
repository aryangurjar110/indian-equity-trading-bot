"""Backtesting and Out-of-Sample Research Validation Package."""

from .metrics import calculate_performance_metrics
from .engine import BacktestEngine
from .research_backtest import BacktestResearchSuite, ChronologicalSplitter

__all__ = [
    "calculate_performance_metrics",
    "BacktestEngine",
    "BacktestResearchSuite",
    "ChronologicalSplitter",
]

"""Backtesting and Out-of-Sample Research Validation Package."""

from .engine import BacktestEngine
from .metrics import calculate_performance_metrics
from .research_backtest import BacktestResearchSuite, ChronologicalSplitter

__all__ = [
    "calculate_performance_metrics",
    "BacktestEngine",
    "BacktestResearchSuite",
    "ChronologicalSplitter",
]

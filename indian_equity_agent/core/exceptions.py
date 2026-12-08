"""Backward-compatible re-export of domain exceptions from `apexquant.core.exceptions`."""

from apexquant.core.exceptions import (
    BrokerConnectionError,
    DataValidationError,
    InsufficientFundsError,
    KillSwitchActiveError,
    MarketClosedError,
    ResearchIntegrityError,
    RiskViolationError,
    StaleDataError,
    TradingAgentError,
)

__all__ = [
    "BrokerConnectionError",
    "DataValidationError",
    "InsufficientFundsError",
    "KillSwitchActiveError",
    "MarketClosedError",
    "ResearchIntegrityError",
    "RiskViolationError",
    "StaleDataError",
    "TradingAgentError",
]

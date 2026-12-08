"""Explicit domain exceptions for ApexQuant quantitative research and simulation."""


class TradingAgentError(Exception):
    """Base exception for all ApexQuant errors."""


class MarketClosedError(TradingAgentError):
    """Raised when an operation requires an active market session."""


class StaleDataError(TradingAgentError):
    """Raised when market data exceeds the allowed latency threshold."""


class DataValidationError(TradingAgentError):
    """Raised when market data fails structural or causal integrity checks."""


class RiskViolationError(TradingAgentError):
    """Raised when a proposed trade or portfolio state violates deterministic risk rules."""


class KillSwitchActiveError(TradingAgentError):
    """Raised when attempting execution while the emergency kill switch is engaged."""


class InsufficientFundsError(TradingAgentError):
    """Raised when capital or liquidity is insufficient to satisfy risk/margin limits."""


class BrokerConnectionError(TradingAgentError):
    """Raised when broker communication fails repeatedly."""


class ResearchIntegrityError(TradingAgentError):
    """Raised when chronological ordering, leakage, or artifact checksum validation fails."""

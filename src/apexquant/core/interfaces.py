"""Modular architectural interfaces decoupling data, research, models, and simulation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

import numpy as np
import pandas as pd


@runtime_checkable
class MarketDataProvider(Protocol):
    """Protocol for historical and quote data acquisition backends."""

    def get_historical_bars(
        self,
        symbol: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        interval: str = "1d",
    ) -> List[Any]:
        ...

    def get_quote(self, symbol: str) -> Optional[Any]:
        ...

    def get_instrument(self, symbol: str) -> Optional[Any]:
        ...


@runtime_checkable
class FeatureTransformer(Protocol):
    """Protocol for point-in-time causal feature generators."""

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        ...


@runtime_checkable
class QuantModelProtocol(Protocol):
    """Protocol for versioned supervised/statistical forecasting models."""

    model_name: str
    model_family: str
    task_type: str
    seed: int
    feature_names: List[str]
    is_fitted: bool

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "QuantModelProtocol":
        ...

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        ...


@runtime_checkable
class BrokerAdapterProtocol(Protocol):
    """Protocol separating research simulation from brokerage execution adapters."""

    def place_order(self, order: Any) -> Any:
        ...

    def cancel_order(self, order_id: str) -> bool:
        ...

    def get_positions(self) -> Dict[str, Any]:
        ...

    def get_portfolio_state(self) -> Any:
        ...


@runtime_checkable
class AnalyticalStoreProtocol(Protocol):
    """Protocol for immutable dataset snapshot storage and analytical queries."""

    def save_dataset(self, name: str, df: pd.DataFrame, version: Optional[str] = None) -> Dict[str, Any]:
        ...

    def load_dataset(self, path: Path) -> pd.DataFrame:
        ...

    def query_dataframe(self, df: pd.DataFrame, sql_query: str, table_name: str = "dataset") -> pd.DataFrame:
        ...

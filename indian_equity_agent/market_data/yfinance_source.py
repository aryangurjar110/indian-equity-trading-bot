"""YFinance market data source for Indian Equities (NSE/BSE)."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yfinance as yf

from ..core.exceptions import DataValidationError
from ..core.models import Bar, Instrument, Tick
from .base_source import MarketDataSource
from .calendar import IndianMarketCalendar

logger = logging.getLogger("indian_equity_agent.market_data.yfinance")


class YFinanceSource(MarketDataSource):
    """Fetches NSE/BSE historical OHLCV data using yfinance."""

    def __init__(self, default_exchange: str = "NS", cache_ttl_seconds: int = 60):
        self.default_exchange = default_exchange
        self.cache_ttl_seconds = cache_ttl_seconds
        self._bars_cache: Dict[Tuple[str, str, str, str, Optional[int]], Tuple[float, List[Bar]]] = {}

    def _format_symbol(self, symbol: str) -> str:
        """Ensures symbol has appropriate exchange suffix (default .NS)."""
        clean_sym = symbol.strip().upper()
        if clean_sym.startswith("^") or clean_sym.endswith(".NS") or clean_sym.endswith(".BO"):
            return clean_sym
        return f"{clean_sym}.{self.default_exchange}"

    def get_historical_bars(
        self,
        symbol: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        interval: str = "1d",
        limit: Optional[int] = None,
        **kwargs,
    ) -> List[Bar]:
        """Fetch historical bars and convert to domain Bar models with fast TTL caching."""
        formatted_symbol = self._format_symbol(symbol)
        start_key = start_date.isoformat() if isinstance(start_date, datetime) else str(start_date)
        end_key = end_date.isoformat() if isinstance(end_date, datetime) else str(end_date)
        cache_key = (formatted_symbol, interval, start_key, end_key, limit)
        now_ts = time.time()

        if cache_key in self._bars_cache:
            cached_time, cached_bars = self._bars_cache[cache_key]
            if now_ts - cached_time < self.cache_ttl_seconds and (cached_bars or limit == 0):
                if limit is not None and limit > 0:
                    return cached_bars[-limit:]
                return cached_bars

        if end_date is None:
            end_date = IndianMarketCalendar.now_ist()
        if start_date is None:
            days_back = 7 if limit and limit <= 5 else max(30, (limit or 10) * 2)
            start_date = end_date - timedelta(days=days_back)

        # Download data
        df = yf.download(
            tickers=formatted_symbol,
            start=start_date.strftime("%Y-%m-%d"),
            end=(end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
            interval=interval,
            progress=False,
            auto_adjust=False,
        )

        if df.empty:
            # Fallback for limit=1: attempt quote snapshot to form a single bar
            if limit == 1:
                try:
                    q = self.get_quote(symbol)
                    return [
                        Bar(
                            symbol=symbol,
                            timestamp=q.timestamp,
                            open=q.last_price,
                            high=q.last_price,
                            low=q.last_price,
                            close=q.last_price,
                            volume=q.volume,
                        )
                    ]
                except Exception as exc:
                    logger.debug("Quote fallback inside get_historical_bars failed for %s: %s", symbol, exc)
            return []

        # Handle multi-index columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        bars: List[Bar] = []
        for index, row in df.iterrows():
            # Convert timestamp to IST
            ts = pd.to_datetime(index)
            if ts.tzinfo is None:
                ts = IndianMarketCalendar.to_ist(ts.to_pydatetime())
            else:
                ts = ts.tz_convert("Asia/Kolkata").to_pydatetime()

            try:
                o = float(row["Open"])
                h = float(row["High"])
                low_v = float(row["Low"])
                c = float(row["Close"])
                v = int(row["Volume"]) if not pd.isna(row["Volume"]) else 0
            except (KeyError, ValueError, TypeError):
                continue

            # Basic NaN skip
            if any(pd.isna([o, h, low_v, c])):
                continue

            bar = Bar(
                symbol=symbol,
                timestamp=ts,
                open=round(o, 2),
                high=round(h, 2),
                low=round(low_v, 2),
                close=round(c, 2),
                volume=v,
            )
            if bar.is_valid():
                bars.append(bar)

        if len(bars) >= 20:
            self._bars_cache[cache_key] = (now_ts, bars)

        if limit is not None and limit > 0:
            return bars[-limit:]

        return bars

    def get_quote(self, symbol: str) -> Tick:
        """Fetch latest quote snapshot via yfinance."""
        formatted_symbol = self._format_symbol(symbol)
        ticker = yf.Ticker(formatted_symbol)
        last_price = 0.0
        vol = 0

        try:
            fast_info = getattr(ticker, "fast_info", None)
            if fast_info:
                p = getattr(fast_info, "last_price", None)
                if p is not None:
                    last_price = float(p)
                    vol = getattr(fast_info, "last_volume", 0) or 0
        except Exception:
            last_price = 0.0

        if last_price <= 0:
            try:
                hist = ticker.history(period="1d", interval="1m")
                if not hist.empty:
                    last_price = float(hist["Close"].iloc[-1])
                    vol = int(hist["Volume"].iloc[-1])
            except Exception as exc:
                logger.debug("1m quote history lookup skipped for %s: %s", formatted_symbol, exc)

        if last_price <= 0:
            try:
                hist = ticker.history(period="5d", interval="1d")
                if not hist.empty:
                    last_price = float(hist["Close"].iloc[-1])
                    vol = int(hist["Volume"].iloc[-1])
            except Exception as exc:
                logger.debug("5d daily fallback lookup skipped for %s: %s", formatted_symbol, exc)

        if last_price <= 0:
            raise DataValidationError(f"Could not retrieve real-time quote for {symbol}")

        # YFinance does not supply reliable NSE L1 order-book depth/spread in fast_info/history.
        # Keep bid/ask/qty at 0.0 / 0 instead of fabricating synthetic spreads.
        bid = 0.0
        ask = 0.0

        return Tick(
            symbol=symbol,
            timestamp=IndianMarketCalendar.now_ist(),
            last_price=round(last_price, 2),
            bid=bid,
            ask=ask,
            bid_qty=0,
            ask_qty=0,
            volume=vol,
        )

    def get_instrument(self, symbol: str, price: Optional[float] = None) -> Instrument:
        """Fetch instrument metadata; leaves unknown circuit/sector fields unset rather than fabricating."""
        return Instrument(
            symbol=symbol,
            exchange="NSE",
            tick_size=0.05,
            lot_size=1,
            upper_circuit=0.0,
            lower_circuit=0.0,
            sector=None,
            is_tradable=True,
        )

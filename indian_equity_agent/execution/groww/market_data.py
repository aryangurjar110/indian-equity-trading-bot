"""Permitted Groww Market Data, Instrument Metadata, Historical Candles, and GrowwFeed Session Manager."""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pytz

from ...core.models import Bar, Instrument, Tick
from .orders import clean_nse_symbol
from .resilience import TokenBucketRateLimiter, execute_with_backoff

logger = logging.getLogger("indian_equity_agent.execution.groww.market_data")
IST = pytz.timezone("Asia/Kolkata")


def _f(val: Any, default: float = 0.0) -> float:
    try:
        return default if val is None else float(val)
    except (ValueError, TypeError):
        return default


def _i(val: Any, default: int = 0) -> int:
    try:
        return default if val is None else int(float(val))
    except (ValueError, TypeError):
        return default


def _parse_ist_timestamp(raw_ts: Any) -> datetime:
    if isinstance(raw_ts, datetime):
        return raw_ts.astimezone(IST) if raw_ts.tzinfo else IST.localize(raw_ts)
    if isinstance(raw_ts, (int, float)):
        sec = float(raw_ts) / 1000.0 if float(raw_ts) > 1e12 else float(raw_ts)
        return datetime.fromtimestamp(sec, tz=IST)
    if isinstance(raw_ts, str):
        clean = raw_ts.strip()
        try:
            dt = datetime.fromisoformat(clean.replace("Z", "+00:00"))
            return dt.astimezone(IST) if dt.tzinfo else IST.localize(dt)
        except ValueError:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                return IST.localize(datetime.strptime(clean, fmt))
            except ValueError:
                continue
    return datetime.now(IST)


class GrowwMarketDataAdapter:
    """Rate-limited wrapper over official GrowwAPI market data, quote, candle, and instrument endpoints."""

    def __init__(
        self,
        get_client_fn: Callable[[], Optional[Any]],
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        instrument_ttl_seconds: float = 3600.0,
        quote_ttl_seconds: float = 2.0,
    ) -> None:
        self._get_client = get_client_fn
        self._rate_limiter = rate_limiter or TokenBucketRateLimiter(max_ops_per_second=8.0)
        self._instrument_ttl = float(instrument_ttl_seconds)
        self._quote_ttl = float(quote_ttl_seconds)
        self._instrument_cache: Dict[str, Tuple[float, Instrument]] = {}
        self._quote_cache: Dict[str, Tuple[float, Tick, Dict[str, Any]]] = {}

    def get_instrument(self, symbol: str, exchange: str = "NSE") -> Optional[Instrument]:
        """Fetches exchange instrument specifications (tick size, lot size, tradability)."""
        sym = clean_nse_symbol(symbol)
        exch = (exchange or "NSE").upper()
        cache_key = f"{exch}:{sym}"
        now_ts = time.time()
        cached = self._instrument_cache.get(cache_key)
        if cached and (now_ts - cached[0] < self._instrument_ttl):
            return cached[1]

        client = self._get_client()
        if not client:
            return cached[1] if cached else None

        try:
            raw = execute_with_backoff(
                lambda: client.get_instrument_by_exchange_and_trading_symbol(exchange=exch, trading_symbol=sym),
                rate_limiter=self._rate_limiter,
                max_retries=1,
            )
            if not isinstance(raw, dict):
                return None
            tick_sz = _f(raw.get("tick_size") or raw.get("tickSize"), 0.05) or 0.05
            lot_sz = max(1, _i(raw.get("lot_size") or raw.get("lotSize"), 1))
            buy_ok = bool(raw.get("buy_allowed", 1))
            sell_ok = bool(raw.get("sell_allowed", 1))
            inst = Instrument(
                symbol=sym,
                exchange=exch,
                tick_size=tick_sz,
                lot_size=lot_sz,
                upper_circuit=_f(raw.get("upper_circuit_limit") or raw.get("upper_circuit"), 0.0),
                lower_circuit=_f(raw.get("lower_circuit_limit") or raw.get("lower_circuit"), 0.0),
                sector=str(raw.get("segment") or "CASH"),
                is_tradable=bool(buy_ok or sell_ok),
            )
            self._instrument_cache[cache_key] = (now_ts, inst)
            return inst
        except Exception as exc:
            logger.debug("Groww get_instrument lookup skipped for %s: %s", cache_key, exc)
            return cached[1] if cached else None

    def get_quote(self, symbol: str, exchange: str = "NSE", segment: str = "CASH") -> Tuple[Optional[Tick], Dict[str, Any]]:
        """Fetches real-time quote, L1 depth, OHLC, and exchange circuit bounds from GrowwAPI."""
        sym = clean_nse_symbol(symbol)
        exch = (exchange or "NSE").upper()
        seg = (segment or "CASH").upper()
        cache_key = f"{exch}:{seg}:{sym}"
        now_ts = time.time()
        cached = self._quote_cache.get(cache_key)
        if cached and (now_ts - cached[0] < self._quote_ttl):
            return cached[1], cached[2]

        client = self._get_client()
        if not client:
            return None, {"status": "DISCONNECTED", "message": "Groww client not authenticated."}

        raw = execute_with_backoff(
            lambda: client.get_quote(trading_symbol=sym, exchange=exch, segment=seg, timeout=10),
            rate_limiter=self._rate_limiter,
            max_retries=2,
        )
        if not isinstance(raw, dict):
            return None, {"status": "EMPTY_RESPONSE"}

        raw_depth = raw.get("depth")
        depth = raw_depth if isinstance(raw_depth, dict) else {}
        raw_buy_book = depth.get("buy")
        raw_sell_book = depth.get("sell")
        buy_book = raw_buy_book if isinstance(raw_buy_book, list) else []
        sell_book = raw_sell_book if isinstance(raw_sell_book, list) else []
        best_bid = _f(buy_book[0].get("price")) if buy_book and isinstance(buy_book[0], dict) else _f(raw.get("bid_price"))
        best_ask = _f(sell_book[0].get("price")) if sell_book and isinstance(sell_book[0], dict) else _f(raw.get("offer_price") or raw.get("ask_price"))
        bid_qty = _i(buy_book[0].get("quantity")) if buy_book and isinstance(buy_book[0], dict) else _i(raw.get("bid_quantity"))
        ask_qty = _i(sell_book[0].get("quantity")) if sell_book and isinstance(sell_book[0], dict) else _i(raw.get("offer_quantity") or raw.get("ask_quantity"))

        ltp = _f(raw.get("last_price") or raw.get("ltp") or raw.get("close"))
        if ltp <= 0:
            return None, {"status": "INVALID_QUOTE", "raw": raw}

        ts = _parse_ist_timestamp(raw.get("last_trade_time") or raw.get("timestamp"))
        tick = Tick(
            symbol=sym,
            timestamp=ts,
            last_price=ltp,
            bid=best_bid,
            ask=best_ask,
            bid_qty=bid_qty,
            ask_qty=ask_qty,
            volume=_i(raw.get("volume")),
        )
        raw_ohlc = raw.get("ohlc")
        ohlc = raw_ohlc if isinstance(raw_ohlc, dict) else {}
        upper_c = _f(raw.get("upper_circuit_limit") or raw.get("upper_circuit"))
        lower_c = _f(raw.get("lower_circuit_limit") or raw.get("lower_circuit"))

        # Keep cached instrument circuit limits fresh automatically from quote responses
        if upper_c > 0 or lower_c > 0:
            prev_inst = self._instrument_cache.get(f"{exch}:{sym}")
            base_inst = prev_inst[1] if prev_inst else Instrument(symbol=sym, exchange=exch)
            self._instrument_cache[f"{exch}:{sym}"] = (
                now_ts,
                base_inst.model_copy(update={"upper_circuit": upper_c, "lower_circuit": lower_c}),
            )

        meta = {
            "status": "OK",
            "data_source_type": "OBSERVED_MARKET_DATA",
            "provider": "groww_api",
            "symbol": sym,
            "exchange": exch,
            "last_price": ltp,
            "open": _f(ohlc.get("open")),
            "high": _f(ohlc.get("high")),
            "low": _f(ohlc.get("low")),
            "close": _f(ohlc.get("close")),
            "volume": _i(raw.get("volume")),
            "upper_circuit_limit": upper_c,
            "lower_circuit_limit": lower_c,
            "day_change_pct": _f(raw.get("day_change_perc")),
            "timestamp_ist": ts.isoformat(),
        }
        self._quote_cache[cache_key] = (now_ts, tick, meta)
        return tick, meta

    def get_ltp_batch(self, symbols: Sequence[str], exchange: str = "NSE", segment: str = "CASH") -> Dict[str, float]:
        """Batch-fetches LTPs for up to 50 NSE symbols per call."""
        client = self._get_client()
        if not client or not symbols:
            return {}
        exch = (exchange or "NSE").upper()
        seg = (segment or "CASH").upper()
        formatted = tuple(f"{exch}_{clean_nse_symbol(s)}" for s in symbols if clean_nse_symbol(s))
        if not formatted:
            return {}
        raw = execute_with_backoff(
            lambda: client.get_ltp(exchange_trading_symbols=formatted, segment=seg, timeout=10),
            rate_limiter=self._rate_limiter,
            max_retries=1,
        )
        out: Dict[str, float] = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                sym_clean = str(k).replace(f"{exch}_", "").replace(f"{exch}:", "").strip().upper()
                val = _f(v.get("ltp") if isinstance(v, dict) else v, 0.0)
                if sym_clean and val > 0:
                    out[sym_clean] = val
        return out

    def get_ohlc_batch(self, symbols: Sequence[str], exchange: str = "NSE", segment: str = "CASH") -> Dict[str, Dict[str, float]]:
        """Batch-fetches daily OHLC dicts for permitted Groww instruments."""
        client = self._get_client()
        if not client or not symbols:
            return {}
        exch = (exchange or "NSE").upper()
        seg = (segment or "CASH").upper()
        formatted = tuple(f"{exch}_{clean_nse_symbol(s)}" for s in symbols if clean_nse_symbol(s))
        raw = execute_with_backoff(
            lambda: client.get_ohlc(exchange_trading_symbols=formatted, segment=seg, timeout=10),
            rate_limiter=self._rate_limiter,
            max_retries=1,
        )
        out: Dict[str, Dict[str, float]] = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                sym_clean = str(k).replace(f"{exch}_", "").replace(f"{exch}:", "").strip().upper()
                if isinstance(v, dict):
                    out[sym_clean] = {
                        "open": _f(v.get("open")),
                        "high": _f(v.get("high")),
                        "low": _f(v.get("low")),
                        "close": _f(v.get("close")),
                    }
        return out

    def get_historical_candles(
        self,
        symbol: str,
        start_time: str,
        end_time: str,
        interval_minutes: int = 1440,
        exchange: str = "NSE",
        segment: str = "CASH",
    ) -> List[Bar]:
        """Fetches historical OHLCV bars from GrowwAPI and filters invalid/empty rows cleanly."""
        client = self._get_client()
        if not client:
            return []
        sym = clean_nse_symbol(symbol)
        exch = (exchange or "NSE").upper()
        seg = (segment or "CASH").upper()

        raw = execute_with_backoff(
            lambda: client.get_historical_candle_data(
                trading_symbol=sym,
                exchange=exch,
                segment=seg,
                start_time=start_time,
                end_time=end_time,
                interval_in_minutes=interval_minutes,
                timeout=15,
            ),
            rate_limiter=self._rate_limiter,
            max_retries=2,
        )
        candles = raw.get("candles", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        bars: List[Bar] = []
        for row in candles:
            if isinstance(row, (list, tuple)) and len(row) >= 6:
                bar = Bar(
                    symbol=sym,
                    timestamp=_parse_ist_timestamp(row[0]),
                    open=_f(row[1]),
                    high=_f(row[2]),
                    low=_f(row[3]),
                    close=_f(row[4]),
                    volume=max(0, _i(row[5])),
                    oi=_i(row[6]) if len(row) > 6 else 0,
                )
                if bar.is_valid():
                    bars.append(bar)
            elif isinstance(row, dict):
                bar = Bar(
                    symbol=sym,
                    timestamp=_parse_ist_timestamp(row.get("timestamp") or row.get("time")),
                    open=_f(row.get("open")),
                    high=_f(row.get("high")),
                    low=_f(row.get("low")),
                    close=_f(row.get("close")),
                    volume=max(0, _i(row.get("volume"))),
                )
                if bar.is_valid():
                    bars.append(bar)
        bars.sort(key=lambda b: b.timestamp)
        return bars


class GrowwFeedSessionManager:
    """Managed wrapper around growwapi.GrowwFeed websocket client with safe lazy startup/teardown."""

    def __init__(self, get_client_fn: Callable[[], Optional[Any]]) -> None:
        self._get_client = get_client_fn
        self._feed: Optional[Any] = None
        self._subscribed_symbols: List[str] = []

    def is_connected(self) -> bool:
        return self._feed is not None

    def start(self) -> bool:
        client = self._get_client()
        if not client:
            return False
        if self._feed is not None:
            return True
        try:
            from growwapi import GrowwFeed

            self._feed = GrowwFeed(client)
            return True
        except Exception as exc:
            logger.warning("Could not initialize GrowwFeed websocket session: %s", exc)
            self._feed = None
            return False

    def subscribe_equity_order_updates(self, callback: Optional[Callable[[Any], None]] = None) -> bool:
        if not self._feed and not self.start():
            return False
        try:
            self._feed.subscribe_equity_order_updates(on_data_received=callback)  # type: ignore[union-attr]
            return True
        except Exception as exc:
            logger.warning("GrowwFeed order update subscription notice: %s", exc)
            return False

    def close(self) -> None:
        self._feed = None
        self._subscribed_symbols.clear()

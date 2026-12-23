"""Shared checks for exchange event time, price identity and executable depth."""
from datetime import datetime, timezone
import math

MAX_SPREAD_PCT = 0.8


def checked_quote(quote: dict, symbol: str, *, max_age: float, book: bool = False,
                  now: datetime | None = None) -> tuple[float, float]:
    """Return (last trade price, age in seconds). Reject invalid or stale snapshots."""
    if not isinstance(quote, dict) or str(quote.get("symbol", "")).upper() != symbol.upper():
        raise ValueError("Quote symbol mismatch")
    if quote.get("price_source") == "previous_close":
        raise ValueError("No last trade price")
    current = now or datetime.now(timezone.utc)
    if not math.isfinite(max_age) or max_age <= 0:
        raise ValueError("Invalid maximum quote age")

    def age_of(timestamp):
        ts = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            raise ValueError("Missing exchange timezone")
        age = (current - ts).total_seconds()
        if age < -2 or age > max_age:
            raise ValueError("Stale or future quote")
        return max(0.0, age)

    def positive(field):
        value = quote.get(field)
        if isinstance(value, bool) or value is None:
            raise ValueError(f"Missing {field}")
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {field}")
        return value

    price = positive("ltp")
    age = age_of(quote.get("last_trade_at") or quote.get("timestamp"))
    if book:
        if quote.get("quote_updated_at"):
            age_of(quote["quote_updated_at"])
        bid, ask = positive("best_bid"), positive("best_ask")
        positive("bid_qty")
        positive("ask_qty")
        if ask <= bid or (ask - bid) * 100 / price > MAX_SPREAD_PCT:
            raise ValueError("Crossed, locked or wide spread")
    return price, age

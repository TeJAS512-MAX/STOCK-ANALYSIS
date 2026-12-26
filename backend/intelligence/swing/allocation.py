"""Equal-weight swing entries sized against whole-share round-trip costs."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class EntryCandidate:
    index: int
    sector: str
    close: float
    forecast: float
    liquidity_cap: float = math.inf
    size_multiplier: float = 1.0


def allocate_swing_entries(
    candidates: list[EntryCandidate],
    *,
    tranche_budget: float,
    position_cap: float,
    slots: int,
    held_sectors: list[str],
    sector_limit: int,
    edge_buffer: float,
    slippage_bps: float,
) -> tuple[dict[int, float], int, int]:
    """Find the broadest affordable basket in forecast order, leaving spare cash idle.

    The signal close is only a preview. Recheck at the actual fill after gap and
    quantity constraints. Count each rejection at most once at the maximum size.
    """
    from intelligence.swing_alpha import compute_swing_trade_cost_inr

    if min(slots, tranche_budget, position_cap) <= 0:
        return {}, 0, 0
    held = Counter(held_sectors)
    available = []
    unaffordable = blocked = 0
    slip = 1.0 + slippage_bps / 10_000.0

    def budget_for(c: EntryCandidate, count: int) -> float:
        budget = min(position_cap, tranche_budget / count)
        return min(c.liquidity_cap, budget * min(c.size_multiplier, 1.0))

    def qualifies(c: EntryCandidate, budget: float) -> bool:
        price = c.close * slip
        value = int(budget / price) * price
        if value <= 0 or c.forecast <= edge_buffer:
            return False
        cost = compute_swing_trade_cost_inr(value, slippage_bps=slippage_bps)
        return c.forecast >= cost["total_cost_pct"] + edge_buffer

    for item in candidates:
        if held[item.sector] >= sector_limit:
            continue
        limit = budget_for(item, 1)
        if not math.isfinite(item.close) or not 0 < item.close * slip <= limit:
            unaffordable += 1
        elif not math.isfinite(item.forecast) or not qualifies(item, limit):
            blocked += 1
        else:
            available.append(item)

    for count in range(min(slots, len(available)), 0, -1):
        selected = {}
        sectors = held.copy()
        for item in available:
            if sectors[item.sector] >= sector_limit:
                continue
            budget = budget_for(item, count)
            if count == 1 or qualifies(item, budget):
                selected[item.index] = budget
                sectors[item.sector] += 1
            if len(selected) == count:
                return selected, unaffordable, blocked
    return {}, unaffordable, blocked

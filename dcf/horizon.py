"""
Forecast horizon.

The explicit forecast period must be long enough for the firm to reach a steady
state before the terminal value takes over. Terminal value is computed on a
perpetual growth rate of about 2.5%, so a firm still growing well above that
when the explicit period ends has its remaining excess growth discarded, and
the valuation is biased downward. The horizon is therefore not a presentational
choice but an assumption with a direction.


THE PUBLIC RULE, AND WHY IT CANNOT SURVIVE THE EXTENSION
--------------------------------------------------------
The baseline engine buckets the horizon on market capitalisation, on the
reasoning that larger firms tend to have more durable competitive positions and
therefore longer runways. The rule is defensible as a heuristic but weak as
theory: what determines how long a forecast must run is how far the firm is
from steady state, not how highly the market values it.

For an unlisted firm the rule is not merely weak, it is unavailable. There is
no market capitalisation. Something must replace it, and the substitution is
itself part of what the information-ablation experiment measures: losing the
market value means losing the rule that used it.


THE REPLACEMENT
---------------
Revenue scale, with thresholds calibrated to produce horizons close to those
the market-cap rule would have produced for the same firms. The calibration
rests on the observed price-to-sales multiple of the listed universe, roughly
three times at the median, and is an assumption of this framework rather than a
published figure. It is recorded in the provenance output.

Calibrating the proxy to match rather than to improve is deliberate. The point
of Experiment A is to isolate the cost of losing market observables; if the
replacement rule were also *better*, the measured effect would confound the two
changes. A more theoretically grounded horizon rule - driven by the size of the
gap between current and terminal growth, and by the speed at which competitive
advantage erodes - is a genuine improvement and belongs in future work, not
here.

The growth-based extensions apply identically under both rules. They are the
part of the existing logic that is actually grounded: a firm growing at 20%
cannot reach 2.5% in ten years without an implausibly abrupt fade.

Reference for the underlying concern: Koller, Goedhart & Wessels, on the
relationship between growth, return on invested capital and the length of the
competitive-advantage period.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger(__name__)

# Market capitalisation buckets. The published baseline rule; frozen.
MCAP_VERY_LARGE = 500e9
MCAP_LARGE = 50e9

# Revenue buckets. Proxies for the two market-cap thresholds above, calibrated
# on a price-to-sales multiple of roughly 3x. An assumption of this framework.
REVENUE_VERY_LARGE = 150e9
REVENUE_LARGE = 15e9

REVENUE_PROXY_NOTE = (
    "Revenue thresholds of $150bn and $15bn are proxies for the $500bn and "
    "$50bn market-cap buckets of the baseline rule, calibrated on a median "
    "price-to-sales multiple of approximately 3x. The calibration is an "
    "assumption of this framework, not a published figure."
)

YEARS_VERY_LARGE = 15
YEARS_LARGE = 12
YEARS_BASE = 10

# Growth-based extensions, applied under both rules.
GROWTH_EXTEND_1 = (0.10, 15)   # at or above 10% growth, at least 15 years
GROWTH_EXTEND_2 = (0.20, 18)   # at or above 20% growth, at least 18 years


@dataclass(frozen=True)
class HorizonDecision:
    years: int
    basis: str              # how the base bucket was chosen
    growth_extended: bool   # whether a growth rule raised it
    scale_value: Optional[float] = None

    def describe(self) -> str:
        return (f"{self.years}y basis={self.basis}"
                + (" growth_extended" if self.growth_extended else ""))


def _apply_growth_extensions(base_years: int, start_growth: float) -> tuple[int, bool]:
    years = base_years
    for threshold, minimum in (GROWTH_EXTEND_1, GROWTH_EXTEND_2):
        if start_growth >= threshold:
            years = max(years, minimum)
    return years, years > base_years


def horizon_from_market_cap(market_cap: float, start_growth: float) -> HorizonDecision:
    """
    The baseline rule. Behaviour is identical to the frozen v2.0 engine and
    must stay that way: the S&P 500 batch anchoring Chapter 5 was produced
    with it.
    """
    if market_cap >= MCAP_VERY_LARGE:
        base = YEARS_VERY_LARGE
    elif market_cap >= MCAP_LARGE:
        base = YEARS_LARGE
    else:
        base = YEARS_BASE

    years, extended = _apply_growth_extensions(base, start_growth)
    return HorizonDecision(years=years, basis=f"market_cap:{market_cap:.3g}",
                           growth_extended=extended, scale_value=market_cap)


def horizon_from_revenue(revenue: float, start_growth: float) -> HorizonDecision:
    """
    The blind-mode rule. Same shape as the baseline, with revenue standing in
    for market capitalisation.

    A firm with no revenue - pre-revenue, or a statement parse that found none
    - falls to the base horizon rather than raising. Ten years of explicit
    forecast for a company whose scale cannot be measured is the least
    assuming choice available, and the basis string records that the scale was
    missing so a reader can see it happened.
    """
    if revenue is None or revenue <= 0:
        years, extended = _apply_growth_extensions(YEARS_BASE, start_growth)
        log.warning("Horizon: revenue unavailable or non-positive; using base %dy",
                    YEARS_BASE)
        return HorizonDecision(years=years, basis="revenue_unavailable->base",
                               growth_extended=extended)

    if revenue >= REVENUE_VERY_LARGE:
        base = YEARS_VERY_LARGE
    elif revenue >= REVENUE_LARGE:
        base = YEARS_LARGE
    else:
        base = YEARS_BASE

    years, extended = _apply_growth_extensions(base, start_growth)
    return HorizonDecision(years=years, basis=f"revenue_proxy:{revenue:.3g}",
                           growth_extended=extended, scale_value=revenue)


def resolve_horizon(
    *,
    basis: str,
    start_growth: float,
    market_cap: Optional[float] = None,
    revenue: Optional[float] = None,
) -> HorizonDecision:
    """
    Dispatch to the rule named by `basis`, which comes from the mode's policy
    set (see modes.py).

    Raises when the quantity the chosen rule needs is absent, rather than
    silently falling back to the other rule. In a blind run, reaching for the
    market capitalisation is exactly the leak the experiment exists to
    prevent, so it should fail loudly rather than quietly produce a number.
    """
    if basis == "market_cap":
        if market_cap is None:
            raise ValueError("horizon basis 'market_cap' requires a market capitalisation")
        return horizon_from_market_cap(market_cap, start_growth)

    if basis == "revenue":
        return horizon_from_revenue(revenue if revenue is not None else 0.0, start_growth)

    raise ValueError(f"Unknown horizon basis {basis!r}; expected 'market_cap' or 'revenue'")
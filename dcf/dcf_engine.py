from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from dcf.forecasting import ForecastYear, terminal_value_stable_growth
from dcf.types import (
    CapitalStructure,
    DcfAssumptions,
    DcfResult,
    ForecastFcff,
    ShareCount,
)


def _discount_factor(rate: float, t: float) -> float:
    return (1.0 + rate) ** t


def _present_value(amount: float, rate: float, t: float) -> float:
    return amount / _discount_factor(rate, t)


def _flow_time(t: int, mid_year: bool) -> float:
    """
    Timing of the year-t cash flow.

    Year-end convention treats each year's FCFF as arriving on the last day of
    the year; the mid-year convention recognises that cash accrues throughout
    the year and discounts it as if received at mid-point (t − 0.5). The latter
    is standard in practitioner models (McKinsey; Deloitte/Big-4 practice) and
    raises present values modestly relative to year-end.
    """
    return t - 0.5 if mid_year else float(t)


def _terminal_time(n: int, mid_year: bool) -> float:
    """
    Discounting point for the terminal value.

    TV(n) = FCFF(n+1) / (WACC − g) values, at time n, a perpetuity whose first
    flow arrives at n+1 (year-end). Under the mid-year convention the first
    perpetuity flow arrives at n+0.5, so the terminal value at time n is worth
    (1+WACC)^0.5 more; equivalently, discount TV over (n − 0.5) periods. This
    keeps the explicit period and the perpetuity on the same timing basis.
    """
    return n - 0.5 if mid_year else float(n)


def _terminal_value_gordon(last_fcff: float, wacc: float, g: float) -> float:
    """Gordon Growth terminal value: TV = FCFF₍ₙ₊₁₎ / (WACC − g)."""
    if wacc <= g:
        raise ValueError("WACC must be greater than terminal growth.")
    return last_fcff * (1.0 + g) / (wacc - g)


def _tv_share(pv_terminal: float, enterprise_value: float) -> Optional[float]:
    if enterprise_value == 0:
        return None
    return pv_terminal / enterprise_value


def run_dcf(
    forecast: ForecastFcff,
    assumptions: DcfAssumptions,
    capital_structure: CapitalStructure,
    shares: ShareCount,
    *,
    mid_year: bool = True,
) -> DcfResult:
    """Simple FCFF DCF with Gordon Growth terminal value."""
    if assumptions.forecast_years <= 0:
        raise ValueError("forecast_years must be positive.")
    if len(forecast.fcff) != assumptions.forecast_years:
        raise ValueError("Forecast length must equal forecast_years.")
    if shares.diluted_shares <= 0:
        raise ValueError("diluted_shares must be positive.")

    pv_explicit = sum(
        _present_value(fcff, assumptions.wacc, _flow_time(t, mid_year))
        for t, fcff in enumerate(forecast.fcff, start=1)
    )

    tv = _terminal_value_gordon(forecast.fcff[-1], assumptions.wacc, assumptions.terminal_growth)
    pv_terminal = _present_value(tv, assumptions.wacc,
                                 _terminal_time(assumptions.forecast_years, mid_year))
    enterprise_value = pv_explicit + pv_terminal

    equity_value = (
        enterprise_value
        + capital_structure.cash_and_equivalents
        - capital_structure.total_debt
        - capital_structure.minority_interest
        - capital_structure.preferred_equity
    )

    return DcfResult(
        enterprise_value=enterprise_value,
        equity_value=equity_value,
        intrinsic_price_per_share=equity_value / shares.diluted_shares,
        pv_of_explicit_period=pv_explicit,
        pv_of_terminal_value=pv_terminal,
        terminal_value_share=_tv_share(pv_terminal, enterprise_value),
        discounting_convention="mid_year" if mid_year else "year_end",
    )


# ---------------------------------------------------------------------------
# Operating-model DCF (ROIC-consistent terminal value)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OperatingForecast:
    """Rich forecast: revenue, margins, NOPAT, reinvestment, FCFF per year."""
    years: List[ForecastYear]


def run_dcf_from_operating_forecast(
    op_forecast: OperatingForecast,
    assumptions: DcfAssumptions,
    terminal_roic: float,
    capital_structure: CapitalStructure,
    shares: ShareCount,
    *,
    terminal_tax_rate: Optional[float] = None,
    mid_year: bool = True,
) -> DcfResult:
    """
    Full operating-model DCF with ROIC-consistent terminal value:
      TV = NOPAT₍ₙ₊₁₎ × (1 − g/ROIC) / (WACC − g)

    `terminal_tax_rate`, when given, recomputes NOPAT₍ₙ₊₁₎ from EBIT₍ₙ₎ at the
    marginal rate. `mid_year` selects the discounting convention.
    """
    if assumptions.forecast_years <= 0:
        raise ValueError("forecast_years must be positive.")
    if shares.diluted_shares <= 0:
        raise ValueError("diluted_shares must be positive.")
    if len(op_forecast.years) != assumptions.forecast_years:
        raise ValueError("Operating forecast length must match forecast_years.")

    n = assumptions.forecast_years

    # 1) PV of explicit period
    pv_explicit = sum(
        _present_value(y.fcff, assumptions.wacc, _flow_time(t, mid_year))
        for t, y in enumerate(op_forecast.years, start=1)
    )

    # 2) Terminal value (at marginal tax rate when supplied)
    last = op_forecast.years[-1]
    tv_at_n = terminal_value_stable_growth(
        last_year_nopat=last.nopat,
        wacc=assumptions.wacc,
        stable_growth=assumptions.terminal_growth,
        terminal_roic=terminal_roic,
        last_year_ebit=last.ebit if terminal_tax_rate is not None else None,
        terminal_tax_rate=terminal_tax_rate,
    )
    pv_terminal = _present_value(tv_at_n, assumptions.wacc, _terminal_time(n, mid_year))

    # 3) Enterprise → Equity → Price
    enterprise_value = pv_explicit + pv_terminal
    equity_value = (
        enterprise_value
        + capital_structure.cash_and_equivalents
        - capital_structure.total_debt
        - capital_structure.minority_interest
        - capital_structure.preferred_equity
    )

    return DcfResult(
        enterprise_value=enterprise_value,
        equity_value=equity_value,
        intrinsic_price_per_share=equity_value / shares.diluted_shares,
        pv_of_explicit_period=pv_explicit,
        pv_of_terminal_value=pv_terminal,
        terminal_value_share=_tv_share(pv_terminal, enterprise_value),
        discounting_convention="mid_year" if mid_year else "year_end",
    )

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class ForecastAssumptions:
    years: int
    start_revenue_growth: float
    stable_growth: float
    start_operating_margin: float
    terminal_operating_margin: float
    sales_to_capital: Optional[float] = None
    fallback_reinvestment_rate: float = 0.20
    terminal_roic: float = 0.12
    # Effective tax rate in the base year (applies to year 1 and converges
    # toward `terminal_tax_rate` across the horizon).
    tax_rate: float = 0.21
    # Marginal (statutory) tax rate the firm converges to. When None, the
    # effective rate is held constant — the pre-correction behaviour.
    terminal_tax_rate: Optional[float] = None
    # ROIC used to derive the year-by-year fundamental reinvestment floor
    # (g_t / ROIC). When None, the flat fallback_reinvestment_rate is used
    # for every year of the explicit period.
    reinvestment_roic: Optional[float] = None


@dataclass(frozen=True)
class ForecastYear:
    year: int
    revenue: float
    op_margin: float
    ebit: float
    tax_rate: float
    nopat: float
    reinvestment: float
    reinvestment_rate: float
    fcff: float


def _linear_converge(start: float, end: float, t: int, n: int) -> float:
    if n <= 1:
        return end
    w = (t - 1) / (n - 1)
    return start + w * (end - start)


def build_operating_forecast(
    base_revenue: float,
    assumptions: ForecastAssumptions,
) -> List[ForecastYear]:
    """
    Build a multi-year operating forecast:
      - Revenue grows along a linear-convergence path (start_g → stable_g)
      - Margins converge from current to terminal
      - Tax rate converges from effective to marginal (Damodaran, ch. 9)
      - Reinvestment via sales-to-capital ratio (preferred) or NOPAT fallback
      - FCFF = NOPAT − Reinvestment
    """
    out: List[ForecastYear] = []
    revenue = base_revenue
    tax_end = (assumptions.terminal_tax_rate
               if assumptions.terminal_tax_rate is not None
               else assumptions.tax_rate)

    for t in range(1, assumptions.years + 1):
        g_t = _linear_converge(assumptions.start_revenue_growth, assumptions.stable_growth,
                               t, assumptions.years)
        margin_t = _linear_converge(assumptions.start_operating_margin, assumptions.terminal_operating_margin,
                                    t, assumptions.years)
        # Tax path: a temporarily low (or high) effective rate is not assumed
        # to persist. It converges to the statutory rate by the final year,
        # so that the terminal value is computed at the marginal rate.
        tax_t = _linear_converge(assumptions.tax_rate, tax_end, t, assumptions.years)

        revenue_next = revenue * (1.0 + g_t)
        delta_rev = revenue_next - revenue

        ebit = revenue_next * margin_t
        nopat = ebit * (1.0 - tax_t)

        if assumptions.sales_to_capital and assumptions.sales_to_capital > 0:
            # Sales-to-capital is Damodaran's preferred estimator for the
            # explicit period and is used on its own when available. It scales
            # with revenue growth, so required reinvestment fades as growth
            # fades — the economically correct behaviour.
            #
            # The historical floor is deliberately NOT applied here. It was
            # briefly combined via max() and the effect was perverse: a firm in
            # a temporary investment surge (e.g. MSFT's AI capital expenditure,
            # 53% of NOPAT) had that surge locked in as a perpetual minimum,
            # valuing it as though the buildout continued at 2.5% terminal
            # growth. Historical reinvestment mixes maintenance and growth
            # capital; only the former persists, and the S2C path already
            # captures the latter. The floor therefore governs only when S2C
            # is unavailable (see the else branch).
            reinvestment = max(0.0, delta_rev / assumptions.sales_to_capital)
            reinv_rate_t = (reinvestment / nopat) if nopat > 0 else 0.0
        else:
            # Fundamental relationship applied PER YEAR: a firm growing at g_t
            # while earning ROIC on new capital must reinvest g_t / ROIC of its
            # operating profit. Because g_t fades toward stable growth, so does
            # the required reinvestment. The historically observed rate acts as
            # a floor, capturing maintenance capital expenditure that persists
            # even when growth slows.
            reinv_rate_t = assumptions.fallback_reinvestment_rate
            if assumptions.reinvestment_roic and assumptions.reinvestment_roic > 0:
                fundamental_t = g_t / assumptions.reinvestment_roic
                reinv_rate_t = max(assumptions.fallback_reinvestment_rate, fundamental_t)
            reinv_rate_t = min(max(reinv_rate_t, 0.0), 0.90)
            reinvestment = max(0.0, nopat * reinv_rate_t)

        fcff = nopat - reinvestment

        out.append(ForecastYear(
            year=t, revenue=revenue_next, op_margin=margin_t,
            ebit=ebit, tax_rate=tax_t, nopat=nopat, reinvestment=reinvestment,
            reinvestment_rate=reinv_rate_t, fcff=fcff,
        ))

        revenue = revenue_next

    return out


def terminal_value_stable_growth(
    last_year_nopat: Optional[float],
    wacc: float,
    stable_growth: float,
    terminal_roic: float,
    *,
    last_year_ebit: Optional[float] = None,
    terminal_tax_rate: Optional[float] = None,
) -> float:
    """
    ROIC-consistent terminal value:
      Reinvestment Rate = g / ROIC
      NOPAT₍ₙ₊₁₎ = EBIT₍ₙ₎ × (1 + g) × (1 − T_marginal)      [preferred]
                 = NOPAT₍ₙ₎ × (1 + g)                       [fallback]
      FCFF₍ₙ₊₁₎ = NOPAT₍ₙ₊₁₎ × (1 − g/ROIC)
      TV = FCFF₍ₙ₊₁₎ / (WACC − g)

    When `last_year_ebit` and `terminal_tax_rate` are supplied, the terminal
    NOPAT is recomputed at the marginal tax rate — a firm's temporarily low
    effective rate must not be capitalised into perpetuity.
    """
    if wacc <= stable_growth:
        raise ValueError(f"WACC ({wacc:.4f}) must exceed terminal g ({stable_growth:.4f}).")
    if terminal_roic <= stable_growth:
        raise ValueError(f"Terminal ROIC ({terminal_roic:.4f}) must exceed terminal g ({stable_growth:.4f}).")

    if last_year_ebit is not None and terminal_tax_rate is not None:
        nopat_next = last_year_ebit * (1.0 + stable_growth) * (1.0 - terminal_tax_rate)
    elif last_year_nopat is not None:
        nopat_next = last_year_nopat * (1.0 + stable_growth)
    else:
        raise ValueError("Provide last_year_nopat or (last_year_ebit and terminal_tax_rate).")

    reinvestment_rate = stable_growth / terminal_roic
    fcff_next = nopat_next * (1.0 - reinvestment_rate)

    return fcff_next / (wacc - stable_growth)
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from dcf.credit_rating import pre_tax_cost_of_debt, SyntheticRating
from dcf.horizon import resolve_horizon
from dcf.industry_data import industry_sales_to_capital
from dcf.modes import SizeBasis

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AutoAssumptions:
    forecast_years: int
    start_revenue_growth: float
    terminal_growth: float
    terminal_roic: float
    terminal_operating_margin: float
    fallback_reinvestment_rate: float
    rd_pre_tax: float
    current_roic: Optional[float]
    invested_capital_est: Optional[float]
    # --- provenance: how each automated choice was reached ---
    # How the reinvestment actually applied in the forecast was determined.
    #
    # The previous single field conflated two separate things: which rule the
    # forecast used, and what the fallback rule would have produced had it been
    # needed. In the public v5 run all 417 companies resolved a positive
    # sales-to-capital ratio and therefore took the S2C path, yet 312 records
    # reported "historical_floor" - describing a floor that was computed but
    # never governed the result. Anyone reading the output would conclude the
    # forecast rested on historical reinvestment when it did not.
    #
    # Split into three:
    #   reinvestment_method  which rule governed  ("sales_to_capital" |
    #                        "fundamental_g_over_roic")
    #   fallback_reinvestment_basis  how the fallback rate was derived, whether
    #                        or not it was used
    #   floor_applied        whether the historical floor actually bound
    #
    # This is a reporting correction. No floor is added to the S2C path and no
    # valuation changes.
    reinvestment_method: str = "unknown"
    fallback_reinvestment_basis: str = "unknown"
    floor_applied: bool = False
    # Retained for backward compatibility with existing readers of the batch
    # CSV. Mirrors fallback_reinvestment_basis, which is what it always was.
    reinvestment_basis: str = "unknown"
    roic_basis: str = "unknown"
    growth_basis: str = "median_cagr"
    growth_cap_binding: bool = False
    # Forecast-horizon provenance. The baseline rule buckets on market
    # capitalisation, which does not exist for an unlisted firm; the blind
    # modes substitute a revenue proxy. Recording the basis keeps the
    # substitution visible in the batch output instead of buried in a policy.
    horizon_basis: str = "unknown"
    horizon_growth_extended: bool = False
    # Sales-to-capital as RESOLVED for the forecast (firm value if plausible
    # against the industry benchmark, else the industry value, else None →
    # fundamental floor governs).
    sales_to_capital_used: Optional[float] = None
    s2c_basis: str = "none"
    s2c_firm_raw: Optional[float] = None
    s2c_industry: Optional[float] = None
    s2c_industry_name: Optional[str] = None
    # Cost of debt provenance
    rd_basis: str = "unknown"
    credit_rating: Optional[str] = None
    interest_coverage: Optional[float] = None
    # Marginal (statutory) tax rate the forecast converges to
    marginal_tax_rate: float = 0.25
    marginal_tax_basis: str = "unknown"


def _safe_float(x) -> Optional[float]:
    try:
        v = float(x)
        return None if v != v else v  # NaN check
    except Exception:
        return None


def _normalize_index(s: str) -> str:
    return str(s).strip().lower().replace("&", "and").replace("-", " ").replace("_", " ")


def _get_latest_row_value(df: pd.DataFrame, labels: list[str]) -> Optional[float]:
    for lab in labels:
        if lab in df.index:
            row = df.loc[lab].dropna()
            if row.empty:
                continue
            row = row.sort_index()
            return _safe_float(row.iloc[-1])
    return None


def _get_latest_by_keywords(df: pd.DataFrame, keyword_groups: list[list[str]]) -> Optional[float]:
    if df is None or df.empty:
        return None
    norm_index = [(idx, _normalize_index(idx)) for idx in df.index]
    for group in keyword_groups:
        group_norm = [_normalize_index(k) for k in group]
        for idx, nidx in norm_index:
            if all(k in nidx for k in group_norm):
                row = df.loc[idx].dropna()
                if row.empty:
                    continue
                row = row.sort_index()
                return _safe_float(row.iloc[-1])
    return None


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _median(values: list[float]) -> float:
    vals = sorted(values)
    n = len(vals)
    mid = n // 2
    return vals[mid] if n % 2 else 0.5 * (vals[mid - 1] + vals[mid])


# ---------------------------------------------------------------------------
# 1) Growth
# ---------------------------------------------------------------------------

def _estimate_revenue_cagr(income_stmt: pd.DataFrame, years: int = 3) -> Optional[float]:
    for label in ["Total Revenue", "Revenue", "TotalRevenue"]:
        if label in income_stmt.index:
            row = income_stmt.loc[label].dropna()
            if len(row) < years + 1:
                continue
            row = row.sort_index()  # oldest → newest
            latest = float(row.iloc[-1])
            older = float(row.iloc[-(years + 1)])
            if older <= 0:
                return None
            return (latest / older) ** (1.0 / years) - 1.0
    return None


def _estimate_start_growth(income_stmt: pd.DataFrame) -> tuple[float, bool]:
    """
    Starting revenue growth, estimated as the MEDIAN of the 1-, 3- and 5-year
    revenue CAGRs, bounded by caps.

    The median is used rather than the maximum because selecting the highest of
    several measurement windows systematically favours the most flattering
    period, embedding an optimism bias in every valuation. A firm whose revenue
    jumped in a single recent year would otherwise have that jump extrapolated
    across the entire explicit forecast horizon. The median is robust to one
    anomalous window while still responding when growth is genuinely elevated
    across several.

    Size-based FLOORS have been removed. A minimum growth rate for large firms
    is an arbitrary upward bias: mature mega-caps can and do grow below 5%. The
    caps (18%, or 30% for hyper-growth) remain as extrapolation guards and are
    recorded when binding.

    Returns (growth, cap_binding).
    """
    c1 = _estimate_revenue_cagr(income_stmt, years=1)
    c3 = _estimate_revenue_cagr(income_stmt, years=3)
    c5 = _estimate_revenue_cagr(income_stmt, years=5)

    vals = [v for v in (c1, c3, c5) if v is not None]
    g = _median(vals) if vals else 0.06

    cap = 0.30 if g > 0.12 else 0.18
    result = _clamp(g, 0.0, cap)
    cap_binding = g > cap

    log.info("Start growth (median of windows): 1y=%s  3y=%s  5y=%s -> selected=%.2f%%%s",
             f"{c1:.2%}" if c1 is not None else "N/A",
             f"{c3:.2%}" if c3 is not None else "N/A",
             f"{c5:.2%}" if c5 is not None else "N/A",
             result * 100, "  [cap binding]" if cap_binding else "")

    return result, cap_binding


# ---------------------------------------------------------------------------
# 2) Reinvestment floor
# ---------------------------------------------------------------------------

def _reinvestment_rate(
    hist_nopat: float,
    hist_reinvestment: float,
) -> tuple[float, str]:
    """
    Historical reinvestment floor for the explicit forecast period, used when
    no reliable sales-to-capital ratio is available.

    Two independent estimates are combined by the forecast layer:

      1. Fundamental requirement (Damodaran's growth equation, g = RR x ROIC),
         applied PER YEAR in build_operating_forecast: a firm growing at g_t
         while earning ROIC on new capital must reinvest g_t / ROIC of its
         operating profits. Growth is never free.

      2. Historical evidence (reinvestment / NOPAT), returned here, when
         positive. Capital-intensive firms often reinvest above the
         fundamental minimum because of maintenance capital expenditure that
         sustains, rather than expands, the revenue base.

    Splitting the two matters: the fundamental requirement fades as growth
    fades, whereas maintenance capital expenditure persists.
    """
    historical = None
    if hist_nopat and hist_nopat > 0 and hist_reinvestment > 0:
        r = hist_reinvestment / hist_nopat
        if r == r:  # not NaN
            historical = _clamp(r, 0.05, 0.70)

    if historical is None:
        log.info("Reinvestment floor: none from history; fundamental g_t/ROIC governs")
        return 0.0, "fundamental_only"

    log.info("Reinvestment floor: historical = %.2f%% (fundamental g_t/ROIC applied per year)",
             historical * 100)
    return historical, "historical_floor"


# ---------------------------------------------------------------------------
# 3) Sales-to-capital resolution against the industry benchmark
# ---------------------------------------------------------------------------

# Firm-level S2C is accepted if it lies within these multiples of the industry
# value. Wide on purpose: the intent is to reject sign errors and near-zero-
# denominator artefacts, not genuine firm-specific differences.
S2C_LOWER_MULT = 0.25
S2C_UPPER_MULT = 4.00
# Legacy absolute window, used only when no industry benchmark is available.
S2C_ABS_LO, S2C_ABS_HI = 0.5, 4.0


def _resolve_sales_to_capital(
    firm_s2c_raw: Optional[float],
    industry_guess: str,
) -> tuple[Optional[float], str, Optional[float], Optional[str]]:
    """
    Hierarchy (Damodaran): firm-level measurement when plausible → industry
    average → none (fundamental floor governs).

    'Plausible' is defined RELATIVE to the industry rather than by a fixed
    absolute window, so that genuinely low-turnover industries (utilities,
    telecoms, ~0.1–0.5) and high-turnover ones (software, ~5+) are not
    rejected merely for being unusual in the cross-section.

    Returns (value_used, basis, industry_value, industry_name).
    """
    ind_s2c, ind_name = industry_sales_to_capital(industry_guess)

    if ind_s2c is not None and ind_s2c > 0:
        lo, hi = S2C_LOWER_MULT * ind_s2c, S2C_UPPER_MULT * ind_s2c
        if firm_s2c_raw is not None and lo <= firm_s2c_raw <= hi:
            log.info("S2C: firm %.2f within [%.2f, %.2f] of industry %s (%.2f) -> firm",
                     firm_s2c_raw, lo, hi, ind_name, ind_s2c)
            return firm_s2c_raw, "firm", ind_s2c, ind_name
        log.info("S2C: firm %s outside industry band [%.2f, %.2f] -> industry %s (%.2f)",
                 f"{firm_s2c_raw:.2f}" if firm_s2c_raw is not None else "N/A",
                 lo, hi, ind_name, ind_s2c)
        return ind_s2c, "industry", ind_s2c, ind_name

    # No industry benchmark: legacy absolute guard as last resort
    if firm_s2c_raw is not None and S2C_ABS_LO <= firm_s2c_raw <= S2C_ABS_HI:
        log.info("S2C: no industry benchmark; firm %.2f within absolute [%.1f, %.1f] -> firm",
                 firm_s2c_raw, S2C_ABS_LO, S2C_ABS_HI)
        return firm_s2c_raw, "firm_unanchored", None, ind_name

    log.info("S2C: unavailable (firm=%s, industry=%s) -> fundamental floor governs",
             f"{firm_s2c_raw:.2f}" if firm_s2c_raw is not None else "N/A",
             f"{ind_s2c:.2f}" if ind_s2c is not None else "N/A")
    return None, "none", ind_s2c, ind_name


# ---------------------------------------------------------------------------
# 4) ROIC
# ---------------------------------------------------------------------------

def _estimate_invested_capital(balance: pd.DataFrame) -> Optional[float]:
    """
    Invested capital from the balance sheet:

        Invested Capital = Total Debt + Book Equity - Cash

    Cash is deducted because idle balances are not employed in operations and
    the return being measured is the return on OPERATING capital. Returns None
    when the balance sheet does not expose the required lines, or when book
    equity has been driven negative by repurchases (a known limitation of the
    financing-side definition; an operating-asset definition, NWC + net PP&E,
    is a candidate refinement).
    """
    if balance is None or balance.empty:
        return None

    debt = _get_latest_row_value(balance, ["Total Debt", "TotalDebt"])
    if debt is None:
        lt = _get_latest_by_keywords(balance, [["long", "term", "debt"]]) or 0.0
        st = _get_latest_by_keywords(balance, [["current", "debt"]]) or 0.0
        debt = lt + st

    equity = _get_latest_row_value(
        balance,
        ["Stockholders Equity", "Total Stockholder Equity",
         "StockholdersEquity", "Common Stock Equity"],
    )
    if equity is None:
        equity = _get_latest_by_keywords(balance, [["stockholders", "equity"],
                                                   ["total", "equity"]])

    cash = _get_latest_row_value(
        balance,
        ["Cash And Cash Equivalents", "CashAndCashEquivalents",
         "Cash Cash Equivalents And Short Term Investments"],
    )
    if cash is None:
        cash = _get_latest_by_keywords(balance, [["cash", "equivalents"]]) or 0.0

    if equity is None:
        return None

    ic = (debt or 0.0) + equity - (cash or 0.0)
    return ic if ic > 0 else None


def _estimate_current_roic(
    balance: pd.DataFrame, hist_nopat: float, base_margin: float,
) -> tuple[float, Optional[float], str]:
    """
    Return on invested capital for the base year.

    ROIC = NOPAT / Invested Capital is computed directly from the balance sheet
    wherever possible. The margin-band fallback is retained only for firms
    whose balance sheet cannot be parsed (or whose book equity is negative),
    because margin alone is an incomplete proxy: by the DuPont decomposition,

        ROIC = after-tax operating margin x capital turnover

    so a margin-only rule systematically understates the return of low-margin,
    high-turnover businesses (retail, distribution, wholesale) and therefore
    overstates the reinvestment they require under g / ROIC.
    """
    ic = _estimate_invested_capital(balance)

    if ic and hist_nopat and hist_nopat > 0:
        roic = hist_nopat / ic
        if 0.02 <= roic <= 0.80:
            return _clamp(roic, 0.04, 0.60), ic, "measured"
        log.info("Measured ROIC %.1f%% outside plausible range; using margin band",
                 roic * 100)

    if base_margin >= 0.35:
        roic = 0.35
    elif base_margin >= 0.25:
        roic = 0.25
    elif base_margin >= 0.15:
        roic = 0.18
    elif base_margin >= 0.08:
        roic = 0.12
    else:
        roic = 0.08

    return roic, ic, "margin_band"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_auto_assumptions(
    income_stmt: pd.DataFrame,
    balance: pd.DataFrame,
    hist_nopat: float,
    hist_reinvestment: float,
    base_margin: float,
    market_cap: float,
    rf: float,
    *,
    hist_ebit: float = 0.0,
    interest_expense: Optional[float] = None,
    total_debt: float = 0.0,
    firm_sales_to_capital: Optional[float] = None,
    industry_guess: str = "",
    marginal_tax_rate: float = 0.25,
    marginal_tax_basis: str = "unknown",
    # --- mode-dependent policy (defaults reproduce PUBLIC exactly) ---------
    horizon_basis: str = "market_cap",
    base_revenue: Optional[float] = None,
    size_basis: Optional[SizeBasis] = None,
    credit_iterative: bool = False,
    target_debt: Optional[float] = None,
) -> AutoAssumptions:
    """
    Fully automated, ticker-agnostic assumptions.

    Every automated choice records its basis so that valuations remain
    auditable and the assumption layer can later be benchmarked against
    AI-assisted alternatives (thesis RQ1/RQ3).
    """

    # 1) Start growth — median of windows, caps only (no size floor)
    start_g, cap_binding = _estimate_start_growth(income_stmt)

    # 2) Forecast horizon — quality compounders need longer runways.
    #    The terminal value assumes 2.5% growth forever, so a short horizon
    #    kills value for any company still growing above that.
    #    The rule that sets the base bucket is mode-dependent: see horizon.py.
    horizon = resolve_horizon(
        basis=horizon_basis, start_growth=start_g,
        market_cap=market_cap, revenue=base_revenue,
    )
    forecast_years = horizon.years

    # 3) Terminal growth
    terminal_g = _clamp(0.025, 0.02, 0.03)

    # 4) ROIC — measured from the balance sheet where possible
    current_roic, invested_capital, roic_basis = _estimate_current_roic(
        balance=balance, hist_nopat=hist_nopat, base_margin=base_margin,
    )

    mature_anchor = 0.16 if base_margin >= 0.30 else 0.12
    terminal_roic = 0.5 * current_roic + 0.5 * mature_anchor
    terminal_roic = _clamp(terminal_roic, 0.08, 0.22)

    if terminal_roic <= terminal_g + 0.01:
        terminal_roic = terminal_g + 0.01

    # 5) Terminal margin (mild mean-reversion)
    terminal_margin = _clamp(base_margin * 0.95, 0.03, 0.45)

    # 6) Reinvestment: sales-to-capital resolved against the industry, else floor
    s2c_used, s2c_basis, s2c_ind, s2c_ind_name = _resolve_sales_to_capital(
        firm_sales_to_capital, industry_guess,
    )
    fallback_reinv, reinv_basis = _reinvestment_rate(
        hist_nopat=hist_nopat,
        hist_reinvestment=hist_reinvestment,
    )

    # 7) Pre-tax cost of debt — synthetic rating from interest coverage
    #    (replaces the earlier size-spread heuristic, which priced debt by
    #    market capitalisation rather than by ability to service it).
    #    In the blind modes the coverage table is selected on a non-market
    #    proxy, and where a target capital structure replaces reported debt the
    #    interest expense is itself implied by the cost of debt, so the rating
    #    must be solved iteratively (see credit_rating.py).
    _size = size_basis if size_basis is not None else SizeBasis.from_market_cap(market_cap)
    rd_pre_tax, rating = pre_tax_cost_of_debt(
        rf=rf, ebit=hist_ebit, interest_expense=interest_expense,
        size=_size, total_debt=total_debt,
        iterative=credit_iterative, target_debt=target_debt,
    )
    rd_pre_tax = _clamp(rd_pre_tax, rf, rf + 0.20)

    auto = AutoAssumptions(
        forecast_years=forecast_years,
        start_revenue_growth=start_g,
        terminal_growth=terminal_g,
        terminal_roic=terminal_roic,
        terminal_operating_margin=terminal_margin,
        fallback_reinvestment_rate=fallback_reinv,
        rd_pre_tax=rd_pre_tax,
        current_roic=current_roic,
        invested_capital_est=invested_capital,
        # The S2C path governs whenever a usable ratio was resolved; the
        # fundamental rule governs only when it was not.
        reinvestment_method=("sales_to_capital" if s2c_used else
                             "fundamental_g_over_roic"),
        fallback_reinvestment_basis=reinv_basis,
        floor_applied=(not s2c_used and reinv_basis == "historical_floor"),
        reinvestment_basis=reinv_basis,
        roic_basis=roic_basis,
        growth_basis="median_cagr",
        growth_cap_binding=cap_binding,
        horizon_basis=horizon.basis,
        horizon_growth_extended=horizon.growth_extended,
        sales_to_capital_used=s2c_used,
        s2c_basis=s2c_basis,
        s2c_firm_raw=firm_sales_to_capital,
        s2c_industry=s2c_ind,
        s2c_industry_name=s2c_ind_name,
        rd_basis=f"synthetic:{rating.basis}",
        credit_rating=rating.rating,
        interest_coverage=rating.coverage,
        marginal_tax_rate=marginal_tax_rate,
        marginal_tax_basis=marginal_tax_basis,
    )

    log.info("Auto assumptions: years=%d [%s]  g0=%.2f%%%s  gT=%.2f%%  "
             "ROIC_now=%s  ROIC_T=%.2f%%  margin_T=%.2f%%  "
             "S2C=%s (%s)  reinv_floor=%.2f%% (%s)  "
             "Rd=%.2f%% (%s %s)  T_marg=%.1f%% (%s)",
             auto.forecast_years, auto.horizon_basis,
             auto.start_revenue_growth * 100,
             "*" if cap_binding else "",
             auto.terminal_growth * 100,
             f"{auto.current_roic * 100:.2f}% ({auto.roic_basis})" if auto.current_roic else "n/a",
             auto.terminal_roic * 100,
             auto.terminal_operating_margin * 100,
             f"{s2c_used:.2f}" if s2c_used else "none", s2c_basis,
             auto.fallback_reinvestment_rate * 100, auto.reinvestment_basis,
             auto.rd_pre_tax * 100, auto.credit_rating, auto.rd_basis,
             auto.marginal_tax_rate * 100, auto.marginal_tax_basis)

    return auto
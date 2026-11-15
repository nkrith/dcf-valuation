"""
DCF Valuation Engine — CLI entry point.

Pulls live market data, derives operating metrics, builds a multi-year
FCFF forecast with margin and tax convergence, and computes intrinsic value
per share using an ROIC-consistent terminal value.

Usage:
    py -m dcf AAPL
    py -m dcf MSFT --erp 0.055 --beta-method damodaran
    py -m dcf JPM --force            # override the applicability check
    py -m dcf AAPL --year-end        # year-end instead of mid-year discounting
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from dcf.applicability import check_dcf_applicability, NotApplicableError
from dcf.auto_assumptions import build_auto_assumptions, AutoAssumptions
from dcf.beta_policy import pick_beta
from dcf.buybacks import extract_buybacks
from dcf.currency import check_currency_consistency, CurrencyMismatchError, CurrencyInfo
from dcf.dcf_engine import OperatingForecast, run_dcf_from_operating_forecast
from dcf.forecasting import ForecastAssumptions, build_operating_forecast
from dcf.normalize import derive_historical_metrics
from dcf.tax import marginal_tax_rate
from dcf.types import CapitalStructure, DcfAssumptions, ShareCount, DcfResult
from dcf.visuals import HeatmapSpec, plot_heatmap
from dcf.wacc import CapmInputs, DebtInputs, MarketValueInputs, wacc
from dcf.yf_data import (
    fetch_company_profile,
    fetch_market_snapshot,
    fetch_risk_free_rate_from_tnx,
    fetch_statements_annual,
)

log = logging.getLogger("dcf")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Automated intrinsic-value engine: FCFF DCF with ROIC-consistent "
            "terminal value and WACC × g sensitivity analysis."
        ),
    )
    p.add_argument("ticker", nargs="?", default="AAPL",
                   help="Ticker symbol (default: AAPL)")
    p.add_argument("--erp", type=float, default=0.05,
                   help="Equity risk premium (decimal, default 0.05)")
    p.add_argument("--beta-method", choices=["raw", "mean_revert", "damodaran"],
                   default="mean_revert",
                   help="Beta selection policy (default: mean_revert)")
    p.add_argument("--allow-fx", action="store_true",
                   help="Convert statement values to the price currency for "
                        "cross-listed securities (e.g. ADRs). Verify the "
                        "share-count basis before using.")
    p.add_argument("--force", action="store_true",
                   help="Run even if the FCFF framework is not applicable to "
                        "the firm's sector (banks, insurers, REITs).")
    p.add_argument("--year-end", action="store_true",
                   help="Use year-end discounting instead of the default "
                        "mid-year convention.")
    p.add_argument("--outdir", default="outputs",
                   help="Output directory (default: outputs)")
    p.add_argument("--no-plot", action="store_true",
                   help="Suppress plot window (still saves PNG)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Enable debug logging")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_dir(path: str) -> Path:
    d = Path(path)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pick_balance_value(
    balance: pd.DataFrame,
    candidates: list[str],
    keywords: Optional[list[list[str]]] = None,
) -> float:
    """Extract a scalar from the balance sheet by label or keyword match."""
    for n in candidates:
        if n in balance.index:
            v = float(balance.loc[n].iloc[0])
            return v if v == v else 0.0

    if keywords:
        for kw_group in keywords:
            for idx in balance.index:
                s = str(idx).lower()
                if all(k.lower() in s for k in kw_group):
                    v = float(balance.loc[idx].iloc[0])
                    return v if v == v else 0.0

    return 0.0


# NOTE (methodological correction, documented in the thesis):
# An earlier version adjusted the intrinsic price for expected share-count
# reduction from buybacks, by projecting the float-shrink rate into a reduced
# denominator. This was removed: within an FCFF framework, repurchases are a
# USE of the very cash flows already capitalised in equity value, so shrinking
# the share count counts the same cash twice. Buyback data is now reported as
# a descriptive shareholder-return metric only.


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def classify_signal(upside: float, threshold: float = 0.15) -> str:
    """
    Model-generated reference band. The ±15% threshold is a presentation
    convention, not a valuation principle: it separates results the model
    regards as materially above, within, or below the market price.
    """
    if upside > threshold:
        return "UNDERVALUED"
    if upside < -threshold:
        return "OVERVALUED"
    return "FAIR"


def diagnostic_flags(
    res: DcfResult, upside: float, wacc_value: float, terminal_g: float,
    auto: AutoAssumptions,
) -> list[str]:
    """
    Model diagnostics reported alongside the signal. None of these asserts the
    valuation is wrong — a large deviation from the market can be legitimate —
    but each identifies a condition warranting inspection. NEG_EQUITY and
    EXTREME_DIVERGENCE mark results that should be excluded from
    cross-sectional accuracy statistics.
    """
    flags: list[str] = []
    if res.equity_value <= 0 or res.intrinsic_price_per_share <= 0:
        flags.append("NEG_EQUITY")
    if abs(upside) > 3.0:
        flags.append("EXTREME_DIVERGENCE")
    if res.terminal_value_share is not None and res.terminal_value_share > 0.85:
        flags.append("TV_DOMINANT")
    if wacc_value - terminal_g < 0.015:
        flags.append("WACC_NEAR_G")
    if auto.growth_cap_binding:
        flags.append("GROWTH_CAP_BINDING")
    if auto.s2c_basis == "industry":
        flags.append("S2C_INDUSTRY")
    elif auto.s2c_basis == "none":
        flags.append("S2C_UNAVAILABLE")
    if auto.roic_basis == "margin_band":
        flags.append("ROIC_PROXY")
    if auto.rd_basis.endswith("interest_unavailable->BBB"):
        flags.append("RD_ASSUMED_BBB")
    return flags


def is_plausible(flags: list[str]) -> bool:
    return not ({"NEG_EQUITY", "EXTREME_DIVERGENCE"} & set(flags))


# ---------------------------------------------------------------------------
# Core model runner
# ---------------------------------------------------------------------------

def _run_operating_dcf(hist, snap, cap_struct, computed_wacc,
                       forecast_years, start_growth, terminal_g,
                       terminal_roic, terminal_margin, fallback_reinvestment_rate,
                       reinvestment_roic=None, sales_to_capital=None,
                       terminal_tax_rate=None, mid_year=True):
    base_margin = (hist.ebit / hist.revenue) if hist.revenue != 0 else 0.0

    f_assump = ForecastAssumptions(
        years=forecast_years,
        start_revenue_growth=start_growth,
        stable_growth=terminal_g,
        start_operating_margin=base_margin,
        terminal_operating_margin=terminal_margin,
        sales_to_capital=sales_to_capital,
        fallback_reinvestment_rate=fallback_reinvestment_rate,
        terminal_roic=terminal_roic,
        tax_rate=hist.tax_rate,
        terminal_tax_rate=terminal_tax_rate,
        reinvestment_roic=reinvestment_roic,
    )

    years_data = build_operating_forecast(hist.revenue, f_assump)

    dcf_assumptions = DcfAssumptions(
        forecast_years=forecast_years,
        wacc=computed_wacc,
        terminal_growth=terminal_g,
    )

    res = run_dcf_from_operating_forecast(
        op_forecast=OperatingForecast(years=years_data),
        assumptions=dcf_assumptions,
        terminal_roic=terminal_roic,
        capital_structure=cap_struct,
        shares=ShareCount(diluted_shares=snap.shares_outstanding),
        terminal_tax_rate=terminal_tax_rate,
        mid_year=mid_year,
    )

    return res, years_data


def build_wacc_g_matrix(
    hist, snap, cap_struct, forecast_years, start_growth,
    terminal_roic, terminal_margin, fallback_reinvestment_rate,
    wacc_values, g_values, reinvestment_roic=None, sales_to_capital=None,
    terminal_tax_rate=None, mid_year=True,
) -> list[list[float]]:
    """Build a 2-D matrix of intrinsic prices across WACC × terminal-g."""
    matrix: list[list[float]] = []
    for w in wacc_values:
        row: list[float] = []
        for g in g_values:
            res, _ = _run_operating_dcf(
                hist=hist, snap=snap, cap_struct=cap_struct,
                computed_wacc=w, forecast_years=forecast_years,
                start_growth=start_growth, terminal_g=g,
                terminal_roic=terminal_roic, terminal_margin=terminal_margin,
                fallback_reinvestment_rate=fallback_reinvestment_rate,
                reinvestment_roic=reinvestment_roic,
                sales_to_capital=sales_to_capital,
                terminal_tax_rate=terminal_tax_rate,
                mid_year=mid_year,
            )
            row.append(res.intrinsic_price_per_share)
        matrix.append(row)
    return matrix


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-8s %(name)s: %(message)s",
    )
    # Keep third-party debug chatter out of -v output
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    ticker = args.ticker.upper()
    outdir = _ensure_dir(args.outdir)
    mid_year = not args.year_end

    # --- Company profile (one .info call shared by all checks) ---
    profile = fetch_company_profile(ticker)

    # --- Domain of validity ---
    # FCFF DCF is structurally inapplicable to banks, insurers, asset managers,
    # credit providers and REITs. Raises NotApplicableError unless --force.
    applicability = check_dcf_applicability(profile.sector, profile.industry, force=args.force)
    if applicability != "ok":
        log.warning("%s: FCFF DCF applied under --force to a %s business model; "
                    "interpret with caution", ticker, applicability)

    # --- Currency consistency ---
    # Statements and price must be in the same currency for the valuation to
    # be meaningful. Raises CurrencyMismatchError unless --allow-fx is given.
    fx_multiplier = check_currency_consistency(
        ticker, allow_conversion=args.allow_fx,
        ccy=CurrencyInfo(profile.price_currency, profile.financial_currency),
    )

    # --- Marginal (statutory) tax rate for the jurisdiction ---
    t_marg, t_marg_basis = marginal_tax_rate(profile.country, profile.financial_currency)

    # --- Market data ---
    log.info("Fetching data for %s …", ticker)
    snap = fetch_market_snapshot(ticker)
    stmts = fetch_statements_annual(ticker)

    # --- Historical operating metrics ---
    hist = derive_historical_metrics(stmts.income, stmts.cashflow,
                                     fallback_tax_rate=t_marg)
    base_margin = (hist.ebit / hist.revenue) if hist.revenue != 0 else 0.0

    # --- Cash & debt (EV → equity bridge) ---
    cash = _pick_balance_value(
        stmts.balance,
        candidates=[
            "Cash And Cash Equivalents Including Short Term Investments",
            "Cash And Cash Equivalents",
            "CashAndCashEquivalentsIncludingShortTermInvestments",
            "CashAndCashEquivalents",
        ],
        keywords=[["cash"], ["short", "term", "invest"]],
    )
    total_debt = _pick_balance_value(
        stmts.balance,
        candidates=[
            "Total Debt", "Long Term Debt",
            "Long Term Debt And Capital Lease Obligation",
            "TotalDebt", "LongTermDebt",
        ],
        keywords=[["total", "debt"], ["long", "term", "debt"]],
    )
    log.info("Balance sheet: cash=%.0f  debt=%.0f", cash, total_debt)

    cap_struct = CapitalStructure(cash_and_equivalents=cash, total_debt=total_debt)

    # --- Risk-free rate + ERP ---
    rf = fetch_risk_free_rate_from_tnx()
    erp = float(args.erp)

    # --- Auto assumptions ---
    auto = build_auto_assumptions(
        income_stmt=stmts.income, balance=stmts.balance,
        hist_nopat=hist.nopat, hist_reinvestment=hist.reinvestment,
        base_margin=base_margin, market_cap=snap.market_cap, rf=rf,
        hist_ebit=hist.ebit, interest_expense=hist.interest_expense,
        total_debt=total_debt, firm_sales_to_capital=hist.sales_to_capital,
        industry_guess=profile.industry_guess,
        marginal_tax_rate=t_marg, marginal_tax_basis=t_marg_basis,
    )

    # --- Buybacks (descriptive only) ---
    bb = extract_buybacks(stmts.cashflow, current_price=snap.price,
                          current_shares=snap.shares_outstanding)

    # --- Beta (relevered at the marginal rate) ---
    beta_pick = pick_beta(
        beta_raw=snap.beta, method=args.beta_method,
        industry_guess=profile.industry_guess,
        debt=total_debt, equity_mkt=snap.market_cap, tax_rate=t_marg,
    )

    # --- WACC (tax shield at the marginal rate) ---
    computed_wacc = wacc(
        capm=CapmInputs(risk_free_rate=rf, equity_risk_premium=erp, beta=beta_pick.beta_used),
        debt=DebtInputs(pre_tax_cost_of_debt=auto.rd_pre_tax, tax_rate=t_marg),
        mv=MarketValueInputs(market_value_of_equity=snap.market_cap, market_value_of_debt=total_debt),
    )

    # --- Run DCF ---
    res, forecast_years_data = _run_operating_dcf(
        hist=hist, snap=snap, cap_struct=cap_struct,
        computed_wacc=computed_wacc,
        forecast_years=auto.forecast_years,
        start_growth=auto.start_revenue_growth,
        terminal_g=auto.terminal_growth,
        terminal_roic=auto.terminal_roic,
        terminal_margin=auto.terminal_operating_margin,
        fallback_reinvestment_rate=auto.fallback_reinvestment_rate,
        reinvestment_roic=auto.current_roic,
        sales_to_capital=auto.sales_to_capital_used,
        terminal_tax_rate=t_marg,
        mid_year=mid_year,
    )

    # Statement-derived values are expressed in the financial-reporting
    # currency; fx_multiplier converts them to the price currency (1.0 when
    # they already match).
    intrinsic = res.intrinsic_price_per_share * fx_multiplier

    market = snap.price
    upside = intrinsic / market - 1.0
    signal = classify_signal(upside)
    flags = diagnostic_flags(res, upside, computed_wacc, auto.terminal_growth, auto)
    plausible = is_plausible(flags)

    # --- Print summary ---
    print(f"\n{'='*60}")
    print(f"  {ticker} — DCF Valuation Summary")
    if profile.long_name:
        print(f"  {profile.long_name}  |  {profile.sector} / {profile.industry}")
    print(f"{'='*60}")
    print(f"  Market price:                {market:>12,.2f} {profile.price_currency or ''}")
    print(f"  Intrinsic price:             {intrinsic:>12,.2f} {profile.price_currency or ''}")
    print(f"  Upside / (Downside):          {upside*100:>+11.1f}%")
    print(f"  Signal (±15% band):          {signal}")
    if flags:
        print(f"  Diagnostics:                 {', '.join(flags)}")
    print(f"{'='*60}")

    print(f"\n  Assumptions (auto-derived)")
    print(f"  {'─'*40}")
    print(f"  Forecast horizon:     {auto.forecast_years} years")
    print(f"  Start revenue growth: {auto.start_revenue_growth*100:.2f}%"
          f"{'  [cap binding]' if auto.growth_cap_binding else ''}")
    print(f"  Terminal growth:      {auto.terminal_growth*100:.2f}%")
    print(f"  ROIC (base year):     {auto.current_roic*100:.2f}%  ({auto.roic_basis})")
    print(f"  Terminal ROIC:        {auto.terminal_roic*100:.2f}%")
    print(f"  Terminal op margin:   {auto.terminal_operating_margin*100:.2f}%")
    if auto.sales_to_capital_used:
        print(f"  Sales-to-capital:     {auto.sales_to_capital_used:.2f}  ({auto.s2c_basis}"
              f"{'; industry ' + auto.s2c_industry_name if auto.s2c_industry_name else ''})")
    else:
        print(f"  Sales-to-capital:     n/a  (fundamental floor governs)")
    print(f"  Reinv floor:          {auto.fallback_reinvestment_rate*100:.2f}%  ({auto.reinvestment_basis})")
    print(f"  Reinv rate (yr 1):    {forecast_years_data[0].reinvestment_rate*100:.2f}%")
    print(f"  Tax: effective/marg:  {hist.tax_rate*100:.1f}% → {t_marg*100:.1f}%  ({t_marg_basis})")

    print(f"\n  Cost of Capital")
    print(f"  {'─'*40}")
    print(f"  Risk-free (^TNX):     {rf*100:.2f}%")
    print(f"  ERP:                  {erp*100:.2f}%")
    print(f"  Beta raw (vendor):    {beta_pick.beta_raw if beta_pick.beta_raw is not None else 'N/A'}")
    print(f"  Beta used ({beta_pick.method}): {beta_pick.beta_used:.2f}")
    if beta_pick.damodaran_industry:
        print(f"  Damodaran industry:   {beta_pick.damodaran_industry}")
    print(f"  Rd (pre-tax):         {auto.rd_pre_tax*100:.2f}%  "
          f"(synthetic {auto.credit_rating}"
          f"{', coverage ' + format(auto.interest_coverage, '.1f') + 'x' if auto.interest_coverage is not None else ''})")
    print(f"  WACC:                 {computed_wacc*100:.2f}%")

    print(f"\n  Valuation Structure")
    print(f"  {'─'*40}")
    print(f"  Discounting:          {res.discounting_convention}")
    print(f"  PV explicit period:   {res.pv_of_explicit_period:>14,.0f}")
    print(f"  PV terminal value:    {res.pv_of_terminal_value:>14,.0f}")
    if res.terminal_value_share is not None:
        print(f"  Terminal value share: {res.terminal_value_share*100:>13.1f}%")

    # Buybacks are reported as a descriptive shareholder-return metric only.
    if bb.buyback_shrink_rate:
        print(f"\n  Shareholder Returns (descriptive)")
        print(f"  {'─'*40}")
        print(f"  Implied float shrink: {bb.buyback_shrink_rate*100:.2f}% p.a.")

    # --- Exports ---
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"{ticker}_{ts}"
    json_path = outdir / f"{run_id}_result.json"
    csv_path = outdir / f"{run_id}_forecast.csv"
    png_path = outdir / f"{run_id}_heatmap.png"

    # Forecast CSV
    df_forecast = pd.DataFrame([{
        "year": y.year,
        "revenue": y.revenue,
        "op_margin": y.op_margin,
        "ebit": y.ebit,
        "tax_rate": y.tax_rate,
        "nopat": y.nopat,
        "reinvestment": y.reinvestment,
        "reinvestment_rate": y.reinvestment_rate,
        "fcff": y.fcff,
    } for y in forecast_years_data])
    df_forecast.to_csv(csv_path, index=False)

    # Result JSON — with assumption provenance
    payload = {
        "ticker": ticker,
        "company": profile.long_name,
        "sector": profile.sector,
        "industry": profile.industry,
        "country": profile.country,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "market_price": market,
        "intrinsic_price": intrinsic,
        "upside": upside,
        "signal": signal,
        "diagnostics": flags,
        "plausible": plausible,
        "fx_multiplier": fx_multiplier,
        "applicability": applicability,
        "inputs": {
            "rf": rf, "erp": erp,
            "beta_raw": beta_pick.beta_raw, "beta_used": beta_pick.beta_used,
            "beta_unclamped": beta_pick.beta_unclamped,
            "beta_method": beta_pick.method, "wacc": computed_wacc,
            "forecast_years": auto.forecast_years,
            "start_growth": auto.start_revenue_growth,
            "terminal_g": auto.terminal_growth,
            "terminal_roic": auto.terminal_roic,
            "terminal_margin": auto.terminal_operating_margin,
            "rd_pre_tax": auto.rd_pre_tax,
            "tax_effective": hist.tax_rate,
            "tax_marginal": t_marg,
            "sales_to_capital": auto.sales_to_capital_used,
            "reinvestment_floor": auto.fallback_reinvestment_rate,
            "roic_base_year": auto.current_roic,
            "discounting": res.discounting_convention,
        },
        # Provenance: how each automated assumption was determined. This is
        # the audit trail that lets the assumption layer be benchmarked
        # against AI-assisted alternatives (thesis RQ1/RQ3).
        "assumption_provenance": {
            "start_growth":    {"value": auto.start_revenue_growth, "method": auto.growth_basis,
                                "cap_binding": auto.growth_cap_binding},
            "roic":            {"value": auto.current_roic, "method": auto.roic_basis,
                                "invested_capital": auto.invested_capital_est},
            "sales_to_capital": {"value": auto.sales_to_capital_used, "method": auto.s2c_basis,
                                 "firm_raw": auto.s2c_firm_raw, "industry": auto.s2c_industry,
                                 "industry_name": auto.s2c_industry_name},
            "reinvestment_floor": {"value": auto.fallback_reinvestment_rate,
                                   "method": auto.reinvestment_basis},
            "cost_of_debt":    {"value": auto.rd_pre_tax, "method": auto.rd_basis,
                                "rating": auto.credit_rating, "coverage": auto.interest_coverage},
            "tax_effective":   {"value": hist.tax_rate, "method": hist.tax_rate_basis},
            "tax_marginal":    {"value": t_marg, "method": t_marg_basis},
            "beta":            {"value": beta_pick.beta_used, "method": beta_pick.method,
                                "industry": beta_pick.damodaran_industry},
        },
        "dcf_result": asdict(res),
        "balance_bridge": {"cash": cash, "debt": total_debt, "shares": snap.shares_outstanding},
        "buybacks": {"net_buybacks": bb.net_buybacks, "shrink_rate": bb.buyback_shrink_rate},
        "files": {"forecast_csv": str(csv_path), "result_json": str(json_path), "heatmap_png": str(png_path)},
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # --- Heatmap (wider grid, centred on market price) ---
    wacc_centre = computed_wacc
    wacc_vals = sorted({
        round(wacc_centre - 0.02, 4),
        round(wacc_centre - 0.01, 4),
        round(wacc_centre, 4),
        round(wacc_centre + 0.01, 4),
        round(wacc_centre + 0.02, 4),
    })
    g_vals = [0.015, 0.020, 0.025, 0.030, 0.035]

    matrix = build_wacc_g_matrix(
        hist=hist, snap=snap, cap_struct=cap_struct,
        forecast_years=auto.forecast_years,
        start_growth=auto.start_revenue_growth,
        terminal_roic=auto.terminal_roic,
        terminal_margin=auto.terminal_operating_margin,
        fallback_reinvestment_rate=auto.fallback_reinvestment_rate,
        wacc_values=wacc_vals, g_values=g_vals,
        reinvestment_roic=auto.current_roic,
        sales_to_capital=auto.sales_to_capital_used,
        terminal_tax_rate=t_marg,
        mid_year=mid_year,
    )

    if fx_multiplier != 1.0:
        matrix = [[v * fx_multiplier for v in row] for row in matrix]

    plot_heatmap(
        matrix,
        HeatmapSpec(
            title=f"{ticker} — Intrinsic Price Sensitivity",
            x_labels=[f"{g*100:.1f}%" for g in g_vals],
            y_labels=[f"{w*100:.1f}%" for w in wacc_vals],
            market_price=market,
        ),
        save_path=str(png_path),
        show=not args.no_plot,
    )

    print(f"\n  Saved: {json_path}")
    print(f"  Saved: {csv_path}")
    print(f"  Saved: {png_path}")


if __name__ == "__main__":
    main()

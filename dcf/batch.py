"""
Batch runner — value multiple tickers and produce a summary table.

Usage:
    python -m dcf.batch                          # default: 10 large-caps
    python -m dcf.batch AAPL MSFT GOOG NVDA      # specific tickers
    python -m dcf.batch --sp500 --limit 50       # first 50 S&P 500 constituents
    python -m dcf.batch --sp500                  # all ~500 (takes ~30 min)

Outcomes per ticker are reported in three categories:
    valued        — a valuation was produced (with diagnostics and a
                    plausibility flag)
    not_applicable — outside the FCFF domain (banks, insurers, REITs) or
                    currency-inconsistent (ADRs); a documented boundary,
                    not a failure
    failed        — a genuine error (missing statement lines, network)
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from dcf.app import (
    _ensure_dir,
    _pick_balance_value,
    _run_operating_dcf,
    classify_signal,
    diagnostic_flags,
    is_plausible,
)
from dcf.applicability import check_dcf_applicability, NotApplicableError
from dcf.auto_assumptions import build_auto_assumptions
from dcf.beta_policy import pick_beta
from dcf.buybacks import extract_buybacks
from dcf.currency import check_currency_consistency, CurrencyMismatchError, CurrencyInfo
from dcf.normalize import derive_historical_metrics
from dcf.tax import marginal_tax_rate
from dcf.types import CapitalStructure
from dcf.wacc import CapmInputs, DebtInputs, MarketValueInputs, wacc
from dcf.yf_data import (
    fetch_company_profile,
    fetch_market_snapshot,
    fetch_risk_free_rate_from_tnx,
    fetch_statements_annual,
)

log = logging.getLogger("dcf.batch")

# A representative sample for quick testing
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOG", "AMZN", "NVDA", "META", "JPM", "JNJ", "PG", "KO"]

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SP500_CACHE = Path(__file__).resolve().parent / "data" / "sp500_constituents.csv"


def _fetch_sp500_tickers() -> list[str]:
    """
    Current S&P 500 constituents.

    A dated local snapshot is used when available, so that batch runs remain
    reproducible: the index composition changes over time, and results must be
    attributable to a fixed constituent list. On first use the list is
    downloaded and cached.

    The request sets an explicit User-Agent because Wikipedia rejects the
    default urllib agent used by pandas.read_html with HTTP 403.
    """
    import pandas as pd

    if SP500_CACHE.exists():
        try:
            df = pd.read_csv(SP500_CACHE)
            tickers = sorted(df["Symbol"].astype(str).tolist())
            log.info("S&P 500 list: %d tickers from snapshot %s",
                     len(tickers), SP500_CACHE.name)
            return tickers
        except Exception as exc:
            log.warning("Could not read S&P 500 snapshot: %s", exc)

    try:
        import io
        import requests

        resp = requests.get(
            SP500_URL,
            headers={"User-Agent": "Mozilla/5.0 (research; academic use)"},
            timeout=30,
        )
        resp.raise_for_status()

        tables = pd.read_html(io.StringIO(resp.text))
        df = tables[0]
        df["Symbol"] = df["Symbol"].astype(str).str.replace(".", "-", regex=False)

        SP500_CACHE.parent.mkdir(parents=True, exist_ok=True)
        df[["Symbol"]].to_csv(SP500_CACHE, index=False)
        log.info("S&P 500 list downloaded (%d tickers); snapshot saved to %s",
                 len(df), SP500_CACHE)

        return sorted(df["Symbol"].tolist())

    except Exception as exc:
        log.error("Could not fetch S&P 500 list: %s", exc)
        log.info("Falling back to default tickers")
        return DEFAULT_TICKERS


class NotApplicable(Exception):
    """Wraps NotApplicableError / CurrencyMismatchError with a category label."""
    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


def _value_single_ticker(
    ticker: str, rf: float, erp: float, beta_method: str,
    allow_fx: bool = False, force: bool = False, mid_year: bool = True,
) -> dict:
    """
    Run the full DCF pipeline for one ticker.

    Returns a dict with key "status" in {"valued", "not_applicable", "failed"}.
    """
    try:
        profile = fetch_company_profile(ticker)

        # --- Domain of validity ---
        try:
            applicability = check_dcf_applicability(profile.sector, profile.industry, force=force)
        except NotApplicableError as exc:
            raise NotApplicable(exc.category, str(exc))

        # --- Currency consistency ---
        try:
            fx = check_currency_consistency(
                ticker, allow_conversion=allow_fx,
                ccy=CurrencyInfo(profile.price_currency, profile.financial_currency),
            )
        except CurrencyMismatchError as exc:
            raise NotApplicable("currency_mismatch", str(exc))

        t_marg, t_marg_basis = marginal_tax_rate(profile.country, profile.financial_currency)

        snap = fetch_market_snapshot(ticker)
        stmts = fetch_statements_annual(ticker)
        hist = derive_historical_metrics(stmts.income, stmts.cashflow, fallback_tax_rate=t_marg)
        base_margin = (hist.ebit / hist.revenue) if hist.revenue != 0 else 0.0

        cash = _pick_balance_value(stmts.balance, [
            "Cash And Cash Equivalents Including Short Term Investments",
            "Cash And Cash Equivalents",
            "CashAndCashEquivalentsIncludingShortTermInvestments",
            "CashAndCashEquivalents",
        ], [["cash"], ["short", "term", "invest"]])

        total_debt = _pick_balance_value(stmts.balance, [
            "Total Debt", "Long Term Debt",
            "Long Term Debt And Capital Lease Obligation",
            "TotalDebt", "LongTermDebt",
        ], [["total", "debt"], ["long", "term", "debt"]])

        cap_struct = CapitalStructure(cash_and_equivalents=cash, total_debt=total_debt)

        auto = build_auto_assumptions(
            income_stmt=stmts.income, balance=stmts.balance,
            hist_nopat=hist.nopat, hist_reinvestment=hist.reinvestment,
            base_margin=base_margin, market_cap=snap.market_cap, rf=rf,
            hist_ebit=hist.ebit, interest_expense=hist.interest_expense,
            total_debt=total_debt, firm_sales_to_capital=hist.sales_to_capital,
            industry_guess=profile.industry_guess,
            marginal_tax_rate=t_marg, marginal_tax_basis=t_marg_basis,
        )

        bb = extract_buybacks(stmts.cashflow, current_price=snap.price,
                              current_shares=snap.shares_outstanding)

        beta_pick = pick_beta(
            beta_raw=snap.beta, method=beta_method,
            industry_guess=profile.industry_guess,
            debt=total_debt, equity_mkt=snap.market_cap, tax_rate=t_marg,
        )

        computed_wacc = wacc(
            capm=CapmInputs(risk_free_rate=rf, equity_risk_premium=erp, beta=beta_pick.beta_used),
            debt=DebtInputs(pre_tax_cost_of_debt=auto.rd_pre_tax, tax_rate=t_marg),
            mv=MarketValueInputs(market_value_of_equity=snap.market_cap, market_value_of_debt=total_debt),
        )

        res, forecast = _run_operating_dcf(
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

        intrinsic = res.intrinsic_price_per_share * fx
        market = snap.price
        upside = intrinsic / market - 1.0
        signal = classify_signal(upside)
        flags = diagnostic_flags(res, upside, computed_wacc, auto.terminal_growth, auto)

        return {
            "status": "valued",
            "ticker": ticker,
            "sector": profile.sector,
            "industry": profile.industry,
            "market_price": round(market, 2),
            "intrinsic_price": round(intrinsic, 2),
            "upside_pct": round(upside * 100, 1),
            "signal": signal,
            "plausible": is_plausible(flags),
            "flags": ";".join(flags),
            "wacc_pct": round(computed_wacc * 100, 2),
            "rd_pct": round(auto.rd_pre_tax * 100, 2),
            "credit_rating": auto.credit_rating,
            "interest_coverage": round(auto.interest_coverage, 2) if auto.interest_coverage is not None else None,
            "beta": round(beta_pick.beta_used, 2),
            "start_growth_pct": round(auto.start_revenue_growth * 100, 2),
            "growth_cap_binding": auto.growth_cap_binding,
            "forecast_years": auto.forecast_years,
            "s2c_used": round(auto.sales_to_capital_used, 2) if auto.sales_to_capital_used else None,
            "s2c_basis": auto.s2c_basis,
            "s2c_firm_raw": round(auto.s2c_firm_raw, 2) if auto.s2c_firm_raw is not None else None,
            "s2c_industry": round(auto.s2c_industry, 2) if auto.s2c_industry is not None else None,
            "reinv_rate_y1_pct": round(forecast[0].reinvestment_rate * 100, 2) if forecast else None,
            "reinv_floor_pct": round(auto.fallback_reinvestment_rate * 100, 2),
            "reinv_basis": auto.reinvestment_basis,
            "roic_pct": round(auto.current_roic * 100, 2) if auto.current_roic else None,
            "roic_basis": auto.roic_basis,
            "tax_eff_pct": round(hist.tax_rate * 100, 1),
            "tax_marg_pct": round(t_marg * 100, 1),
            "tv_share_pct": round(res.terminal_value_share * 100, 1) if res.terminal_value_share is not None else None,
            "discounting": res.discounting_convention,
            "buyback_shrink_pct": (
                round(bb.buyback_shrink_rate * 100, 2)
                if bb.buyback_shrink_rate else 0.0
            ),
        }

    except NotApplicable as exc:
        log.warning("%s — NOT APPLICABLE (%s): %s", ticker, exc.category, exc)
        return {"status": "not_applicable", "ticker": ticker, "category": exc.category}

    except Exception as exc:
        log.warning("%s — FAILED: %s", ticker, exc)
        return {"status": "failed", "ticker": ticker, "error": str(exc)[:200]}


def main() -> None:
    p = argparse.ArgumentParser(description="Batch DCF valuation across multiple tickers.")
    p.add_argument("tickers", nargs="*", help="Ticker symbols (default: 10 large-caps)")
    p.add_argument("--sp500", action="store_true", help="Run against S&P 500 constituents")
    p.add_argument("--limit", type=int, default=0, help="Limit number of tickers (0 = no limit)")
    p.add_argument("--erp", type=float, default=0.05, help="Equity risk premium")
    p.add_argument("--beta-method", default="mean_revert", choices=["raw", "mean_revert", "damodaran"])
    p.add_argument("--allow-fx", action="store_true",
                   help="Convert cross-listed securities at spot FX")
    p.add_argument("--force", action="store_true",
                   help="Value firms even where FCFF DCF is not applicable")
    p.add_argument("--year-end", action="store_true",
                   help="Year-end discounting (default: mid-year)")
    p.add_argument("--outdir", default="outputs", help="Output directory")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)-8s %(name)s: %(message)s",
    )
    for noisy in ("matplotlib", "PIL", "urllib3", "yfinance", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Pick tickers
    if args.sp500:
        tickers = _fetch_sp500_tickers()
    elif args.tickers:
        tickers = [t.upper() for t in args.tickers]
    else:
        tickers = DEFAULT_TICKERS

    if args.limit > 0:
        tickers = tickers[:args.limit]

    mid_year = not args.year_end
    print(f"\nBatch DCF — {len(tickers)} tickers  ({'mid-year' if mid_year else 'year-end'} discounting)\n{'─'*60}")

    # Fetch risk-free rate once
    rf = fetch_risk_free_rate_from_tnx()

    results, not_applicable, failed = [], [], []

    for i, ticker in enumerate(tickers, 1):
        print(f"  [{i:>3}/{len(tickers)}] {ticker:<6}", end=" … ", flush=True)
        row = _value_single_ticker(ticker, rf=rf, erp=args.erp,
                                   beta_method=args.beta_method,
                                   allow_fx=args.allow_fx, force=args.force,
                                   mid_year=mid_year)
        if row["status"] == "valued":
            results.append(row)
            tag = "" if row["plausible"] else "  ⚠"
            print(f"{row['market_price']:>9,.2f} → {row['intrinsic_price']:>9,.2f}  "
                  f"({row['upside_pct']:>+7.1f}%)  {row['signal']}{tag}")
        elif row["status"] == "not_applicable":
            not_applicable.append(row)
            print(f"NOT APPLICABLE ({row['category']})")
        else:
            failed.append(row)
            print("FAILED")

        time.sleep(0.3)  # rate-limit yfinance

    # Summary
    print(f"\n{'='*60}")
    print(f"  Valued: {len(results)}  |  Not applicable: {len(not_applicable)}  |  Failed: {len(failed)}")

    if results:
        plaus = [r for r in results if r["plausible"]]
        undervalued = [r for r in plaus if r["signal"] == "UNDERVALUED"]
        overvalued = [r for r in plaus if r["signal"] == "OVERVALUED"]
        fair = [r for r in plaus if r["signal"] == "FAIR"]
        print(f"  Plausible: {len(plaus)}  →  Undervalued: {len(undervalued)}  |  "
              f"Fair: {len(fair)}  |  Overvalued: {len(overvalued)}")
        print(f"  Flagged (NEG_EQUITY / EXTREME_DIVERGENCE): {len(results) - len(plaus)}")

        ups = sorted(r["upside_pct"] for r in plaus)
        if ups:
            med = ups[len(ups)//2]
            print(f"  Median upside (plausible): {med:+.1f}%")

        by_upside = sorted(plaus, key=lambda x: x["upside_pct"], reverse=True)
        print(f"\n  Top 5 by upside (plausible):")
        for r in by_upside[:5]:
            print(f"    {r['ticker']:<6}  {r['upside_pct']:>+6.1f}%  "
                  f"({r['market_price']:.2f} → {r['intrinsic_price']:.2f})")

    if not_applicable:
        from collections import Counter
        cats = Counter(r["category"] for r in not_applicable)
        print(f"\n  Not applicable by category: " +
              ", ".join(f"{k}={v}" for k, v in sorted(cats.items())))

    # Save CSVs
    outdir = _ensure_dir(args.outdir)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    if results:
        csv_path = outdir / f"batch_{ts}.csv"
        fieldnames = [k for k in results[0].keys() if k != "status"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        print(f"\n  Saved: {csv_path}")

    if not_applicable or failed:
        excl_path = outdir / f"batch_{ts}_excluded.csv"
        with open(excl_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["ticker", "status", "category_or_error"])
            for r in not_applicable:
                writer.writerow([r["ticker"], "not_applicable", r["category"]])
            for r in failed:
                writer.writerow([r["ticker"], "failed", r.get("error", "")])
        print(f"  Saved: {excl_path}")

    if failed:
        print(f"\n  Failed tickers: {', '.join(r['ticker'] for r in failed)}")

    print()


if __name__ == "__main__":
    main()

"""
Pseudo-private validation harness.

The central experiment of the thesis. A listed company is valued twice: once
with the full information a listed company affords, and once with its market
observables withheld and the private-company substitutions applied in their
place. Both valuations are scored against the same withheld price, and the
difference between the two errors is what the experiment reports.

    py -m dcf.validate AAPL MSFT --mode a
    py -m dcf.validate --sp500 --mode both --out out/validation.csv


WHY THIS EXISTS
---------------
An unlisted company has no observable price, so a valuation of one cannot be
scored. That is not a gap in the literature but a limit on what the literature
can establish: the two landmark studies of discounted cash flow accuracy were
both possible only because a benchmark existed - a completed transaction price
in one case, a post-emergence market value in the other.

The harness manufactures the missing benchmark by taking companies that do have
a price, hiding it, valuing them as though they were unlisted, and revealing
the price only to score. What this measures is not accuracy against intrinsic
value, which remains unobservable, but the cost in accuracy of losing the
market inputs - where accuracy means deviation from the observed market price
throughout.


TWO EXPERIMENTS
---------------
Moving a listed company into private mode changes two things at once: the
information set shrinks, and private-company risk assumptions are imposed. A
single error figure would confound them, so the harness runs two conditions.

    A   information ablation. Price, market capitalisation and vendor beta are
        withheld. Only the substitutions *forced* by their absence are applied:
        a bottom-up beta relevered at a resolved capital structure, a revenue
        proxy where the baseline rule used market capitalisation, and an
        iterative synthetic rating. Nothing is added.

    B   full private treatment. As A, plus the private-company overlays: the
        small-firm credit table and a size premium.

The difference B - A isolates the effect of the private assumptions from the
effect of the missing data.


A CAVEAT ON THE SAMPLE
----------------------
Condition B applies small-firm assumptions to whatever sample it is given. Run
against the S&P 500 that is a poor economic match - a small-firm credit table
does not describe Microsoft - and condition B should then be read as a
methodological sensitivity rather than as an economic estimate. Condition A is
unaffected, since it changes nothing but the information set. A small and
mid-cap listed sample is the better comparator for B and costs only a different
ticker list.


BLINDNESS
---------
Enforced by construction, not by convention. `split_snapshot` returns the share
count - a quantity an unlisted firm also possesses, from its share register -
and a `HiddenTruth` holding the price, market capitalisation and vendor beta.
The valuation receives only the former. Nothing downstream can read a field it
was never given.

That guarantee covers direct access. It does not by itself cover indirect
access through a quantity *derived* from market data, which is the standard
failure mode of this kind of experiment. Two such paths existed in the baseline
engine and are closed here: the forecast horizon, which bucketed on market
capitalisation and now buckets on revenue, and the credit table selection,
which split on market capitalisation and now splits on a revenue proxy. A third
- the cost of capital weights - is closed by resolving a capital structure
rather than reading one off the market.
"""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dcf.app import _pick_balance_value, _run_operating_dcf, _ensure_dir
from dcf.applicability import check_dcf_applicability, NotApplicableError
from dcf.auto_assumptions import build_auto_assumptions
from dcf.beta_policy import pick_beta_blind, levered_beta_with_policy, cost_of_equity
from dcf.capital_structure import (
    resolve_capital_structure,
    weights_from_de,
)
from dcf.currency import check_currency_consistency, CurrencyMismatchError, CurrencyInfo
from dcf.modes import ValuationMode, resolve_policy, SizeBasis, split_snapshot
from dcf.normalize import derive_historical_metrics
from dcf.tax import marginal_tax_rate
from dcf.types import CapitalStructure
from dcf.yf_data import (
    fetch_company_profile,
    fetch_market_snapshot,
    fetch_statements_annual,
    fetch_risk_free_rate_from_tnx,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SharesOnly:
    """
    Minimal stand-in for a market snapshot, carrying only the share count.

    `_run_operating_dcf` reads `shares_outstanding` from the snapshot it is
    given. Passing the real snapshot would hand the blind pipeline the price
    and market capitalisation as well, so it receives this instead. The shim
    exists precisely so that the leak cannot be reintroduced by accident.
    """
    shares_outstanding: float


@dataclass
class BlindValuation:
    ticker: str
    mode: str
    status: str                       # "valued" | "not_applicable" | "failed"
    intrinsic_price: Optional[float] = None
    market_price: Optional[float] = None
    signed_error: Optional[float] = None
    abs_pct_error: Optional[float] = None
    # resolved inputs, for diagnosis
    de_ratio: Optional[float] = None
    capital_structure_basis: Optional[str] = None
    cs_method: Optional[str] = None           # "target" | "iterated"
    cs_iterations: Optional[int] = None
    cs_converged: Optional[bool] = None
    beta_unlevered: Optional[float] = None
    beta_levered: Optional[float] = None
    beta_raw: Optional[float] = None          # before the bound was applied
    beta_clamp_hit: Optional[bool] = None     # True when the bound was binding
    beta_bounds: Optional[str] = None
    beta_method: Optional[str] = None
    industry: Optional[str] = None
    wacc: Optional[float] = None
    cost_of_equity: Optional[float] = None
    rd_pre_tax: Optional[float] = None
    credit_rating: Optional[str] = None
    rd_basis: Optional[str] = None
    interest_source: Optional[str] = None     # reported | synthetic | absent
    delta_nwc: Optional[float] = None
    delta_nwc_basis: Optional[str] = None
    forecast_years: Optional[int] = None
    horizon_basis: Optional[str] = None
    terminal_value_share: Optional[float] = None
    size_premium: Optional[float] = None
    note: Optional[str] = None


def run_blind_valuation(
    ticker: str,
    *,
    mode: ValuationMode,
    rf: float,
    erp: float,
    size_premium: float = 0.0,
    correlation: Optional[float] = None,
    allow_fx: bool = False,
    force: bool = False,
    mid_year: bool = True,
    iterate_capital_structure: bool = False,
) -> BlindValuation:
    """
    Value one company blind and score it against its withheld price.

    `size_premium` defaults to zero and is applied only in conditions that
    request it. No default value is hard-coded anywhere in the engine: the step
    from the documented size effect to a specific premium on a specific firm's
    cost of equity is an argument the evidence does not settle, so the number
    must be supplied by the caller together with its source.

    `correlation` enables the total-beta adjustment for an undiversified buyer.
    It is left None here: both pseudo-private conditions score against market
    prices, which are set by diversified investors, and Damodaran's own
    criterion holds that no non-diversification adjustment applies in that
    case. The parameter exists for the private mode, where the buyer's
    diversification is an input rather than an assumption.
    """
    if mode is ValuationMode.PUBLIC:
        raise ValueError("run_blind_valuation is for the blind modes; "
                         "use the public pipeline for PUBLIC")

    policy = resolve_policy(mode)
    result = BlindValuation(ticker=ticker, mode=mode.value, status="failed")

    try:
        profile = fetch_company_profile(ticker)

        try:
            check_dcf_applicability(profile.sector, profile.industry, force=force)
        except NotApplicableError as exc:
            result.status = "not_applicable"
            result.note = str(exc)
            return result

        try:
            fx = check_currency_consistency(
                ticker, allow_conversion=allow_fx,
                ccy=CurrencyInfo(profile.price_currency, profile.financial_currency),
            )
        except CurrencyMismatchError as exc:
            result.status = "not_applicable"
            result.note = str(exc)
            return result

        t_marg, t_marg_basis = marginal_tax_rate(profile.country,
                                                 profile.financial_currency)

        # --- the only point at which market data is touched ---------------
        snap = fetch_market_snapshot(ticker)
        shares, hidden = split_snapshot(snap)
        hidden = type(hidden)(ticker=ticker, price=hidden.price,
                              market_cap=hidden.market_cap,
                              vendor_beta=hidden.vendor_beta)
        del snap  # nothing below may reach for it
        # ------------------------------------------------------------------

        stmts = fetch_statements_annual(ticker)
        hist = derive_historical_metrics(stmts.income, stmts.cashflow,
                                         fallback_tax_rate=t_marg)
        base_margin = (hist.ebit / hist.revenue) if hist.revenue else 0.0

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

        book_equity = _pick_balance_value(stmts.balance, [
            "Stockholders Equity", "Total Stockholder Equity",
            "StockholdersEquity", "Common Stock Equity",
        ], [["stockholders", "equity"], ["total", "equity"]])

        cap_struct = CapitalStructure(cash_and_equivalents=cash,
                                      total_debt=total_debt)

        # --- size basis for the credit table ------------------------------
        if policy.credit_size_basis == "small":
            size_basis = SizeBasis.force("small")
        else:
            size_basis = SizeBasis.from_revenue(hist.revenue)

        # Assumptions do not depend on the leverage assumption: the horizon,
        # growth, margins and reinvestment come from the statements, and the
        # synthetic rating is solved against the debt the firm actually
        # services rather than against a ratio. They are therefore built once,
        # outside the capital-structure iteration, rather than rebuilt on each
        # pass. This is not only faster - it keeps the iteration a fixed point
        # in one variable, which is what makes its convergence analysable.
        auto = build_auto_assumptions(
            income_stmt=stmts.income, balance=stmts.balance,
            hist_nopat=hist.nopat, hist_reinvestment=hist.reinvestment,
            base_margin=base_margin,
            market_cap=0.0,                       # never read: basis is revenue
            rf=rf,
            hist_ebit=hist.ebit, interest_expense=hist.interest_expense,
            total_debt=total_debt,
            firm_sales_to_capital=hist.sales_to_capital,
            industry_guess=profile.industry_guess,
            marginal_tax_rate=t_marg, marginal_tax_basis=t_marg_basis,
            horizon_basis=policy.horizon_basis,
            base_revenue=hist.revenue,
            size_basis=size_basis,
            # Data-driven, not label-driven. Synthesis is used only where a
            # usable reported interest expense is genuinely absent; the mode
            # grants permission, the data decides.
            credit_iterative=(policy.credit_iterative
                              and not (hist.interest_expense
                                       and hist.interest_expense > 0)),
            target_debt=total_debt,
        )

        applied_size_premium = size_premium if policy.size_premium else 0.0

        # --- unlevered beta, resolved once --------------------------------
        beta_probe = pick_beta_blind(
            industry_guess=profile.industry_guess,
            de_ratio=0.0, tax_rate=t_marg,
        )
        beta_u = beta_probe.beta_unlevered or 1.0

        def _value_at(de_ratio: float) -> Optional[float]:
            """
            Map a leverage assumption to an equity value.

            Routes through the same beta policy as the final valuation. When
            the two diverged, the bound the experiment was evaluating applied
            only inside the search and not to the number that was reported.
            """
            beta_l = levered_beta_with_policy(
                beta_u, de_ratio, t_marg, policy.beta_bounds).value
            re = cost_of_equity(risk_free_rate=rf, beta=beta_l,
                                equity_risk_premium=erp,
                                size_premium=applied_size_premium)
            wd, we = weights_from_de(de_ratio)
            w = we * re + wd * auto.rd_pre_tax * (1.0 - t_marg)
            if w <= auto.terminal_growth:
                return None
            try:
                res, _ = _run_operating_dcf(
                    hist=hist, snap=_SharesOnly(shares), cap_struct=cap_struct,
                    computed_wacc=w,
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
            except Exception as exc:
                log.debug("%s: valuation failed at D/E=%.3f: %s", ticker, de_ratio, exc)
                return None
            return res.equity_value

        # Route 1 by default: a single industry-average ratio, applied to the
        # beta relevering and the cost-of-capital weights alike. Route 2 runs
        # only when explicitly requested, and then as a sensitivity.
        do_iterate = iterate_capital_structure or policy.capital_structure_iterate
        cs = resolve_capital_structure(
            equity_from_de=_value_at if do_iterate else None,
            industry_guess=profile.industry_guess,
            book_debt=total_debt, book_equity=book_equity,
            iterate=do_iterate,
        )

        # --- final valuation at the resolved structure --------------------
        lev = levered_beta_with_policy(beta_u, cs.de_ratio, t_marg,
                                       policy.beta_bounds)
        beta_l = lev.value
        re = cost_of_equity(risk_free_rate=rf, beta=beta_l,
                            equity_risk_premium=erp,
                            size_premium=applied_size_premium)
        w = cs.equity_weight * re + cs.debt_weight * auto.rd_pre_tax * (1.0 - t_marg)

        res, _ = _run_operating_dcf(
            hist=hist, snap=_SharesOnly(shares), cap_struct=cap_struct,
            computed_wacc=w,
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

        # --- reveal and score ---------------------------------------------
        score = hidden.score(intrinsic)

        result.status = "valued"
        result.intrinsic_price = intrinsic
        result.market_price = score["market_price"]
        result.signed_error = score["signed_error"]
        result.abs_pct_error = score["abs_pct_error"]
        result.de_ratio = cs.de_ratio
        result.capital_structure_basis = cs.basis
        result.cs_method = "iterated" if cs.basis == "iterated" else "target"
        result.cs_iterations = cs.iterations
        result.cs_converged = cs.converged
        result.beta_unlevered = beta_u
        result.beta_levered = beta_l
        result.beta_raw = lev.raw
        result.beta_clamp_hit = lev.clamp_hit
        result.beta_bounds = f"{policy.beta_bounds[0]}-{policy.beta_bounds[1]}"
        result.beta_method = beta_probe.method
        result.industry = beta_probe.damodaran_industry
        result.wacc = w
        result.cost_of_equity = re
        result.rd_pre_tax = auto.rd_pre_tax
        result.credit_rating = auto.credit_rating
        result.rd_basis = auto.rd_basis
        # Taken from the normalisation layer rather than inferred here, so
        # that a coverage ratio built on a netted figure is distinguishable
        # from one built on gross interest paid.
        result.interest_source = hist.interest_basis
        result.delta_nwc = hist.delta_nwc
        result.delta_nwc_basis = hist.delta_nwc_basis
        result.forecast_years = auto.forecast_years
        result.horizon_basis = auto.horizon_basis
        result.terminal_value_share = res.terminal_value_share
        result.size_premium = applied_size_premium
        return result

    except Exception as exc:
        log.warning("%s [%s]: %s", ticker, mode.value, exc)
        result.status = "failed"
        result.note = f"{type(exc).__name__}: {exc}"
        return result


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def summarise(results: list[BlindValuation]) -> dict:
    """
    Summary statistics for one condition.

    Reports the median absolute percentage error alongside the mean because
    valuation errors are strongly right-skewed - a handful of companies whose
    estimate lands at several times the market price would otherwise dominate
    the mean and obscure the typical case. The share within 25% is reported
    because it answers a question the averages do not: how often is the
    estimate close enough to be useful at all.
    """
    valued = [r for r in results if r.status == "valued" and r.abs_pct_error is not None]
    if not valued:
        return {"n": 0}

    errs = sorted(r.abs_pct_error for r in valued)
    signed = sorted(r.signed_error for r in valued)
    n = len(errs)

    def _median(xs: list[float]) -> float:
        m = len(xs) // 2
        return xs[m] if len(xs) % 2 else 0.5 * (xs[m - 1] + xs[m])

    return {
        "n": n,
        "n_failed": sum(1 for r in results if r.status == "failed"),
        "n_not_applicable": sum(1 for r in results if r.status == "not_applicable"),
        "median_ape": _median(errs),
        "mean_ape": sum(errs) / n,
        "median_signed": _median(signed),
        "within_25pct": sum(1 for e in errs if e <= 0.25) / n,
        "within_50pct": sum(1 for e in errs if e <= 0.50) / n,
        "cs_not_converged": sum(1 for r in valued if r.cs_converged is False),
        "cs_iterated": sum(1 for r in valued if r.cs_method == "iterated"),
        "beta_clamped": sum(1 for r in valued if r.beta_clamp_hit),
    }


def print_summary(label: str, s: dict) -> None:
    if not s.get("n"):
        print(f"\n{label}: no companies valued")
        return
    print(f"\n{label}  (n={s['n']}, failed={s['n_failed']}, "
          f"excluded={s['n_not_applicable']})")
    print(f"  median abs error   {s['median_ape']:>8.1%}")
    print(f"  mean abs error     {s['mean_ape']:>8.1%}")
    print(f"  median signed      {s['median_signed']:>8.1%}")
    print(f"  within +/-25%      {s['within_25pct']:>8.1%}")
    print(f"  within +/-50%      {s['within_50pct']:>8.1%}")
    print(f"  beta bound binding {s['beta_clamped']:>8}")
    print(f"  capital structure iterated {s['cs_iterated']}, "
          f"not converged {s['cs_not_converged']}")


def paired_comparison(results: list[BlindValuation], public_csv: Path) -> Optional[dict]:
    """
    Compare each blind valuation against the public valuation of the same firm.

    Two deltas are reported, and conflating them is the easiest mistake to make
    with these numbers. The signed delta says which way the estimate moved; the
    absolute delta says whether it moved closer to the benchmark or further
    away. A blind pipeline that shifts every estimate two points further into
    undervaluation has done something quite different from one that is two
    points less accurate, and only the second is a cost. In the first full run
    the signed delta was -2.2 points while the absolute delta was +0.7, and
    nearly half the sample improved.

    Requires a public batch CSV produced on the same day: both pipelines read
    the same prices and the same risk-free rate, so running them days apart
    folds market movement into the comparison.
    """
    try:
        import csv as _csv
        pub = {}
        for r in _csv.DictReader(public_csv.open(encoding="utf-8")):
            t = r.get("ticker")
            # Recomputed from the underlying prices rather than read from
            # upside_pct, which is written rounded to one decimal. Rounding of
            # that size is immaterial to a single valuation and not to a paired
            # difference: the median deltas being compared here are themselves
            # a fraction of a percentage point, so a 0.05pp rounding error on
            # each side is the same order as the quantity being measured.
            try:
                ip, mp = float(r["intrinsic_price"]), float(r["market_price"])
                if mp > 0:
                    pub[t] = ip / mp - 1.0
                    continue
            except (KeyError, TypeError, ValueError):
                pass
            if r.get("upside_pct") not in (None, ""):
                pub[t] = float(r["upside_pct"]) / 100.0
    except Exception as exc:
        log.warning("Could not read public batch %s: %s", public_csv, exc)
        return None

    pairs = [(r, pub[r.ticker]) for r in results
             if r.status == "valued" and r.signed_error is not None
             and r.ticker in pub]
    if not pairs:
        return None

    d_signed = sorted(r.signed_error - p for r, p in pairs)
    d_abs = sorted(abs(r.signed_error) - abs(p) for r, p in pairs)

    def _median(xs):
        m = len(xs) // 2
        return xs[m] if len(xs) % 2 else 0.5 * (xs[m - 1] + xs[m])

    # Report what was and was not matched. A paired statistic computed over a
    # silently reduced sample is the failure mode that produced a normal-looking
    # summary from 107 of 503 companies after a mid-run network loss.
    unmatched = [r.ticker for r in results
                 if r.status == "valued" and r.ticker not in pub]
    if unmatched:
        log.warning("%d valued companies are absent from the public batch and "
                    "were excluded from the paired comparison: %s",
                    len(unmatched), ", ".join(unmatched[:10]))

    return {
        "n_paired": len(pairs),
        "n_valued": sum(1 for r in results if r.status == "valued"),
        "n_unmatched": len(unmatched),
        "median_delta_signed": _median(d_signed),
        "median_delta_abs": _median(d_abs),
        "mean_delta_abs": sum(d_abs) / len(d_abs),
        "share_improved": sum(1 for d in d_abs if d < 0) / len(d_abs),
    }


def print_paired(label: str, c: Optional[dict]) -> None:
    if not c:
        return
    print(f"  paired vs public (n={c['n_paired']} of {c['n_valued']} valued"
          + (f", {c['n_unmatched']} unmatched" if c['n_unmatched'] else "") + ")")
    print(f"    median delta, signed error   {c['median_delta_signed']:>+8.2%}")
    print(f"    median delta, absolute error {c['median_delta_abs']:>+8.2%}")
    print(f"    mean delta, absolute error   {c['mean_delta_abs']:>+8.2%}")
    print(f"    share improved on absolute   {c['share_improved']:>8.1%}")


def write_csv(results: list[BlindValuation], path: Path) -> None:
    _ensure_dir(path.parent)
    rows = [asdict(r) for r in results]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log.info("Wrote %d rows to %s", len(rows), path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_sp500() -> list[str]:
    path = Path(__file__).resolve().parent / "data" / "sp500_constituents.csv"
    with path.open(encoding="utf-8") as fh:
        return [row["Symbol"].strip() for row in csv.DictReader(fh) if row.get("Symbol")]


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="dcf.validate",
        description="Pseudo-private validation: value listed companies blind "
                    "and score against their withheld market prices.",
    )
    p.add_argument("tickers", nargs="*", help="Tickers to value")
    p.add_argument("--sp500", action="store_true", help="Use the S&P 500 constituent list")
    p.add_argument("--mode", choices=["a", "b", "both"], default="both",
                   help="a = information ablation; b = full private treatment")
    p.add_argument("--erp", type=float, default=0.05, help="Equity risk premium")
    p.add_argument("--rf", type=float, default=None,
                   help="Risk-free rate; fetched from ^TNX when omitted")
    p.add_argument("--size-premium", type=float, default=0.0,
                   help="Size premium for condition B, as a decimal. Defaults "
                        "to zero; supply a value only with a documented source.")
    p.add_argument("--iterate", action="store_true",
                   help="Resolve the capital structure by iteration instead of "
                        "the industry target. A sensitivity, not the default: "
                        "iterating changes the method as well as the data "
                        "source and so muddies the ablation.")
    p.add_argument("--public-csv", type=Path, default=None,
                   help="Public batch CSV from the same day, for the paired "
                        "comparison. Running the two on different days folds "
                        "market movement into the difference.")
    p.add_argument("--allow-fx", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="Value companies the applicability check would exclude")
    p.add_argument("--out", type=Path, default=None, help="CSV output path")
    p.add_argument("--limit", type=int, default=None, help="Cap the ticker count")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    tickers = _load_sp500() if args.sp500 else args.tickers
    if not tickers:
        p.error("supply tickers or --sp500")
    if args.limit:
        tickers = tickers[:args.limit]

    rf = args.rf if args.rf is not None else fetch_risk_free_rate_from_tnx()
    print(f"Risk-free rate: {rf:.4%}   ERP: {args.erp:.2%}   "
          f"companies: {len(tickers)}")

    modes = []
    if args.mode in ("a", "both"):
        modes.append(ValuationMode.PSEUDO_PRIVATE_A)
    if args.mode in ("b", "both"):
        modes.append(ValuationMode.PSEUDO_PRIVATE_B)

    all_results: list[BlindValuation] = []
    for mode in modes:
        label = ("A - information ablation"
                 if mode is ValuationMode.PSEUDO_PRIVATE_A
                 else "B - full private treatment")
        print(f"\nRunning condition {label} ...")
        results = []
        for i, t in enumerate(tickers, 1):
            r = run_blind_valuation(
                t, mode=mode, rf=rf, erp=args.erp,
                size_premium=args.size_premium,
                allow_fx=args.allow_fx, force=args.force,
                iterate_capital_structure=args.iterate,
            )
            results.append(r)
            if not args.verbose and i % 25 == 0:
                print(f"  {i}/{len(tickers)} ...")
        st = summarise(results)
        attempted = len(results)
        failed = st.get("n_failed", 0)
        if attempted and failed / attempted > 0.10:
            print(f"\n  *** WARNING: {failed}/{attempted} companies failed "
                  f"({failed/attempted:.0%}). A failure rate this high usually "
                  f"means the data source became unreachable partway through, "
                  f"not that the companies are unvaluable. Treat this run as "
                  f"incomplete and re-run before using the numbers. ***")
        print_summary(label, st)
        if args.public_csv:
            print_paired(label, paired_comparison(results, args.public_csv))
        all_results.extend(results)

    if args.out:
        write_csv(all_results, args.out)
        print(f"\nWrote {len(all_results)} rows to {args.out}")
    elif args.sp500:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        default = Path("out") / f"validation_{stamp}.csv"
        write_csv(all_results, default)
        print(f"\nWrote {len(all_results)} rows to {default}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
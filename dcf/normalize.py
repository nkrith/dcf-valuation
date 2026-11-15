from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class HistoricalMetrics:
    revenue: float
    ebit: float
    tax_rate: float
    nopat: float
    reinvestment: float
    fcff: float
    # RAW multi-year sales-to-capital measurement. No plausibility filter is
    # applied here: acceptance against an industry benchmark is decided in the
    # assumption layer, which knows the firm's industry. May be None, negative
    # or extreme — callers must resolve it (see auto_assumptions).
    sales_to_capital: Optional[float]
    # Working capital in the model's economic convention: positive means
    # capital tied up. Carried through so a reader of the batch output can see
    # the converted figure alongside the reinvestment it produced.
    delta_nwc: float = 0.0
    delta_nwc_basis: str = "unknown"
    # How the interest expense was obtained. A coverage ratio computed from a
    # netted figure is not the same measurement as one computed from gross
    # interest paid, and the difference should be visible downstream.
    interest_basis: str = "unknown"
    # Interest expense (positive number) for the synthetic-rating cost of debt.
    interest_expense: Optional[float] = None
    # "effective" when measured from the statements, "fallback" when the
    # jurisdiction's statutory rate was substituted.
    tax_rate_basis: str = "effective"


# ---------------------------------------------------------------------------
# Sign conventions
# ---------------------------------------------------------------------------
#
# Yahoo cash-flow statements report every line by its CASH EFFECT: an outflow
# is negative. Apple's FY2025 statement shows capital expenditure as -12.715bn
# and a working-capital build that consumed cash as -25.000bn.
#
# The valuation model works in ECONOMIC terms instead:
#
#     capex_outflow > 0   cash spent on fixed assets
#     delta_nwc     > 0   capital tied up in working capital (an investment)
#     delta_nwc     < 0   working capital released (a source of funds)
#
#     reinvestment = capex_outflow - depreciation_amortisation + delta_nwc
#     fcff         = nopat - reinvestment
#
# Converting a cash-flow contribution therefore means FLIPPING THE SIGN, not
# taking the absolute value. The distinction matters: a firm that genuinely
# releases working capital reports a positive cash contribution, which must
# become a negative delta_nwc and REDUCE reinvestment. abs() would record it
# as an investment and overstate reinvestment in exactly the cases where the
# firm is shrinking.
#
# Capital expenditure is different, and abs() is defensible there: a firm
# cannot spend a negative amount on fixed assets, disposals being reported on
# a separate line. The asymmetry in the original code was nonetheless a
# defect, because it applied abs() to both fields as though they shared a
# convention, and the working-capital sign was silently inverted for every
# company in the sample.
#
# The conversion is driven by the DECLARED convention of the source, never by
# whether a particular number happens to be positive or negative. A source
# that already reports an economic change in net working capital must not be
# flipped.

WC_CASHFLOW_CONTRIBUTION = "cashflow_contribution"
WC_ECONOMIC_DELTA = "economic_delta"


def normalise_delta_nwc(raw: float, source: str = WC_CASHFLOW_CONTRIBUTION) -> float:
    """
    Convert a reported working-capital figure into the model's convention.

    `source` states what the number means, and must be set from knowledge of
    the data provider rather than inferred from the value. Yahoo reports a
    cash-flow contribution; a manually prepared input sheet may report the
    economic change directly.
    """
    if source == WC_CASHFLOW_CONTRIBUTION:
        return -float(raw)
    if source == WC_ECONOMIC_DELTA:
        return float(raw)
    raise ValueError(f"Unknown working-capital convention {source!r}")


def normalise_capex(raw: float) -> float:
    """
    Convert a reported capital expenditure into an outflow magnitude.

    abs() is used deliberately. Unlike working capital, capital expenditure
    has no economically meaningful negative value in this position, so the
    sign carries only the provider's presentation convention.
    """
    return abs(float(raw))


def _pick_row(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    for name in candidates:
        if name in df.index:
            return df.loc[name]
    return None


def resolve_base_period(
    income_stmt: pd.DataFrame,
    cashflow: pd.DataFrame,
    required: tuple = ("Total Revenue", "EBIT"),
):
    """
    Choose one fiscal period and read every base-year figure from it.

    Reading each line independently at its own "latest non-null" column is the
    natural thing to write and quietly wrong. Statements do not share
    coverage: a cash-flow line may be populated for a year the income
    statement has not yet filled, or a single item may be missing from the
    most recent column while its neighbours are present. Read row by row, the
    result is a base year assembled from several different years - this
    period's EBIT against last period's working capital, or an interest charge
    from a year whose revenue was never used.

    Nothing in the output reveals this. The figures are individually correct
    and the combination is not.

    A single period is therefore fixed up front: the most recent one for which
    the required series are all present. Individual items may still fall back
    to an earlier period where the chosen one is empty, but every such
    substitution is recorded with the item, the period used and the reason.

    Returns (base_period, diagnostics).
    """
    periods = sorted(set(income_stmt.columns) | set(cashflow.columns), reverse=True)
    diag = {"candidates": len(periods), "base_period": None, "rejected": []}

    for period in periods:
        missing = []
        for name in required:
            row = _pick_row(income_stmt, [name, name.replace(" ", "")])
            if row is None:
                missing.append(f"{name}:absent_row")
            elif period not in row.index:
                missing.append(f"{name}:period_absent")
            elif pd.isna(row.get(period)):
                missing.append(f"{name}:nan")
        if not missing:
            diag["base_period"] = str(period)
            return period, diag
        diag["rejected"].append({"period": str(period), "missing": missing})

    log.warning("No fiscal period has all of %s populated; falling back to "
                "per-row latest values, which may mix periods", required)
    return None, diag


def value_at_period(row: Optional[pd.Series], period, label: str, diag: list):
    """
    Read one item at the chosen base period, recording any substitution.

    Four outcomes are kept apart, because they are four different claims and
    only the first is a measurement:

        present      a value at the base period
        nan          the period exists and the provider reported no figure
        absent       the item has no row at all
        stale        taken from an earlier period, with that period recorded

    Collapsing these into a bare None, or worse into 0.0, is how a missing
    disclosure becomes an apparent zero and a stale figure becomes a current
    one.
    """
    if row is None:
        diag.append({"item": label, "status": "absent"})
        return None
    if period is not None and period in row.index and not pd.isna(row.get(period)):
        return float(row[period])

    avail = row.dropna()
    if avail.empty:
        diag.append({"item": label, "status": "nan_everywhere"})
        return None

    used = max(avail.index)
    diag.append({"item": label, "status": "stale",
                 "base_period": str(period), "period_used": str(used),
                 "reason": "no value at the base period"})
    log.info("%s: no value at base period %s; using %s instead", label, period, used)
    return float(avail[used])


def _latest_value(row: pd.Series) -> float:
    row = row.dropna()
    if row.empty:
        raise ValueError("Row is empty after dropping NaNs.")
    return float(row.loc[max(row.index)])


def _safe_div(a: float, b: float) -> Optional[float]:
    if b == 0:
        return None
    return a / b


def derive_historical_metrics(
    income_stmt: pd.DataFrame,
    cashflow: pd.DataFrame,
    years_back_for_sales_to_capital: int = 3,
    fallback_tax_rate: float = 0.25,
) -> HistoricalMetrics:
    """
    Derive base-year operating metrics from financial statements:
      Revenue, EBIT, tax rate, NOPAT, reinvestment, FCFF, sales-to-capital,
      interest expense.

    `fallback_tax_rate` is used when the effective rate cannot be measured
    (missing lines or non-positive pre-tax income). Callers should pass the
    firm's jurisdictional statutory rate rather than rely on the default.
    """

    rev_row = _pick_row(income_stmt, ["Total Revenue", "Revenue", "TotalRevenue"])
    ebit_row = _pick_row(
        income_stmt,
        ["EBIT", "Operating Income", "Operating Income or Loss",
         "OperatingIncome", "OperatingIncomeOrLoss"],
    )
    pretax_row = _pick_row(income_stmt, [
        "Pretax Income", "Earnings Before Tax", "PretaxIncome", "EarningsBeforeTax",
    ])
    tax_row = _pick_row(income_stmt, [
        "Tax Provision", "Income Tax Expense", "TaxProvision", "IncomeTaxExpense",
    ])
    # Gross interest expense lines, in order of preference. Kept separate from
    # the net line below because the two mean different things and only the
    # first is a valid denominator for an interest coverage ratio.
    interest_row = _pick_row(income_stmt, [
        "Interest Expense", "InterestExpense",
        "Interest Expense Non Operating", "InterestExpenseNonOperating",
    ])
    # Net financial result. Reported positive when interest income exceeds
    # interest expense. Used only as a last resort, and only when negative.
    net_interest_row = _pick_row(income_stmt, [
        "Net Non Operating Interest Income Expense",
        "NetNonOperatingInterestIncomeExpense",
    ])

    if rev_row is None or ebit_row is None:
        raise ValueError("Could not find Revenue and EBIT/Operating Income in income statement.")

    revenue = _latest_value(rev_row)
    ebit = _latest_value(ebit_row)

    # Tax rate: effective where measurable, else the jurisdiction's statutory rate
    tax_rate_basis = "effective"
    if pretax_row is None or tax_row is None:
        tax_rate = fallback_tax_rate
        tax_rate_basis = "fallback"
    else:
        pretax = _latest_value(pretax_row)
        tax = _latest_value(tax_row)
        if pretax > 0:
            tax_rate = max(0.0, min(1.0, tax / pretax))
        else:
            tax_rate = fallback_tax_rate
            tax_rate_basis = "fallback"

    nopat = ebit * (1.0 - tax_rate)

    # Interest expense, as a positive magnitude, for the interest coverage
    # ratio behind the synthetic rating.
    #
    # A gross interest expense line is used where one exists. Its sign carries
    # only the provider's presentation convention, so abs() is appropriate.
    #
    # The net financial result is a different quantity and is NOT an
    # acceptable substitute. Yahoo reports it positive when interest income
    # exceeds interest expense, so a firm with a large cash balance earning
    # more than it pays shows a positive figure. Taking its absolute value
    # would record that net income as an expense of the same size, invert the
    # coverage ratio, and hand the firm a credit rating derived from a number
    # that describes the opposite of what it appears to.
    #
    # The net line is therefore used only when it is negative, which does
    # indicate net interest paid, and even then it understates the gross
    # expense by whatever interest income is netted into it. That makes the
    # resulting coverage optimistic and the rating generous, which is recorded
    # in the basis string rather than presented as equivalent to a gross
    # measurement. Where the net figure is positive, interest expense is
    # reported as unavailable and the caller applies its documented fallback.
    interest_expense: Optional[float] = None
    interest_basis = "unavailable"
    if interest_row is not None:
        try:
            interest_expense = abs(_latest_value(interest_row))
            interest_basis = "gross_interest_expense"
        except ValueError:
            interest_expense = None
    if interest_expense is None and net_interest_row is not None:
        try:
            net = _latest_value(net_interest_row)
            if net < 0:
                interest_expense = abs(net)
                interest_basis = "net_financial_result_negative(understates_gross)"
            else:
                interest_basis = "net_financial_result_positive->unavailable"
        except ValueError:
            pass

    # Cash flow items
    capex_row = _pick_row(cashflow, [
        "Capital Expenditures", "Capital Expenditure", "CapitalExpenditure", "PurchaseOfPPE",
    ])
    da_row = _pick_row(cashflow, [
        "Depreciation", "Depreciation & Amortization", "Depreciation And Amortization",
        "DepreciationAndAmortization", "DepreciationAmortizationDepletion",
    ])
    dnwc_row = _pick_row(cashflow, [
        "Change In Working Capital", "Change in Working Capital",
        "Changes In Working Capital", "ChangeInWorkingCapital",
    ])

    if capex_row is None:
        raise ValueError("Could not find CapEx in cash flow statement.")

    capex = normalise_capex(_latest_value(capex_row))
    da = abs(_latest_value(da_row)) if da_row is not None else 0.0

    # A missing working-capital line is recorded as a fallback rather than
    # silently treated as a genuine zero: the two are different claims, and
    # only the second belongs in the output without a caveat.
    if dnwc_row is not None:
        try:
            dnwc = normalise_delta_nwc(_latest_value(dnwc_row))
            dnwc_basis = "cashflow_contribution_flipped"
        except ValueError:
            dnwc, dnwc_basis = 0.0, "unavailable->0"
    else:
        dnwc, dnwc_basis = 0.0, "absent->0"

    reinvestment = capex - da + dnwc
    fcff = nopat - reinvestment

    # Sales-to-capital ratio (multi-year average, RAW — no guard here)
    sales_to_capital = _compute_sales_to_capital(
        rev_row, capex_row, da_row, dnwc_row, years_back_for_sales_to_capital,
    )

    log.info("Historical metrics: rev=%.0f  ebit=%.0f  tax=%.2f%% (%s)  nopat=%.0f  "
             "reinv=%.0f  fcff=%.0f  s2c_raw=%s  interest=%s",
             revenue, ebit, tax_rate * 100, tax_rate_basis, nopat, reinvestment, fcff,
             f"{sales_to_capital:.2f}" if sales_to_capital is not None else "N/A",
             f"{interest_expense:.0f}" if interest_expense is not None else "N/A")

    return HistoricalMetrics(
        revenue=revenue,
        ebit=ebit,
        tax_rate=tax_rate,
        nopat=nopat,
        reinvestment=reinvestment,
        fcff=fcff,
        sales_to_capital=sales_to_capital,
        interest_basis=interest_basis,
        delta_nwc=dnwc,
        delta_nwc_basis=dnwc_basis,
        interest_expense=interest_expense,
        tax_rate_basis=tax_rate_basis,
    )


def _compute_sales_to_capital(
    rev_row: pd.Series,
    capex_row: pd.Series,
    da_row: Optional[pd.Series],
    dnwc_row: Optional[pd.Series],
    years_back: int,
) -> Optional[float]:
    """
    Average ΔRevenue / average Reinvestment over recent years.

    Returns the RAW ratio without any plausibility filter. Earlier versions
    discarded values outside [0.5, 4.0] here; that arbitrary window rejected
    genuinely low-turnover industries (utilities ~0.1–0.2) and was found to
    fire for ~75% of the S&P 500. Acceptance is now decided in the assumption
    layer against the firm's industry benchmark (industry_data.py).
    """
    try:
        # Order of operations, and getting it wrong is invisible in the output.
        #
        #   1. intersect the periods common to every series
        #   2. sort them, newest first
        #   3. take the window
        #   4. only then compute changes
        #
        # The previous code took the window first, with `iloc[:n]` over
        # whatever order the provider returned. A frame delivered oldest-first
        # therefore produced a window over the WRONG YEARS - not a sign error,
        # which a three-period fixture would have caught, but a different
        # measurement made from different data. With six periods and a
        # four-period window the two orderings overlap in a single year.
        #
        # The intersection matters for the same reason: a cash-flow statement
        # reaching one year further back than the income statement would
        # otherwise pair a revenue change with a reinvestment from a year that
        # has no revenue figure at all.
        common = set(rev_row.index) & set(capex_row.index)
        if da_row is not None:
            common &= set(da_row.index)
        if dnwc_row is not None:
            common &= set(dnwc_row.index)

        order = sorted(common, reverse=True)[:max(2, years_back + 1)]
        if len(order) < 2:
            log.info("Sales-to-capital: fewer than two periods common to all "
                     "series; a revenue change cannot be measured")
            return None

        n = len(order)
        rev_s = rev_row.reindex(order)
        capex_s = capex_row.reindex(order)
        da_s = da_row.reindex(order) if da_row is not None else None
        dnwc_s = dnwc_row.reindex(order) if dnwc_row is not None else None

        # Same convention as derive_historical_metrics, and for the same
        # reason: the two must agree or the ratio and the cash flow it is
        # meant to explain describe different firms. The sign flip was absent
        # here as well, which pushed the measured ratio negative for any year
        # in which working capital grew, and a negative ratio is then rejected
        # downstream in favour of an industry benchmark.
        reinv_s = capex_s.abs()
        if da_s is not None:
            reinv_s = reinv_s - da_s.abs()
        if dnwc_s is not None:
            reinv_s = reinv_s + (-dnwc_s)

        deltas, reinvs = [], []
        for i in range(n - 1):
            delta_rev = float(rev_s.iloc[i] - rev_s.iloc[i + 1])
            reinv = float(reinv_s.iloc[i])
            if reinv > 0:
                deltas.append(delta_rev)
                reinvs.append(reinv)

        if not reinvs:
            return None

        avg_delta = sum(deltas) / len(deltas)
        avg_reinv = sum(reinvs) / len(reinvs)
        return _safe_div(avg_delta, avg_reinv)
    except Exception:
        return None
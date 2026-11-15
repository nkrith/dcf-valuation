from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd


@dataclass(frozen=True)
class FcHistory:
    years: List[str]
    cfo: List[float]
    capex: List[float]
    fcf: List[float]
    interest_paid: Optional[float]
    tax_rate: Optional[float]
    fcff_unlevered: Optional[float]


def _pick_row(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    for name in candidates:
        if name in df.index:
            return df.loc[name]
    return None


def _clean_float(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(v) else v


def _as_list(series: pd.Series) -> List[float]:
    return [_clean_float(x) if _clean_float(x) is not None else float("nan") for x in series.values]


def extract_fcf_history(
    income_stmt: pd.DataFrame,
    cashflow: pd.DataFrame,
    n_years: int = 5,
) -> FcHistory:
    """
    FCF = FreeCashFlow (preferred) or OperatingCashFlow - CapEx.

    NOT CURRENTLY CALLED. No module in the pipeline imports this one: the
    growth estimator in auto_assumptions.py derives g0 from revenue CAGRs
    alone and never touches historical free cash flow. The row-matching defect
    fixed above therefore had no effect on any published result, and the
    thesis should not describe historical FCFF as an input to the growth
    estimate.
    FCFF ≈ FCF + InterestPaid × (1 − T).
    """
    # Both spellings. yfinance returns spaced labels ("Free Cash Flow",
    # "Capital Expenditure"); the unspaced forms are kept for other providers
    # and for older cached frames. Matching only the unspaced forms meant this
    # module raised on every real statement, which went unnoticed because
    # nothing in the pipeline calls it.
    fcf_row = _pick_row(cashflow, ["Free Cash Flow", "FreeCashFlow"])
    cfo_row = _pick_row(cashflow, [
        "Operating Cash Flow", "OperatingCashFlow",
        "Cash Flow From Continuing Operating Activities",
        "CashFlowFromContinuingOperatingActivities",
    ])
    capex_row = _pick_row(cashflow, [
        "Capital Expenditure", "CapitalExpenditure",
        "Capital Expenditures", "Purchase Of PPE", "PurchaseOfPPE",
    ])
    interest_paid_row = _pick_row(cashflow, ["InterestPaidSupplementalData"])

    if cfo_row is None or capex_row is None:
        raise ValueError("Could not find OperatingCashFlow or CapitalExpenditure.")

    cfo_series = cfo_row.iloc[:n_years]
    capex_series = capex_row.iloc[:n_years]
    # Yahoo reports capital expenditure as a negative cash effect, so the
    # fallback ADDS the signed series rather than subtracting it. Writing
    # `cfo - capex` against a signed outflow adds the spend back instead of
    # removing it, and produces an FCF above operating cash flow.
    #
    # This helper feeds the historical growth estimator, not the operating
    # model. Neither the vendor FreeCashFlow line nor CFO minus capital
    # expenditure is the unlevered FCFF the NOPAT-based valuation computes:
    # both are after interest and neither adds back the tax shield. It is used
    # here only as a growth series, and should not be substituted for the
    # model's own cash-flow definition.
    fcf_series = (fcf_row.iloc[:n_years] if fcf_row is not None
                  else cfo_series + capex_series.apply(lambda v: -abs(v)))

    years = [str(c) for c in fcf_series.index]

    interest_paid = None
    if interest_paid_row is not None:
        interest_paid = _clean_float(abs(float(interest_paid_row.iloc[0])))

    tax_rate = None
    pretax_row = _pick_row(income_stmt, ["PretaxIncome", "EarningsBeforeTax", "Pretax Income", "Earnings Before Tax"])
    tax_row = _pick_row(income_stmt, ["TaxProvision", "IncomeTaxExpense", "Tax Provision", "Income Tax Expense"])
    if pretax_row is not None and tax_row is not None:
        pretax = _clean_float(pretax_row.iloc[0])
        tax = _clean_float(tax_row.iloc[0])
        if pretax is not None and pretax > 0 and tax is not None:
            tax_rate = max(0.0, min(1.0, tax / pretax))

    fcf_base = None
    for v in fcf_series.values:
        vv = _clean_float(v)
        if vv is not None:
            fcf_base = vv
            break

    if fcf_base is None:
        raise ValueError("FCF series contains no valid numeric values.")

    fcff_unlevered = None
    if interest_paid is not None and tax_rate is not None:
        fcff_unlevered = fcf_base + interest_paid * (1.0 - tax_rate)
        if pd.isna(fcff_unlevered):
            fcff_unlevered = None

    return FcHistory(
        years=years, cfo=_as_list(cfo_series), capex=_as_list(capex_series),
        fcf=_as_list(fcf_series), interest_paid=interest_paid,
        tax_rate=tax_rate, fcff_unlevered=fcff_unlevered,
    )
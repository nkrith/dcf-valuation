"""
Domain-of-validity check for the FCFF DCF.

An enterprise (free-cash-flow-to-the-firm) valuation presumes that debt is a
source of financing, that capital expenditure and working capital describe
reinvestment, and that operating income is separable from financing income.
Those premises fail structurally for:

  * Banks and other lenders — debt is raw material, not financing; there is
    no meaningful 'revenue less operating expenses' EBIT, and capital
    expenditure is not the relevant notion of reinvestment (regulatory
    capital is).
  * Insurance carriers — the same inversion of financing and operations, plus
    reserve accounting that dominates the income statement.
  * REITs — depreciation of real property is a large accounting charge that
    bears little relation to economic wear, so NOPAT and reinvestment are
    distorted; REITs are valued on FFO/AFFO or NAV.

The engine previously failed on such firms with a parsing error ("Could not
find CapEx"), or — worse — produced a numeric result for those that happened
to parse (e.g. an insurer valued at +900% upside). Both are undesirable: the
former is uninformative, the latter contaminates cross-sectional statistics.

This module classifies a firm from its vendor sector/industry and raises
NotApplicableError with the reason, so batch runs can report an explicit
"outside model domain" category, separate from genuine failures. The 41
failures in the S&P 500 baseline run were 40 financials/REITs and 1
unexplained (VEEV) — this check makes that boundary explicit.

Damodaran discusses these boundaries in Investment Valuation, ch. 21
(financial service firms) and ch. 22 (real estate).
"""

from __future__ import annotations

from typing import Optional


class NotApplicableError(ValueError):
    """Raised when the FCFF framework does not apply to the firm's business model."""

    def __init__(self, message: str, category: str = "not_applicable"):
        super().__init__(message)
        self.category = category


# Vendor (yfinance) industry labels for which FCFF DCF is structurally inapplicable.
# Matching is case-insensitive substring on the industry string.
_EXCLUDED_INDUSTRY_TOKENS = [
    "bank",                    # Banks—Diversified, Banks—Regional
    "insurance—life", "insurance—property", "insurance—diversified",
    "insurance—reinsurance", "insurance—specialty",
    "insurance - life", "insurance - property", "insurance - diversified",
    "insurance - reinsurance", "insurance - specialty",
    "asset management",
    "capital markets",
    "credit services",
    "mortgage finance",
    "financial conglomerates",
    "reit",                    # all REIT sub-industries
]

# Industries that sit under 'Financial Services' but ARE valid FCFF businesses
# (fee-based, no balance-sheet intermediation). Explicit allow-list.
_ALLOWED_FINANCIAL_INDUSTRY_TOKENS = [
    "financial data & stock exchanges",
    "financial data and stock exchanges",
    "insurance brokers",
]


def classify(sector: Optional[str], industry: Optional[str]) -> tuple[bool, str]:
    """
    Return (applicable, reason).

    `reason` is a short category label for reporting: 'ok', 'bank',
    'insurance', 'asset_management', 'capital_markets', 'credit_services',
    'reit', 'financial_other'.
    """
    ind = (industry or "").strip().lower()
    sec = (sector or "").strip().lower()

    for tok in _ALLOWED_FINANCIAL_INDUSTRY_TOKENS:
        if tok in ind:
            return True, "ok"

    if "reit" in ind:
        return False, "reit"
    if "bank" in ind:
        return False, "bank"
    if ind.startswith("insurance"):
        return False, "insurance"
    if "asset management" in ind:
        return False, "asset_management"
    if "capital markets" in ind:
        return False, "capital_markets"
    if "credit services" in ind or "mortgage finance" in ind:
        return False, "credit_services"
    if "financial conglomerates" in ind:
        return False, "financial_other"

    # Sector-level catch: any remaining 'Financial Services' industry not on
    # the allow-list is treated as outside the domain, conservatively.
    if sec == "financial services":
        return False, "financial_other"

    return True, "ok"


def check_dcf_applicability(
    sector: Optional[str],
    industry: Optional[str],
    *,
    force: bool = False,
) -> str:
    """
    Raise NotApplicableError if the FCFF DCF should not be applied to this
    firm, unless `force` is set. Returns the category label ('ok' when
    applicable, or the exclusion category when forced through).
    """
    applicable, reason = classify(sector, industry)
    if applicable or force:
        return reason
    raise NotApplicableError(
        f"FCFF DCF is not applicable to this business model "
        f"(sector={sector!r}, industry={industry!r}, category={reason}). "
        f"Banks, insurers, asset managers, credit providers and REITs require "
        f"equity-based or FFO/NAV-based valuation. Use --force to override.",
        category=reason,
    )

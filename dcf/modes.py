"""
Valuation modes and the policy sets they imply.

The engine supports one valuation core and several *modes*, which differ only
in what information is available and which substitution policies are therefore
applied. The core (`forecasting.py`, `dcf_engine.py`) is identical across all
of them; that invariance is what makes the public-versus-private comparison a
measurement rather than a demonstration.

Two independent switches define a mode:

    data source     : where the financial statements come from
    market info     : whether price, market capitalisation and vendor beta
                      are available to the valuation

Four modes result:

    PUBLIC            statements from a market data vendor, market info available.
                      The baseline. Behaviour is frozen at tag v2.0-baseline.

    PSEUDO_PRIVATE_A  statements from a vendor, market info withheld. Applies
                      only the substitutions *forced* by the missing data:
                      bottom-up beta, target capital structure, non-market size
                      proxies. Nothing is added. Answers: what does it cost to
                      lose the market observables alone?

    PSEUDO_PRIVATE_B  as A, plus the private-company overlays: small-firm
                      credit table, size premium. Answers: what does the full
                      private methodology produce? The difference B - A is the
                      incremental effect of the private assumptions.

    PRIVATE           statements from a manual input file. Market info does not
                      exist. Same policies as B, plus the ownership-interest
                      adjustment layer (diversification, marketability).

Why A and B are separated: moving a listed company into private mode changes
two things at once — the information set shrinks, and private-company risk
assumptions are imposed. Reporting a single error figure would confound them.
See thesis Section 3.5.

Reference: Damodaran, A. (2002). Investment valuation (2nd ed.), Ch. 24.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ValuationMode(str, Enum):
    PUBLIC = "public"
    PSEUDO_PRIVATE_A = "pseudo_private_a"
    PSEUDO_PRIVATE_B = "pseudo_private_b"
    PRIVATE = "private"

    @property
    def market_info_available(self) -> bool:
        """True only for PUBLIC. Everything else values blind."""
        return self is ValuationMode.PUBLIC

    @property
    def is_pseudo(self) -> bool:
        """True for the two validation modes, which read vendor statements."""
        return self in (ValuationMode.PSEUDO_PRIVATE_A,
                        ValuationMode.PSEUDO_PRIVATE_B)


# ---------------------------------------------------------------------------
# Size basis
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SizeBasis:
    """
    How firm size is measured when a size-dependent rule is applied.

    Damodaran's interest-coverage tables split on market capitalisation at
    roughly $5bn. That quantity does not exist for an unlisted firm, so a
    non-market proxy is required. Revenue is used, with a threshold chosen to
    approximate the market-cap split; the calibration is an assumption of this
    framework and is recorded as such in the thesis.

        kind   : "market_cap" | "revenue" | "forced"
        value  : the measured quantity (ignored when kind == "forced")
        forced : "large" | "small", used only when kind == "forced"
    """
    kind: str
    value: float = 0.0
    forced: Optional[str] = None

    @staticmethod
    def from_market_cap(market_cap: float) -> "SizeBasis":
        return SizeBasis(kind="market_cap", value=float(market_cap))

    @staticmethod
    def from_revenue(revenue: float) -> "SizeBasis":
        return SizeBasis(kind="revenue", value=float(revenue))

    @staticmethod
    def force(table: str) -> "SizeBasis":
        if table not in ("large", "small"):
            raise ValueError(f"forced table must be 'large' or 'small', got {table!r}")
        return SizeBasis(kind="forced", forced=table)


# Thresholds. The market-cap figure is Damodaran's; the revenue figure is a
# proxy for it and is an assumption of this framework, not a published value.
LARGE_FIRM_MARKET_CAP = 5e9
LARGE_FIRM_REVENUE = 2e9
REVENUE_PROXY_NOTE = (
    "Revenue threshold of $2bn is a proxy for Damodaran's $5bn market-cap "
    "split, calibrated on the observed revenue multiple of the listed "
    "universe. The calibration is an assumption of this framework."
)


# ---------------------------------------------------------------------------
# Policy set
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PolicySet:
    """
    The substitution rules that apply in a given mode.

    Every field answers one question: when the market observable is missing,
    what is used instead? Grouped so that a reader of Chapter 3 can map each
    line to a source.
    """

    mode: ValuationMode

    # --- forecast horizon -------------------------------------------------
    # PUBLIC buckets the horizon on market capitalisation. That quantity is
    # unavailable without a listing, so the blind modes bucket on revenue
    # scale instead. The substitution is itself part of what Experiment A
    # measures: losing the market cap means losing the rule that used it.
    horizon_basis: str          # "market_cap" | "revenue"

    # --- beta -------------------------------------------------------------
    # PUBLIC may use the vendor beta directly or adjust it. Blind modes have
    # no vendor beta and no market value of equity, so beta is always built
    # bottom-up from industry data and relevered at the target structure.
    beta_method: str            # "vendor" | "bottom_up"

    # --- capital structure ------------------------------------------------
    # PUBLIC weights WACC with the observed market capitalisation. Blind modes
    # resolve a single target debt-to-equity ratio and apply it consistently
    # to the beta relevering, the WACC weights and the synthetic rating —
    # Damodaran states this consistency as a requirement, not a suggestion.
    capital_structure: str      # "market_values" | "target"
    # Damodaran offers two routes out of the weighting circularity: adopt a
    # synthetic structure, or iterate until the value used and the value
    # implied agree. The synthetic route is the default here, for a reason
    # specific to this experiment rather than to valuation practice. PUBLIC
    # reads its weights off one external number, the market capitalisation.
    # Replacing that with an iterative solve would change the *method* as
    # well as the data source, and the ablation would then be measuring two
    # things at once. An industry-average ratio is also an external number,
    # so the substitution stays clean. Iteration remains available as a
    # sensitivity, reported separately.
    capital_structure_iterate: bool

    # --- beta bounds ------------------------------------------------------
    # Guards against implausible values. Deliberately NOT harmonised across
    # modes: the tighter public range was designed to catch corrupt vendor
    # data, and imposing it on an industry-average estimator that does not
    # need it would be a second, undocumented change to the ablation. Both
    # the bound and whether it binds are recorded, so the effect can be
    # reported rather than absorbed silently.
    beta_bounds: tuple

    # --- cost of debt -----------------------------------------------------
    # The coverage table is selected by size. PUBLIC uses market cap; blind
    # modes use revenue; B forces the small-firm table because Damodaran
    # provides it specifically for firms of private-company scale.
    credit_size_basis: str      # "market_cap" | "revenue" | "small"
    # Whether interest expense may be SYNTHESISED from a target debt level
    # when none is reported. Setting it does not force synthesis: the caller
    # first looks for a reliable reported figure and only falls through when
    # there is none.
    #
    # Both pseudo-private conditions set this False. They value listed
    # companies whose income statements are fully available, and hiding the
    # share price does not hide the interest expense. Synthesising it there
    # would remove accounting information the ablation is not supposed to
    # touch, and the measured effect would then mix two withdrawals.
    #
    # Note that this is a different circularity from the one in the
    # cost-of-capital weights, and resolving one leaves the other untouched.
    # The weights close on the market value of equity; this one closes on the
    # interest expense. Only the second arises when interest is reported.
    credit_iterative: bool

    # --- premia -----------------------------------------------------------
    # Added in B and PRIVATE only, so that A isolates the information effect.
    size_premium: bool

    # --- ownership interest ----------------------------------------------
    # Diversification and marketability are independent dimensions and are
    # resolved per valuation in PRIVATE mode. Both pseudo-private modes score
    # against market prices, which are set by diversified investors holding
    # marketable securities, so neither adjustment applies there.
    ownership_adjustment: bool

    def describe(self) -> str:
        """One-line summary for logs and provenance output."""
        return (
            f"mode={self.mode.value} horizon={self.horizon_basis} "
            f"beta={self.beta_method}{self.beta_bounds} "
            f"capstruct={self.capital_structure}"
            f"{'+iter' if self.capital_structure_iterate else ''} "
            f"credit={self.credit_size_basis}"
            f"{'+iter' if self.credit_iterative else ''} "
            f"size_premium={self.size_premium} "
            f"ownership_adj={self.ownership_adjustment}"
        )


_POLICIES = {
    ValuationMode.PUBLIC: PolicySet(
        mode=ValuationMode.PUBLIC,
        horizon_basis="market_cap",
        beta_method="vendor",
        capital_structure="market_values",
        capital_structure_iterate=False,
        beta_bounds=(0.6, 1.8),
        credit_size_basis="market_cap",
        credit_iterative=False,
        size_premium=False,
        ownership_adjustment=False,
    ),
    ValuationMode.PSEUDO_PRIVATE_A: PolicySet(
        mode=ValuationMode.PSEUDO_PRIVATE_A,
        horizon_basis="revenue",
        beta_method="bottom_up",
        capital_structure="target",
        capital_structure_iterate=False,
        beta_bounds=(0.6, 2.0),
        credit_size_basis="revenue",
        credit_iterative=False,
        size_premium=False,
        ownership_adjustment=False,
    ),
    ValuationMode.PSEUDO_PRIVATE_B: PolicySet(
        mode=ValuationMode.PSEUDO_PRIVATE_B,
        horizon_basis="revenue",
        beta_method="bottom_up",
        capital_structure="target",
        capital_structure_iterate=False,
        beta_bounds=(0.6, 2.0),
        credit_size_basis="small",
        credit_iterative=False,
        size_premium=True,
        ownership_adjustment=False,
    ),
    ValuationMode.PRIVATE: PolicySet(
        mode=ValuationMode.PRIVATE,
        horizon_basis="revenue",
        beta_method="bottom_up",
        capital_structure="target",
        capital_structure_iterate=False,
        beta_bounds=(0.6, 2.0),
        credit_size_basis="small",
        credit_iterative=True,
        size_premium=True,
        ownership_adjustment=True,
    ),
}


def resolve_policy(mode: ValuationMode) -> PolicySet:
    """Return the policy set for a mode."""
    try:
        return _POLICIES[mode]
    except KeyError:
        raise ValueError(f"No policy defined for mode {mode!r}") from None


# ---------------------------------------------------------------------------
# Structural blindness
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HiddenTruth:
    """
    Market observables withheld from the valuation in the pseudo-private modes.

    This object is held by the evaluation harness and is never passed to the
    valuation pipeline. Blindness is therefore enforced by construction: the
    engine cannot read a field it was never given, so the guarantee does not
    depend on the discipline of whoever writes the calling code.

    Scoring happens in the harness after the valuation returns.
    """
    ticker: str
    price: float
    market_cap: float
    vendor_beta: Optional[float]

    def score(self, intrinsic_price: float) -> dict:
        """
        Compare a blind valuation against the withheld price.

        Returned as a dict rather than a float because Chapter 5 reports the
        signed error, the absolute percentage error and the direction, and
        computing them in one place keeps their definitions consistent across
        the single-company and batch paths.

        Note on terminology: this is deviation from an observed market price,
        not accuracy against intrinsic value, which is unobservable. See
        thesis Section 1.3.
        """
        if self.price <= 0:
            raise ValueError(f"{self.ticker}: withheld price must be positive")
        signed = (intrinsic_price - self.price) / self.price
        return {
            "ticker": self.ticker,
            "market_price": self.price,
            "intrinsic_price": intrinsic_price,
            "signed_error": signed,
            "abs_pct_error": abs(signed),
            "direction": "over" if signed > 0 else "under",
        }


def split_snapshot(snapshot) -> tuple[float, HiddenTruth]:
    """
    Separate a vendor market snapshot into what the blind pipeline may see and
    what it may not.

    Returns the diluted share count — a reported quantity that an unlisted
    firm also possesses, from its share register — and a HiddenTruth holding
    the price, market capitalisation and vendor beta.

    Callers in the pseudo-private modes must pass only the share count onward.
    Passing the HiddenTruth into the valuation defeats the purpose of the
    experiment and invalidates every result computed from it.
    """
    if snapshot.shares_outstanding is None or snapshot.shares_outstanding <= 0:
        raise ValueError("share count is required and must be positive")
    hidden = HiddenTruth(
        ticker=getattr(snapshot, "ticker", ""),
        price=snapshot.price,
        market_cap=snapshot.market_cap,
        vendor_beta=snapshot.beta,
    )
    return float(snapshot.shares_outstanding), hidden
"""
Synthetic credit rating and default spread (Damodaran).

The pre-tax cost of debt should reflect a firm's ability to service its
obligations, not its size. Damodaran's approach maps the interest coverage
ratio (EBIT / interest expense) to a synthetic bond rating, and each rating to
a default spread over the risk-free rate:

    Rd = Rf + default spread(rating(coverage))

Two threshold tables are used, because coverage requirements differ by size:
large firms obtain a given rating at lower coverage than small firms,
reflecting greater stability and access to capital.

This is essential for private companies, which carry no agency rating and no
traded bonds: the synthetic rating is the only systematic way to price their
debt. It therefore serves both the public baseline and the private extension.


SIZE BASIS
----------
Damodaran splits the tables on market capitalisation, which does not exist for
an unlisted firm. The size measure is therefore abstracted behind SizeBasis
(see modes.py), which supports three forms:

    market_cap  the published rule; used in PUBLIC mode
    revenue     a non-market proxy; used in the blind modes
    forced      an explicit table choice, used where the private-company
                overlay applies the small-firm table by construction

The revenue threshold is a proxy for the market-cap split and is an assumption
of this framework, not a published figure. It is recorded in the provenance
output so that a reader can see which table was applied and why.


CIRCULARITY IN PRIVATE MODE
---------------------------
With a reported income statement the calculation is a single pass: coverage
comes from actual interest expense, the rating from coverage, the spread from
the rating.

With a *target* capital structure there is no reported interest expense. It
must be synthesised as target debt multiplied by the cost of debt — but the
cost of debt is what the rating produces, the rating comes from coverage, and
coverage needs the interest expense. The chain closes on itself:

    target debt -> interest -> coverage -> rating -> spread -> Rd -> interest

`synthetic_rating_iterative` resolves this by fixed-point iteration, starting
from an optimistic rating and converging downward. Because the mapping is
monotone but discrete, the iteration can settle into a two-cycle between
adjacent ratings; the solver detects this and takes the more conservative of
the two rather than looping. Non-convergence is reported, never silently
ignored.

This is the second convergence problem in the private pipeline, alongside the
WACC circularity, and both arise from the same cause: the absence of market
observables forces a target-based approach.


DATA VINTAGE
------------
The coverage-to-rating thresholds and the rating-to-spread figures come from
different vintages and must not be conflated. Damodaran's low-market-cap
coverage bands were constructed from rated firms around 1999-2000 and have
been stable since; the default spreads are refreshed continuously and drift
with credit conditions. The spread snapshot date is recorded below and should
be cited with a date in the thesis.

References: Damodaran, A. (2002). Investment valuation (2nd ed.), Ch. 8 and
Ch. 24; Damodaran Online, "Ratings, Interest Coverage Ratios and Default
Spread".
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

from dcf.modes import (
    SizeBasis,
    LARGE_FIRM_MARKET_CAP,
    LARGE_FIRM_REVENUE,
)

log = logging.getLogger(__name__)

# (min_coverage_inclusive, rating, default_spread)
# Coverage thresholds for LARGE firms.
_LARGE = [
    (8.50, "AAA", 0.0059),
    (6.50, "AA",  0.0070),
    (5.50, "A+",  0.0092),
    (4.25, "A",   0.0107),
    (3.00, "A-",  0.0121),
    (2.50, "BBB", 0.0147),
    (2.25, "BB+", 0.0174),
    (2.00, "BB",  0.0221),
    (1.75, "B+",  0.0314),
    (1.50, "B",   0.0361),
    (1.25, "B-",  0.0524),
    (0.80, "CCC", 0.0851),
    (0.65, "CC",  0.1178),
    (0.20, "C",   0.1700),
    (-math.inf, "D", 0.2000),
]

# Coverage thresholds for SMALL firms. Same spreads.
#
# Note on the published table: Damodaran's small-firm bands specify C as
# coverage between 0.50 and 0.80 and D as below 0.65, which overlap. The
# implementation resolves this transcription ambiguity by treating coverage
# below 0.50 as D. The resolution is this framework's, not Damodaran's, and
# should be attributed accordingly in the thesis.
_SMALL = [
    (12.50, "AAA", 0.0059),
    (9.50,  "AA",  0.0070),
    (7.50,  "A+",  0.0092),
    (6.00,  "A",   0.0107),
    (4.50,  "A-",  0.0121),
    (4.00,  "BBB", 0.0147),
    (3.50,  "BB+", 0.0174),
    (3.00,  "BB",  0.0221),
    (2.50,  "B+",  0.0314),
    (2.00,  "B",   0.0361),
    (1.50,  "B-",  0.0524),
    (1.25,  "CCC", 0.0851),
    (0.80,  "CC",  0.1178),
    (0.50,  "C",   0.1700),
    (-math.inf, "D", 0.2000),
]

# Retained for callers that import it. Prefer modes.LARGE_FIRM_MARKET_CAP.
LARGE_FIRM_THRESHOLD = LARGE_FIRM_MARKET_CAP

SPREAD_SNAPSHOT = "Damodaran ratings table, early-2025 vintage"
COVERAGE_TABLE_VINTAGE = "Damodaran coverage bands, small-firm table c. 1999-2000"

# Ratings ordered from strongest to weakest, for cycle resolution.
_RATING_ORDER = [r for _, r, _ in _LARGE]


@dataclass(frozen=True)
class SyntheticRating:
    coverage: Optional[float]     # EBIT / interest expense (None if undefined)
    rating: str
    default_spread: float
    table: str                    # "large" | "small"
    basis: str                    # how coverage was determined
    # Populated only by the iterative solver.
    iterations: Optional[int] = None
    converged: Optional[bool] = None
    implied_interest: Optional[float] = None


# ---------------------------------------------------------------------------
# Table selection
# ---------------------------------------------------------------------------

def select_table(size: SizeBasis) -> tuple[list, str, str]:
    """
    Choose the coverage table from the size basis.

    Returns (table, name, basis_description). The description flows into the
    provenance record so that a reader can see not only which table was used
    but on what measurement the choice rested.
    """
    if size.kind == "forced":
        table = _LARGE if size.forced == "large" else _SMALL
        return table, size.forced, f"forced:{size.forced}"

    if size.kind == "market_cap":
        is_large = size.value > LARGE_FIRM_MARKET_CAP
        table = _LARGE if is_large else _SMALL
        name = "large" if is_large else "small"
        return table, name, f"market_cap:{size.value:.3g}"

    if size.kind == "revenue":
        is_large = size.value > LARGE_FIRM_REVENUE
        table = _LARGE if is_large else _SMALL
        name = "large" if is_large else "small"
        return table, name, f"revenue_proxy:{size.value:.3g}"

    raise ValueError(f"Unknown size basis kind {size.kind!r}")


def _rating_from_coverage(coverage: float, table: list) -> tuple[str, float]:
    for min_cov, rating, spread in table:
        if coverage >= min_cov:
            return rating, spread
    last = table[-1]
    return last[1], last[2]


# ---------------------------------------------------------------------------
# Single-pass rating (reported interest expense available)
# ---------------------------------------------------------------------------

def synthetic_rating(
    ebit: float,
    interest_expense: Optional[float],
    size: Optional[SizeBasis] = None,
    total_debt: float = 0.0,
    *,
    market_cap: Optional[float] = None,
) -> SyntheticRating:
    """
    Derive a synthetic rating from reported interest coverage.

    `size` is the preferred argument. `market_cap` is accepted for backward
    compatibility with existing callers and is converted internally, so that
    PUBLIC-mode behaviour is unchanged and the frozen baseline remains
    reproducible.

    Handling of edge cases follows Damodaran's guidance:
      * No debt: default risk is immaterial; the highest rating is assigned.
        The cost of debt then barely affects WACC because the debt weight is
        near zero.
      * Debt present but interest expense not reported: coverage cannot be
        measured; a mid-investment-grade rating (BBB) is assumed and flagged.
      * Zero or negative EBIT with debt outstanding: coverage is non-positive;
        the lowest rating applies.
    """
    if size is None:
        if market_cap is None:
            raise TypeError("synthetic_rating requires either `size` or `market_cap`")
        size = SizeBasis.from_market_cap(market_cap)

    table, table_name, size_basis_desc = select_table(size)

    if total_debt <= 0.0:
        return SyntheticRating(None, table[0][1], table[0][2], table_name,
                               f"no_debt|{size_basis_desc}")

    if interest_expense is None or interest_expense <= 0.0:
        bbb = next(r for r in table if r[1] == "BBB")
        log.info("Synthetic rating: interest expense unavailable with debt %.0f; assuming BBB",
                 total_debt)
        return SyntheticRating(None, bbb[1], bbb[2], table_name,
                               f"interest_unavailable->BBB|{size_basis_desc}")

    coverage = ebit / interest_expense
    rating, spread = _rating_from_coverage(coverage, table)
    return SyntheticRating(coverage, rating, spread, table_name,
                           f"coverage|{size_basis_desc}")


# ---------------------------------------------------------------------------
# Iterative rating (target capital structure, no reported interest)
# ---------------------------------------------------------------------------

def synthetic_rating_iterative(
    ebit: float,
    target_debt: float,
    rf: float,
    size: SizeBasis,
    *,
    max_iterations: int = 20,
    max_spread: float = 0.20,
) -> SyntheticRating:
    """
    Resolve the rating when interest expense is implied by a target debt level
    rather than reported.

    Fixed-point iteration:

        rating_k -> spread_k -> Rd_k = Rf + spread_k
                 -> interest_k = target_debt * Rd_k
                 -> coverage_k = EBIT / interest_k
                 -> rating_{k+1}

    Starting from the strongest rating makes the first implied interest charge
    the smallest possible and therefore the first coverage the most generous;
    the iteration then walks downward to a fixed point. Because the coverage
    bands are discrete the sequence may enter a two-cycle between adjacent
    ratings, in which case the weaker of the two is taken. That is the
    conservative choice: it prices the debt higher and lowers the valuation,
    so the framework does not resolve its own ambiguity in a direction that
    flatters the result.

    Returns a SyntheticRating with `iterations`, `converged` and
    `implied_interest` populated. A non-converged result is returned rather
    than raised, with converged=False, so that a batch run records the failure
    for that company instead of aborting.
    """
    table, table_name, size_basis_desc = select_table(size)

    if target_debt <= 0.0:
        return SyntheticRating(None, table[0][1], table[0][2], table_name,
                               f"no_debt|{size_basis_desc}",
                               iterations=0, converged=True, implied_interest=0.0)

    rating, spread = table[0][1], table[0][2]
    seen: list[str] = []
    coverage = None
    interest = None

    for i in range(1, max_iterations + 1):
        rd = rf + min(spread, max_spread)
        interest = target_debt * rd
        if interest <= 0.0:
            break
        coverage = ebit / interest
        new_rating, new_spread = _rating_from_coverage(coverage, table)

        if new_rating == rating:
            log.info("Synthetic rating converged in %d iterations: coverage=%.2f "
                     "rating=%s spread=%.2f%% [%s table]",
                     i, coverage, rating, spread * 100, table_name)
            return SyntheticRating(coverage, rating, spread, table_name,
                                   f"iterative_coverage|{size_basis_desc}",
                                   iterations=i, converged=True,
                                   implied_interest=interest)

        if new_rating in seen:
            # Two-cycle between adjacent bands. Take the weaker rating.
            cycle = [new_rating, rating]
            weakest = max(cycle, key=lambda r: _RATING_ORDER.index(r))
            spread_w = next(s for _, r, s in table if r == weakest)
            log.info("Synthetic rating oscillated between %s; taking weaker (%s) "
                     "after %d iterations [%s table]",
                     "/".join(cycle), weakest, i, table_name)
            rd_w = rf + min(spread_w, max_spread)
            interest_w = target_debt * rd_w
            return SyntheticRating(ebit / interest_w if interest_w > 0 else None,
                                   weakest, spread_w, table_name,
                                   f"iterative_cycle_resolved|{size_basis_desc}",
                                   iterations=i, converged=True,
                                   implied_interest=interest_w)

        seen.append(rating)
        rating, spread = new_rating, new_spread

    log.warning("Synthetic rating did not converge in %d iterations "
                "(last rating=%s, coverage=%s); returning last value",
                max_iterations, rating,
                f"{coverage:.2f}" if coverage is not None else "n/a")
    return SyntheticRating(coverage, rating, spread, table_name,
                           f"iterative_no_convergence|{size_basis_desc}",
                           iterations=max_iterations, converged=False,
                           implied_interest=interest)


# ---------------------------------------------------------------------------
# Cost of debt
# ---------------------------------------------------------------------------

def pre_tax_cost_of_debt(
    rf: float,
    ebit: float,
    interest_expense: Optional[float] = None,
    size: Optional[SizeBasis] = None,
    total_debt: float = 0.0,
    max_spread: float = 0.20,
    *,
    market_cap: Optional[float] = None,
    iterative: bool = False,
    target_debt: Optional[float] = None,
) -> tuple[float, SyntheticRating]:
    """
    Rd = Rf + default spread, with the spread capped at `max_spread`.

    Two paths:

      iterative=False  reported interest expense is available. Single pass.
                       This is the PUBLIC-mode path and its behaviour is
                       unchanged from the frozen baseline.

      iterative=True   interest is implied by `target_debt`. Fixed-point
                       solve. This is the blind-mode path.

    `market_cap` is retained as a keyword for backward compatibility with the
    existing callers in app.py and batch.py; passing it is equivalent to
    passing SizeBasis.from_market_cap(...).
    """
    if size is None:
        if market_cap is None:
            raise TypeError("pre_tax_cost_of_debt requires either `size` or `market_cap`")
        size = SizeBasis.from_market_cap(market_cap)

    if iterative:
        if target_debt is None:
            raise TypeError("iterative=True requires `target_debt`")
        sr = synthetic_rating_iterative(ebit=ebit, target_debt=target_debt,
                                        rf=rf, size=size, max_spread=max_spread)
    else:
        sr = synthetic_rating(ebit=ebit, interest_expense=interest_expense,
                              size=size, total_debt=total_debt)

    spread = min(sr.default_spread, max_spread)
    rd = rf + spread
    log.info("Cost of debt (synthetic%s): coverage=%s rating=%s spread=%.2f%% "
             "-> Rd=%.2f%% [%s table, %s]",
             "/iterative" if iterative else "",
             f"{sr.coverage:.2f}" if sr.coverage is not None else "n/a",
             sr.rating, spread * 100, rd * 100, sr.table, sr.basis)
    return rd, sr
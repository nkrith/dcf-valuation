"""
Capital structure for firms without an observable market value of equity.

THE PROBLEM
-----------
The weights in the weighted average cost of capital are market-value weights.
For a listed firm the market value of equity is observable, so the weights are
read off directly. For an unlisted firm it is not — and it is precisely the
quantity the valuation exists to estimate. The cost of capital is needed to
value the equity, and the equity value is needed to weight the cost of capital.

The same circularity reaches the beta: Hamada relevering needs a debt-to-equity
ratio, which needs the equity value.

Damodaran (2002, Ch. 24) sets out two routes and states the consistency
requirement in strong terms: whichever leverage assumption is adopted must be
carried through the beta relevering *and* the cost of capital weights. Mixing
an industry-average ratio in one place with a book ratio in another is an
error, not a simplification.

    Route 1 - synthetic capital structure
        Adopt the industry-average debt-to-equity ratio, or a target ratio if
        management supplies one, and apply it consistently. No iteration.

    Route 2 - iteration
        Begin from the book ratio, value the firm, recompute the ratio from the
        estimated equity value, and repeat until the values used in the cost of
        capital converge on the values estimated. Damodaran states that the
        iteration always converges.


WHAT THIS MODULE DOES
---------------------
Route 1 is the primary method. Route 2 is available as a sensitivity and is
off by default.

That ordering was reversed after the first full run, on two grounds.

The experimental one is decisive. The public baseline reads its cost-of-capital
weights off a single external number, the market capitalisation. Replacing that
with an iterative solve changes the *method* as well as the data source, so an
ablation built on it measures two things at once and can attribute neither. An
industry-average ratio is also a single external number, which keeps the
substitution clean: one exogenous input swapped for another.

The empirical one is that Route 2 failed on 91 of 417 companies in testing,
almost all of them by driving equity negative during the search. The cause is
the starting point rather than the method. Damodaran's description begins the
iteration from the book ratio, but book equity is a historic-cost figure that
for a profitable firm sits far below the market value the iteration is trying
to find. Starting there means starting deep in the unstable region, where a
high ratio raises the beta, which raises the cost of capital, which lowers the
value, which raises the ratio again. Route 2 now starts from the industry
average instead, which is already a market-value ratio and therefore close to
the answer.

There is a residual inconsistency worth stating rather than hiding. Under Route
1 the beta and the weights use the target ratio, while the interest coverage
behind the synthetic rating uses the debt the firm actually carries. Damodaran
requires the leverage assumption to be consistent throughout, and strictly this
is not. The defence is that coverage answers a different question - whether the
firm can service the obligations it has now - and the alternative reintroduces
the circularity Route 1 exists to avoid. Route 2 is the only fully consistent
treatment, which is a further reason to retain it as a sensitivity.

The solver is deliberately generic: it takes a callable mapping a
debt-to-equity ratio to an equity value and knows nothing about the discounted
cash flow engine. The engine therefore remains frozen - the solver calls it,
never modifies it - and the solver itself can be tested without market data.


ON CONVERGENCE
--------------
The iteration is a positive feedback loop. A higher equity value lowers the
debt-to-equity ratio, which lowers the relevered beta, which lowers the cost of
equity and the cost of capital, which raises the equity value further. The loop
is damped in practice because each link is sublinear, but it is not guaranteed
to be, and with an aggressive starting point it can oscillate.

Three safeguards, in order of how often they matter:

  * under-relaxation, so each step moves only part of the way to the new
    estimate, which suppresses oscillation;
  * bounds on the ratio, so a divergent path is caught rather than followed;
  * an iteration cap with explicit non-convergence reporting, so that a batch
    records the failure for that company and moves on.

Non-convergence is returned as a result, never raised. A company that fails to
converge is a finding about the method, and the thesis should report how many
did.

Reference: Damodaran, A. (2002). Investment valuation (2nd ed.), Ch. 24.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

from dcf.industry_data import load_damodaran_dataset, find_industry_row

log = logging.getLogger(__name__)

# Bounds on the debt-to-equity ratio explored by the solver. The upper bound is
# well above the highest industry average in Damodaran's dataset (~3.6) and is
# there to catch divergence, not to express a view about leverage.
DE_MIN = 0.0
DE_MAX = 5.0

# Used when neither the firm's own books nor its industry yield a usable ratio.
# Approximately the median industry debt-to-equity ratio in Damodaran's
# dataset. A last resort, always flagged in the result basis.
DEFAULT_DE = 0.28


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CapitalStructureSolution:
    """
    The resolved leverage assumption and how it was arrived at.

    `de_ratio` is the single number that must be used for the beta relevering,
    the cost of capital weights and the debt level behind the synthetic rating.
    Using it in one place and something else in another is the inconsistency
    Damodaran warns against.
    """
    de_ratio: float
    debt_weight: float
    equity_weight: float
    basis: str                        # how it was resolved
    iterations: Optional[int] = None
    converged: Optional[bool] = None
    equity_value: Optional[float] = None
    industry_name: Optional[str] = None
    starting_de: Optional[float] = None

    def describe(self) -> str:
        return (f"D/E={self.de_ratio:.3f} (wd={self.debt_weight:.3f}) "
                f"basis={self.basis}"
                + (f" iters={self.iterations}" if self.iterations is not None else "")
                + ("" if self.converged is not False else " NOT-CONVERGED"))


def weights_from_de(de_ratio: float) -> tuple[float, float]:
    """
    Convert a debt-to-equity ratio into cost-of-capital weights.

        wd = (D/E) / (1 + D/E)      we = 1 / (1 + D/E)

    Note that the weights follow from the *ratio* alone. No absolute equity
    value is required at this step, which is why Route 1 needs no iteration:
    adopting a target ratio dissolves the weighting half of the circularity
    outright. What it does not dissolve is the debt *level* needed for the
    interest coverage behind the synthetic rating, which still requires an
    absolute figure.
    """
    if de_ratio < 0:
        raise ValueError(f"debt-to-equity ratio cannot be negative: {de_ratio}")
    wd = de_ratio / (1.0 + de_ratio)
    return wd, 1.0 - wd


# ---------------------------------------------------------------------------
# Route 1 - industry target
# ---------------------------------------------------------------------------

def industry_de_ratio(industry_guess: str) -> tuple[Optional[float], Optional[str]]:
    """
    Industry-average debt-to-equity ratio from Damodaran's beta dataset.

    The dataset expresses this as a ratio, not a percentage (the median across
    industries is roughly 0.28). Reads the same cached snapshot as the beta
    lookup, so the leverage assumption and the unlevered beta come from one
    vintage - which matters, because the unlevered beta was computed by
    stripping out that same leverage.
    """
    try:
        df = load_damodaran_dataset("betas")
    except Exception as exc:
        log.warning("Damodaran betas dataset unavailable for D/E lookup: %s", exc)
        return None, None

    row = find_industry_row(df, industry_guess)
    if row is None:
        return None, None

    col = None
    for c in row.index:
        lc = str(c).lower()
        if "d/e" in lc or ("debt" in lc and "equity" in lc):
            col = c
            break

    ind_col = None
    for c in df.columns:
        lc = str(c).lower()
        if "industry" in lc and "name" in lc:
            ind_col = c
            break
    name = str(row[ind_col]) if ind_col else None

    if col is None:
        log.warning("Industry D/E: no debt-to-equity column found (columns: %s)",
                    list(row.index)[:12])
        return None, name

    try:
        val = float(row[col])
        if val != val:
            return None, name
    except (TypeError, ValueError):
        return None, name

    log.info("Industry D/E: column=%r industry=%s value=%.4f", col, name, val)
    return val, name


def resolve_target_de(
    *,
    industry_guess: str = "",
    management_target: Optional[float] = None,
    book_debt: Optional[float] = None,
    book_equity: Optional[float] = None,
) -> CapitalStructureSolution:
    """
    Route 1. Resolve a single leverage assumption without iteration.

    Preference order follows Damodaran's own: a target ratio supplied by
    management is used when available, since it states the policy the firm
    intends to follow; otherwise the industry average is adopted on the
    assumption that the firm's market leverage will come to resemble its
    sector's. The book ratio is used only as a last resort before the default,
    because Damodaran explicitly rejects substituting book for market leverage
    - the two can differ by a wide margin for a profitable firm whose equity
    has grown well beyond its book value.
    """
    if management_target is not None and management_target >= 0:
        de = _bound(management_target)
        wd, we = weights_from_de(de)
        return CapitalStructureSolution(de, wd, we, basis="management_target")

    ind_de, ind_name = industry_de_ratio(industry_guess)
    if ind_de is not None and ind_de >= 0:
        de = _bound(ind_de)
        wd, we = weights_from_de(de)
        return CapitalStructureSolution(de, wd, we, basis="industry_average",
                                        industry_name=ind_name)

    if book_debt is not None and book_equity is not None and book_equity > 0:
        de = _bound(book_debt / book_equity)
        wd, we = weights_from_de(de)
        log.warning("Capital structure: falling back to BOOK leverage (D/E=%.3f). "
                    "Damodaran advises against book weights; flagged in provenance.", de)
        return CapitalStructureSolution(de, wd, we, basis="book_fallback")

    wd, we = weights_from_de(DEFAULT_DE)
    log.warning("Capital structure: no industry, target or book data; "
                "using default D/E=%.2f", DEFAULT_DE)
    return CapitalStructureSolution(DEFAULT_DE, wd, we, basis="default_fallback")


# ---------------------------------------------------------------------------
# Route 2 - iteration
# ---------------------------------------------------------------------------

def solve_capital_structure(
    equity_from_de: Callable[[float], Optional[float]],
    *,
    book_debt: float,
    starting_de: float,
    fallback: CapitalStructureSolution,
    max_iterations: int = 30,
    tolerance: float = 1e-3,
    relaxation: float = 0.5,
) -> CapitalStructureSolution:
    """
    Route 2. Iterate the leverage assumption to a fixed point.

        de_k -> beta, Rd, WACC -> enterprise value -> equity value
             -> de_{k+1} = book_debt / equity
             -> de_k + relaxation * (de_{k+1} - de_k)

    `equity_from_de` is supplied by the caller and encapsulates everything
    between a leverage assumption and an equity value: the beta relevering, the
    synthetic rating, the cost of capital and the discounted cash flow itself.
    It returns None when the valuation fails for that leverage - a negative
    equity value, for instance - which the solver treats as a signal to stop
    and fall back rather than as an error.

    `relaxation` in (0, 1] damps the step. At 1.0 the solver jumps straight to
    each new estimate, which converges fastest when it converges and oscillates
    when it does not. The default of 0.5 trades a few extra iterations for
    stability, which is the right trade in a batch of hundreds of companies
    where no one inspects the individual paths.

    On failure to converge, `fallback` is returned with its basis annotated, so
    that a downstream reader can see both that the iteration was attempted and
    that it did not settle.
    """
    if not (0.0 < relaxation <= 1.0):
        raise ValueError(f"relaxation must be in (0, 1], got {relaxation}")
    if book_debt < 0:
        raise ValueError(f"book debt cannot be negative: {book_debt}")

    if book_debt == 0:
        wd, we = weights_from_de(0.0)
        log.info("Capital structure: no debt; D/E fixed at 0, no iteration needed")
        return CapitalStructureSolution(0.0, wd, we, basis="no_debt",
                                        iterations=0, converged=True,
                                        starting_de=starting_de)

    de = _bound(starting_de)
    last_equity: Optional[float] = None

    for i in range(1, max_iterations + 1):
        equity = equity_from_de(de)
        if equity is None or equity <= 0:
            log.warning("Capital structure: valuation returned non-positive equity "
                        "at D/E=%.3f (iteration %d); falling back to %s",
                        de, i, fallback.basis)
            return _annotate_fallback(fallback, i, starting_de,
                                      "iteration_failed_nonpositive_equity")

        last_equity = equity
        implied_de = book_debt / equity

        if implied_de > DE_MAX:
            log.warning("Capital structure: implied D/E %.2f exceeds bound %.1f "
                        "at iteration %d; falling back to %s",
                        implied_de, DE_MAX, i, fallback.basis)
            return _annotate_fallback(fallback, i, starting_de,
                                      "iteration_diverged")

        if abs(implied_de - de) < tolerance:
            wd, we = weights_from_de(de)
            log.info("Capital structure converged in %d iterations: D/E=%.4f "
                     "(wd=%.3f) equity=%.0f", i, de, wd, equity)
            return CapitalStructureSolution(de, wd, we, basis="iterated",
                                            iterations=i, converged=True,
                                            equity_value=equity,
                                            starting_de=starting_de)

        de = _bound(de + relaxation * (implied_de - de))

    log.warning("Capital structure did not converge in %d iterations "
                "(last D/E=%.4f); falling back to %s",
                max_iterations, de, fallback.basis)
    return _annotate_fallback(fallback, max_iterations, starting_de,
                              "iteration_no_convergence", last_equity)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bound(de: float) -> float:
    return max(DE_MIN, min(DE_MAX, float(de)))


def _annotate_fallback(
    fallback: CapitalStructureSolution,
    iterations: int,
    starting_de: float,
    reason: str,
    equity: Optional[float] = None,
) -> CapitalStructureSolution:
    """Return the Route 1 result, recording that Route 2 was attempted first."""
    return CapitalStructureSolution(
        de_ratio=fallback.de_ratio,
        debt_weight=fallback.debt_weight,
        equity_weight=fallback.equity_weight,
        basis=f"{reason}->{fallback.basis}",
        iterations=iterations,
        converged=False,
        equity_value=equity,
        industry_name=fallback.industry_name,
        starting_de=starting_de,
    )


def resolve_capital_structure(
    *,
    equity_from_de: Optional[Callable[[float], Optional[float]]] = None,
    industry_guess: str = "",
    management_target: Optional[float] = None,
    book_debt: float = 0.0,
    book_equity: Optional[float] = None,
    iterate: bool = False,
    max_iterations: int = 30,
    tolerance: float = 1e-3,
    relaxation: float = 0.5,
) -> CapitalStructureSolution:
    """
    Entry point. Resolves the leverage assumption by whichever route is
    available, and always reports which one was taken.

    Route 1 by default. With `iterate=True` and a valuation callable, Route 2
    is attempted first and Route 1 serves as its fallback. A management target
    short-circuits the iteration either way: if the firm has stated the
    structure it intends to hold, there is nothing to solve for.
    """
    fallback = resolve_target_de(
        industry_guess=industry_guess,
        management_target=management_target,
        book_debt=book_debt,
        book_equity=book_equity,
    )

    if management_target is not None:
        return fallback

    if not iterate or equity_from_de is None:
        return fallback

    # Start from the industry average rather than the book ratio. Book equity
    # is a historic-cost number that understates market equity for a
    # profitable firm, so the book ratio overstates leverage and places the
    # first iterate in the divergent region. See the module docstring.
    starting_de = fallback.de_ratio

    return solve_capital_structure(
        equity_from_de,
        book_debt=book_debt,
        starting_de=_bound(starting_de),
        fallback=fallback,
        max_iterations=max_iterations,
        tolerance=tolerance,
        relaxation=relaxation,
    )
"""
Beta selection and the cost of equity.

Three policies are available for a listed firm, and one for a firm without a
listing.

    raw           the vendor beta as reported
    mean_revert   Blume (1971) adjustment toward 1.0, then clamped
    damodaran     bottom-up from industry data, relevered to the firm's own
                  market debt-to-equity ratio
    bottom_up     bottom-up from industry data, relevered to a *ratio* rather
                  than to absolute market values

The first three require a market value of equity, a vendor beta, or both, and
are therefore available only in PUBLIC mode. `bottom_up` is the blind-mode
policy: it takes the leverage assumption as a ratio, which is what
capital_structure.py resolves, and needs no market data at all.

The distinction between `damodaran` and `bottom_up` is only in how leverage
reaches the relevering. Both apply Hamada; `damodaran` computes D/E from the
observed market capitalisation, `bottom_up` is handed the ratio directly. The
public-mode path is unchanged from the frozen baseline.


TOTAL BETA
----------
A beta measures the risk an investment adds to a diversified portfolio, and is
appropriate where the marginal investor is diversified. In a private firm the
owner is frequently the only equity investor and typically holds most of their
wealth in the business, so the market beta understates the risk they actually
bear. Damodaran's adjustment divides the market beta by the correlation of the
sector with the market:

    total beta = market beta / correlation

The correlation is estimated from the same comparable set used for the sector
beta, so the adjustment needs no data the bottom-up approach has not already
obtained.

Whether it applies is not a technical question but one about who the buyer is.
It is implemented here as an independent switch rather than being bundled with
the marketability discount, because the two are separate properties: a
diversified buyer can still acquire an interest that cannot readily be sold.
Both pseudo-private modes score against market prices, which are set by
diversified investors, so neither applies there.


SIZE PREMIUM
------------
Deliberately not given a default value. The empirical size effect (Banz, 1981;
Fama & French, 1992) is well documented, but the step from "small firms have
earned higher returns" to "add N basis points to this firm's cost of equity" is
a separate argument that the evidence does not settle, and Damodaran himself
has argued at length that the observed premium is better read as a failure of
the single-factor model than as a risk premium to be bolted onto it. Hard-coding
a number would import a contested assumption invisibly.

The premium is therefore a parameter defaulting to zero, and any non-zero value
must be supplied by the caller together with its source. Section 6.3 of the
thesis should record that the default is zero and why.

References: Blume, M. E. (1971); Hamada, R. S. (1972); Damodaran, A. (2002),
Investment valuation (2nd ed.), Ch. 24.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from dcf.industry_data import industry_unlevered_beta

log = logging.getLogger(__name__)

# Guards against corrupt vendor data. The unclamped value is always recorded so
# that a binding clamp is visible in provenance rather than silently applied.
VENDOR_CLAMP = (0.6, 1.8)
BOTTOM_UP_CLAMP = (0.6, 2.0)
# Total beta can legitimately exceed the market-beta ceiling: dividing by a
# correlation of 0.5 doubles it by construction. A separate, wider bound.
TOTAL_BETA_CLAMP = (0.6, 4.0)


@dataclass(frozen=True)
class BetaResult:
    beta_raw: Optional[float]
    beta_used: float
    method: str
    damodaran_industry: Optional[str] = None
    # Unclamped value before any bound was applied (None if no clamp needed).
    beta_unclamped: Optional[float] = None
    # Populated when the bottom-up path is taken.
    beta_unlevered: Optional[float] = None
    de_ratio_used: Optional[float] = None
    # Populated only when the total-beta adjustment is applied.
    correlation: Optional[float] = None
    market_beta: Optional[float] = None
    # True when a bound was binding. Recorded rather than inferred, so that
    # Chapter 5 can report how often the estimate was replaced by an edge.
    clamp_hit: bool = False
    bounds: Optional[tuple] = None


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _mean_revert_beta(beta_raw: float) -> float:
    """Blume-style mean reversion: 0.67 * beta_raw + 0.33, clamped."""
    return _clamp(0.67 * beta_raw + 0.33, *VENDOR_CLAMP)


def _relever_beta(beta_u: float, debt: float, equity_mkt: float, tax_rate: float) -> float:
    """
    Hamada (1972): beta_L = beta_U * (1 + (1 - T) * D/E)

    `tax_rate` should be the MARGINAL rate: the tax shield on debt accrues at
    the statutory rate on incremental income (Damodaran).
    """
    if equity_mkt <= 0:
        return beta_u
    d_over_e = max(0.0, debt) / equity_mkt
    return beta_u * (1.0 + (1.0 - tax_rate) * d_over_e)


def relever_at_de(beta_u: float, de_ratio: float, tax_rate: float) -> float:
    """
    Hamada relevering from a debt-to-equity *ratio* rather than absolute values.

    This is the form the blind modes need. The ratio comes from
    capital_structure.py and must be the same one used for the cost of capital
    weights and for the debt level behind the synthetic rating; Damodaran
    states that consistency as a requirement rather than a preference.
    """
    if de_ratio < 0:
        raise ValueError(f"debt-to-equity ratio cannot be negative: {de_ratio}")
    return beta_u * (1.0 + (1.0 - tax_rate) * de_ratio)


@dataclass(frozen=True)
class LeveredBeta:
    """
    The outcome of applying the levering policy, with the guard made visible.

    `raw` is the value Hamada produced; `value` is what the valuation actually
    used. When they differ the bound was binding, which means the number
    entering the cost of equity is the edge of an admissible range rather than
    an estimate of anything. That distinction matters enough to be carried
    through to the output rather than inferred later from a suspiciously round
    figure.
    """
    value: float
    raw: float
    clamp_hit: bool
    bounds: tuple
    beta_unlevered: float
    de_ratio: float


def levered_beta_with_policy(
    beta_u: float,
    de_ratio: float,
    tax_rate: float,
    bounds: tuple = BOTTOM_UP_CLAMP,
) -> LeveredBeta:
    """
    The single place where an unlevered beta becomes the beta a valuation uses.

    Everything that needs a levered beta goes through here. The previous
    arrangement had the policy applied in one function and the final valuation
    calling the underlying formula directly, with the result that the bound the
    experiment was supposed to be evaluating was silently bypassed on the path
    that actually mattered: fourteen companies ran with betas above the stated
    ceiling, one as high as 4.19. A policy that the production path can route
    around is not a policy.
    """
    raw = relever_at_de(beta_u, de_ratio, tax_rate)
    lo, hi = bounds
    value = _clamp(raw, lo, hi)
    hit = value != raw
    if hit:
        log.info("Levered beta %.3f outside bounds %s; using %.3f", raw, bounds, value)
    return LeveredBeta(value=value, raw=raw, clamp_hit=hit, bounds=bounds,
                       beta_unlevered=beta_u, de_ratio=de_ratio)


def total_beta(market_beta: float, correlation: float) -> float:
    """
    Damodaran's adjustment for an undiversified owner.

        total beta = market beta / correlation

    The total beta exceeds the market beta whenever the correlation is below
    one, and the gap widens as the correlation falls - which is the intended
    behaviour: a business whose fortunes move little with the market exposes an
    undiversified owner to proportionally more risk that diversification would
    otherwise have removed.
    """
    if not (0.0 < correlation <= 1.0):
        raise ValueError(f"correlation must be in (0, 1], got {correlation}")
    return market_beta / correlation


def cost_of_equity(
    *,
    risk_free_rate: float,
    beta: float,
    equity_risk_premium: float,
    size_premium: float = 0.0,
) -> float:
    """
    Re = Rf + beta * ERP + size premium

    The size premium defaults to zero and is added only when the caller
    supplies one. See the module docstring for why no default value is
    hard-coded.
    """
    if size_premium < 0:
        raise ValueError(f"size premium cannot be negative: {size_premium}")
    return risk_free_rate + beta * equity_risk_premium + size_premium


# ---------------------------------------------------------------------------
# Public-mode policy (unchanged from the frozen baseline)
# ---------------------------------------------------------------------------

def pick_beta(
    *,
    beta_raw: Optional[float],
    method: str,
    industry_guess: Optional[str],
    debt: float,
    equity_mkt: float,
    tax_rate: float,
) -> BetaResult:
    """
    Select beta using the chosen policy. PUBLIC mode only - every path here
    needs either a vendor beta or a market value of equity.

    Behaviour is identical to the v2.0 baseline. Do not change it: the S&P 500
    batch that anchors Chapter 5 was produced by this function.
    """
    beta_raw_val = beta_raw if beta_raw is not None and beta_raw == beta_raw else None

    if method == "raw":
        return BetaResult(beta_raw=beta_raw_val, beta_used=float(beta_raw_val or 1.0),
                          method="raw")

    if method == "mean_revert":
        if beta_raw_val is None:
            return BetaResult(beta_raw=None, beta_used=1.0,
                              method="mean_revert(fallback_1.0)")
        unclamped = 0.67 * beta_raw_val + 0.33
        used = _mean_revert_beta(beta_raw_val)
        return BetaResult(beta_raw=beta_raw_val, beta_used=used, method="mean_revert",
                          beta_unclamped=unclamped if unclamped != used else None)

    if method == "damodaran":
        try:
            beta_u, industry_name = industry_unlevered_beta(industry_guess or "")
            if beta_u is not None:
                unclamped = _relever_beta(beta_u, debt, equity_mkt, tax_rate)
                beta_l = _clamp(unclamped, *BOTTOM_UP_CLAMP)
                if beta_l != unclamped:
                    log.warning("Bottom-up beta %.3f clamped to %.3f", unclamped, beta_l)
                log.info("Damodaran beta: industry=%s  beta_U=%.3f  beta_L=%.3f",
                         industry_name, beta_u, beta_l)
                return BetaResult(
                    beta_raw=beta_raw_val,
                    beta_used=beta_l,
                    method="damodaran(unlevered_cash_corrected->relevered)",
                    damodaran_industry=industry_name,
                    beta_unclamped=unclamped if unclamped != beta_l else None,
                    beta_unlevered=beta_u,
                )
            log.warning("Damodaran beta: no industry match for %r", industry_guess)
        except Exception as exc:
            log.warning("Damodaran beta lookup failed: %s", exc)

        if beta_raw_val is None:
            return BetaResult(beta_raw=None, beta_used=1.0,
                              method="damodaran_failed->fallback_1.0")
        return BetaResult(beta_raw=beta_raw_val, beta_used=_mean_revert_beta(beta_raw_val),
                          method="damodaran_failed->mean_revert")

    if beta_raw_val is None:
        return BetaResult(beta_raw=None, beta_used=1.0, method="unknown_method->fallback_1.0")
    return BetaResult(beta_raw=beta_raw_val, beta_used=_mean_revert_beta(beta_raw_val),
                      method="unknown_method->mean_revert")


# ---------------------------------------------------------------------------
# Blind-mode policy
# ---------------------------------------------------------------------------

def pick_beta_blind(
    *,
    industry_guess: str,
    de_ratio: float,
    tax_rate: float,
    correlation: Optional[float] = None,
    fallback_unlevered: float = 1.0,
    bounds: tuple = BOTTOM_UP_CLAMP,
) -> BetaResult:
    """
    Beta for a firm with no observable price, no vendor beta and no market
    value of equity.

    The unlevered beta comes from the industry dataset and is relevered at
    `de_ratio`, the leverage assumption resolved by capital_structure.py. When
    `correlation` is supplied the total-beta adjustment is applied on top,
    which is appropriate only where the buyer is undiversified.

    When the industry cannot be matched, `fallback_unlevered` is used and the
    method string records that a fallback was taken. It defaults to 1.0 - the
    beta of the market itself - because in the absence of any information about
    the business the least assuming position is that it carries average risk.
    A run in which many companies take this path is reporting a failure of the
    industry matcher, not a finding about betas, and the method string is what
    makes that visible in the batch output.
    """
    beta_u: Optional[float] = None
    industry_name: Optional[str] = None
    matched = False

    try:
        beta_u, industry_name = industry_unlevered_beta(industry_guess or "")
        matched = beta_u is not None
    except Exception as exc:
        log.warning("Industry beta lookup failed for %r: %s", industry_guess, exc)

    if not matched:
        beta_u = fallback_unlevered
        log.warning("Blind beta: no industry match for %r; using unlevered beta %.2f",
                    industry_guess, beta_u)

    lev = levered_beta_with_policy(beta_u, de_ratio, tax_rate, bounds)
    levered_unclamped, beta_l = lev.raw, lev.value

    method = ("bottom_up(relevered_at_target)" if matched
              else "bottom_up_no_industry_match->fallback")

    if correlation is None:
        log.info("Blind beta: industry=%s beta_U=%.3f D/E=%.3f -> beta_L=%.3f",
                 industry_name, beta_u, de_ratio, beta_l)
        return BetaResult(
            beta_raw=None,
            beta_used=beta_l,
            method=method,
            damodaran_industry=industry_name,
            beta_unclamped=levered_unclamped if levered_unclamped != beta_l else None,
            beta_unlevered=beta_u,
            de_ratio_used=de_ratio,
            clamp_hit=lev.clamp_hit,
            bounds=bounds,
        )

    tb_unclamped = total_beta(beta_l, correlation)
    tb = _clamp(tb_unclamped, *TOTAL_BETA_CLAMP)
    log.info("Blind beta (total): industry=%s beta_U=%.3f D/E=%.3f beta_L=%.3f "
             "rho=%.3f -> total=%.3f", industry_name, beta_u, de_ratio,
             beta_l, correlation, tb)
    return BetaResult(
        beta_raw=None,
        beta_used=tb,
        method=method + "+total_beta",
        damodaran_industry=industry_name,
        beta_unclamped=tb_unclamped if tb_unclamped != tb else None,
        beta_unlevered=beta_u,
        de_ratio_used=de_ratio,
        correlation=correlation,
        market_beta=beta_l,
        clamp_hit=lev.clamp_hit or (tb_unclamped != tb),
        bounds=bounds,
    )
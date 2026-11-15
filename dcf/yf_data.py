from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from typing import Optional

import yfinance as yf
import pandas as pd

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MarketSnapshot:
    price: float
    market_cap: float
    shares_outstanding: float
    beta: Optional[float]


@dataclass(frozen=True)
class Statements:
    income: pd.DataFrame
    cashflow: pd.DataFrame
    balance: pd.DataFrame


@dataclass(frozen=True)
class CompanyProfile:
    """
    Descriptive attributes fetched once per ticker and shared across the
    pipeline: sector/industry (applicability check, industry benchmarks),
    country (statutory tax rate) and currencies (consistency check).
    Consolidating these avoids repeated .info calls, which are the slowest
    and most rate-limited part of a batch run.
    """
    long_name: Optional[str]
    sector: Optional[str]
    industry: Optional[str]
    country: Optional[str]
    price_currency: Optional[str]
    financial_currency: Optional[str]
    # Fields the provider returned empty. This distinguishes "not disclosed"
    # from "not retrieved": the second raises ProfileFetchError and never
    # reaches here, so a value in this tuple always means the response was
    # real and the datum genuinely absent.
    missing_fields: tuple = ()

    @property
    def industry_guess(self) -> str:
        return self.industry or self.sector or ""


class ProfileFetchError(RuntimeError):
    """
    The profile could not be retrieved.

    Raised rather than absorbed, because the alternative is worse than a
    missing result. A swallowed network error leaves an empty profile, and an
    empty profile still flows through the whole pipeline: the industry match
    fails, the beta falls back to 1.0, the capital structure falls back to the
    book ratio, and a valuation is produced and labelled `valued`. In one
    observed run a company whose profile lookup had failed came out at a 20%
    deviation from market price - one of the better figures in the sample -
    built on a debt-to-equity ratio of 5.0 and a beta of 2.0, both of them
    bounds rather than estimates.

    A failure that produces a plausible number is worse than one that produces
    nothing, because only the second is visible.
    """


def fetch_company_profile(ticker: str, *, attempts: int = 3,
                          backoff: float = 1.5) -> CompanyProfile:
    """
    Fetch sector, industry, country and currencies for a ticker.

    Transient network conditions are retried; a persistent failure raises.
    The caller decides what to do with a company it cannot identify, and the
    batch runner records it as a failure rather than as a valuation.
    """
    info = None
    last_exc: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            info = yf.Ticker(ticker).info or {}
            break
        except Exception as exc:
            last_exc = exc
            if attempt < attempts:
                wait = backoff ** attempt
                log.info("Profile lookup for %s failed (attempt %d/%d): %s; retrying in %.1fs",
                         ticker, attempt, attempts, exc, wait)
                time.sleep(wait)

    if info is None:
        raise ProfileFetchError(
            f"Profile lookup for {ticker} failed after {attempts} attempts: {last_exc}"
        )

    def _s(key: str) -> Optional[str]:
        v = info.get(key)
        return str(v).strip() if v else None

    prof = CompanyProfile(
        long_name=_s("longName") or _s("shortName"),
        sector=_s("sector"),
        industry=_s("industry"),
        country=_s("country"),
        price_currency=(_s("currency") or "").upper() or None,
        financial_currency=(_s("financialCurrency") or "").upper() or None,
    )
    # A profile that was retrieved but is incomplete is a different condition
    # from one that could not be retrieved, and is handled separately: the
    # response is real, the fields are simply absent upstream. It is returned
    # with the gaps recorded, so that a downstream fallback is attributable to
    # missing disclosure rather than to a dropped connection.
    missing = [f for f, v in (("sector", prof.sector),
                              ("industry", prof.industry),
                              ("country", prof.country),
                              ("price_currency", prof.price_currency),
                              ("financial_currency", prof.financial_currency))
               if not v]
    if missing:
        log.warning("Profile %s retrieved but incomplete: missing %s. "
                    "Downstream fallbacks will be applied and recorded.",
                    ticker, ", ".join(missing))
    prof = replace(prof, missing_fields=tuple(missing))

    log.info("Profile %s: sector=%s industry=%s country=%s ccy=%s/%s",
             ticker, prof.sector, prof.industry, prof.country,
             prof.price_currency, prof.financial_currency)
    return prof


def _to_float(x) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fetch_market_snapshot(ticker: str) -> MarketSnapshot:
    t = yf.Ticker(ticker)
    info = t.info or {}

    price = _to_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    market_cap = _to_float(info.get("marketCap"))
    shares = _to_float(info.get("sharesOutstanding"))
    beta = _to_float(info.get("beta"))

    if price is None or market_cap is None or shares is None:
        available = {k: info.get(k) for k in ("currentPrice", "regularMarketPrice",
                                                "marketCap", "sharesOutstanding")}
        raise ValueError(
            f"Missing market data for {ticker}. "
            f"Got: {available}. Check the ticker symbol is valid."
        )

    log.info("Snapshot %s: price=%.2f  mcap=%.0f  shares=%.0f  beta=%s",
             ticker, price, market_cap, shares, beta)

    return MarketSnapshot(price=price, market_cap=market_cap,
                          shares_outstanding=shares, beta=beta)


def fetch_statements_annual(ticker: str) -> Statements:
    """
    Compatible across yfinance versions.
    Tries newer getter methods first, then falls back to classic attributes.
    """
    t = yf.Ticker(ticker)

    # --- Try getter methods (newer yfinance ≥ 0.2.31) ---
    if hasattr(t, "get_income_stmt") and hasattr(t, "get_cashflow") and hasattr(t, "get_balance_sheet"):
        try:
            income = t.get_income_stmt()
            cashflow = t.get_cashflow()
            balance = t.get_balance_sheet()
            if (income is not None and cashflow is not None and balance is not None
                    and not income.empty and not cashflow.empty and not balance.empty):
                log.info("Fetched statements via get_* methods (%d inc rows, %d cf rows, %d bs rows)",
                         len(income), len(cashflow), len(balance))
                return Statements(income=income, cashflow=cashflow, balance=balance)
        except Exception as exc:
            log.debug("get_* methods failed (%s), falling back to attributes", exc)

    # --- Fallback: classic attributes ---
    income = getattr(t, "financials", None)
    cashflow = getattr(t, "cashflow", None)
    balance = getattr(t, "balance_sheet", None)

    if income is None or cashflow is None or balance is None:
        raise RuntimeError(f"Could not fetch statements for {ticker}. "
                           "Ensure yfinance is up to date: pip install -U yfinance")

    if income.empty or cashflow.empty or balance.empty:
        raise RuntimeError(f"Statements returned empty for {ticker}.")

    log.info("Fetched statements via classic attributes (%d inc rows, %d cf rows, %d bs rows)",
             len(income), len(cashflow), len(balance))

    return Statements(income=income, cashflow=cashflow, balance=balance)


def fetch_risk_free_rate_from_tnx() -> float:
    """
    Pulls the 10-Year Treasury yield from ^TNX.
    Handles Yahoo's inconsistent scaling (42 = 4.2% vs 4.2 = 4.2%).
    """
    tnx = yf.Ticker("^TNX")
    hist = tnx.history(period="5d")
    if hist.empty:
        raise ValueError("Could not fetch ^TNX data — check your internet connection.")
    last = float(hist["Close"].iloc[-1])

    # Yahoo sometimes reports yield × 10 (e.g. 42 for 4.2%)
    pct = last / 10.0 if last >= 20 else last
    rf = pct / 100.0

    log.info("Risk-free rate (^TNX): raw=%.2f -> Rf=%.4f", last, rf)
    return rf
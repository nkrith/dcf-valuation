"""
Currency consistency checks for the valuation pipeline.

A DCF is only meaningful if the financial statements and the market price are
expressed in the same currency. For cross-listed securities (e.g. ADRs such as
TSM, where statements are reported in TWD while the ADR trades in USD) this
assumption breaks, producing intrinsic values that are wrong by orders of
magnitude.

Two distinct problems arise:

1. Currency mismatch  - equity value is computed in the statement currency but
   compared against a price quoted in another currency. This is solvable with
   an FX rate.

2. ADR ratio          - one depositary receipt may represent several (or a
   fraction of) underlying shares, so the reported share count and the quoted
   price may not share the same base. This is NOT reliably solvable from
   vendor data alone.

Because (2) cannot be handled automatically with confidence, the default
behaviour is to DETECT and REFUSE rather than silently convert. Conversion is
available as an explicit opt-in for cases where the user has verified the
share-count basis.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import yfinance as yf

log = logging.getLogger(__name__)


class CurrencyMismatchError(ValueError):
    """Raised when statement currency and price currency differ."""


@dataclass(frozen=True)
class CurrencyInfo:
    """Currency context for a security."""
    price_currency: Optional[str]
    financial_currency: Optional[str]

    @property
    def is_consistent(self) -> bool:
        """True when both currencies are known and identical."""
        if not self.price_currency or not self.financial_currency:
            return False
        return self.price_currency.upper() == self.financial_currency.upper()

    @property
    def is_known(self) -> bool:
        return bool(self.price_currency and self.financial_currency)


def fetch_currency_info(ticker: str) -> CurrencyInfo:
    """Retrieve the price currency and the statement (financial) currency."""
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception as exc:
        log.warning("Currency lookup failed for %s: %s", ticker, exc)
        return CurrencyInfo(None, None)

    price_ccy = info.get("currency")
    fin_ccy = info.get("financialCurrency")

    return CurrencyInfo(
        price_currency=str(price_ccy).upper() if price_ccy else None,
        financial_currency=str(fin_ccy).upper() if fin_ccy else None,
    )


@lru_cache(maxsize=64)
def fetch_fx_rate(from_currency: str, to_currency: str) -> float:
    """
    Spot FX rate to convert an amount FROM one currency TO another.

    Example: fetch_fx_rate("TWD", "USD") returns the number of USD per 1 TWD.
    """
    from_currency = from_currency.upper()
    to_currency = to_currency.upper()

    if from_currency == to_currency:
        return 1.0

    pair = f"{from_currency}{to_currency}=X"
    hist = yf.Ticker(pair).history(period="5d")

    if hist is None or hist.empty or "Close" not in hist:
        raise ValueError(f"Could not retrieve FX rate for {pair}")

    rate = float(hist["Close"].dropna().iloc[-1])
    if not (rate > 0):
        raise ValueError(f"Invalid FX rate for {pair}: {rate}")

    log.info("FX rate %s -> %s: %.6f", from_currency, to_currency, rate)
    return rate


def check_currency_consistency(
    ticker: str,
    *,
    allow_conversion: bool = False,
    ccy: Optional[CurrencyInfo] = None,
) -> float:
    """
    Validate currency consistency for a ticker.

    Returns the multiplier to apply to statement-derived monetary values so
    that they are expressed in the price currency:

      * 1.0 when currencies already match (or cannot be determined);
      * the FX rate when they differ and `allow_conversion` is True.

    Raises CurrencyMismatchError when currencies differ and conversion has not
    been explicitly enabled.
    """
    if ccy is None:
        ccy = fetch_currency_info(ticker)

    if not ccy.is_known:
        log.warning(
            "%s: currency information unavailable (price=%s, financial=%s); "
            "proceeding without conversion",
            ticker, ccy.price_currency, ccy.financial_currency,
        )
        return 1.0

    if ccy.is_consistent:
        return 1.0

    if not allow_conversion:
        raise CurrencyMismatchError(
            f"{ticker}: statements are reported in {ccy.financial_currency} "
            f"while the price is quoted in {ccy.price_currency}. "
            f"The valuation would compare values in different currencies. "
            f"This typically indicates a cross-listed security or ADR; note "
            f"that ADR ratios may also make the reported share count "
            f"incomparable with the quoted price. "
            f"Re-run with --allow-fx to convert at the spot rate, having "
            f"verified the share-count basis."
        )

    rate = fetch_fx_rate(ccy.financial_currency, ccy.price_currency)
    log.warning(
        "%s: converting statement values from %s to %s at %.6f. "
        "Verify the share-count basis: ADR ratios are not adjusted for.",
        ticker, ccy.financial_currency, ccy.price_currency, rate,
    )
    return rate
"""
Tax-rate architecture.

Two rates play different roles in a DCF (Damodaran, Investment Valuation, ch. 9):

  * the EFFECTIVE tax rate — what the firm actually paid in the base year,
    used for near-term operating cash flows;
  * the MARGINAL (statutory) tax rate — the rate the firm will face on
    incremental income once tax credits, loss carry-forwards and one-off items
    are exhausted, used for (a) the terminal value and (b) the tax shield on
    debt in the cost of capital.

A firm with a temporarily low effective rate must not be valued as if that
rate persisted in perpetuity. The forecast layer therefore converges the
effective rate toward the marginal rate over the explicit period.

The engine previously hard-coded a US fallback of 21%. That is inappropriate
for an engine intended to value non-US firms — and in particular for the
private-company extension, which targets Greek companies (statutory rate 22%).
The table below provides country-level statutory rates; values are a snapshot
of headline combined corporate rates and should be dated and cited (sources:
Damodaran country tax-rate dataset; OECD Tax Database; KPMG corporate tax
tables). Unknown countries receive the global default.
"""

from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger(__name__)

# Headline combined statutory corporate income tax rates (approximate, 2025).
STATUTORY_RATES = {
    "united states": 0.21,
    "greece": 0.22,
    "germany": 0.299,
    "united kingdom": 0.25,
    "france": 0.258,
    "italy": 0.24,
    "spain": 0.25,
    "netherlands": 0.258,
    "ireland": 0.125,
    "switzerland": 0.197,
    "belgium": 0.25,
    "austria": 0.23,
    "portugal": 0.21,
    "sweden": 0.206,
    "denmark": 0.22,
    "norway": 0.22,
    "finland": 0.20,
    "poland": 0.19,
    "luxembourg": 0.239,
    "japan": 0.306,
    "canada": 0.265,
    "australia": 0.30,
    "china": 0.25,
    "india": 0.252,
    "south korea": 0.265,
    "taiwan": 0.20,
    "singapore": 0.17,
    "hong kong": 0.165,
    "brazil": 0.34,
    "mexico": 0.30,
    "israel": 0.23,
    "cyprus": 0.125,
}

# Currency → most common jurisdiction, used only when country is unavailable.
CURRENCY_DEFAULT_COUNTRY = {
    "USD": "united states",
    "EUR": None,          # ambiguous — falls through to global default
    "GBP": "united kingdom",
    "JPY": "japan",
    "CHF": "switzerland",
    "CAD": "canada",
    "AUD": "australia",
    "CNY": "china",
    "INR": "india",
    "KRW": "south korea",
    "TWD": "taiwan",
    "SGD": "singapore",
    "HKD": "hong kong",
    "BRL": "brazil",
    "MXN": "mexico",
    "SEK": "sweden",
    "DKK": "denmark",
    "NOK": "norway",
    "PLN": "poland",
    "ILS": "israel",
}

GLOBAL_DEFAULT_RATE = 0.25
RATES_SNAPSHOT = "statutory corporate rates, 2025 snapshot"


def marginal_tax_rate(
    country: Optional[str] = None,
    currency: Optional[str] = None,
) -> tuple[float, str]:
    """
    Statutory (marginal) corporate tax rate for a firm's jurisdiction.

    Resolution order: explicit country → currency-implied country → global
    default. Returns (rate, basis) so the choice is auditable in provenance.
    """
    if country:
        key = country.strip().lower()
        if key in STATUTORY_RATES:
            return STATUTORY_RATES[key], f"country:{country}"
        log.info("Marginal tax: country %r not in table", country)

    if currency:
        c = CURRENCY_DEFAULT_COUNTRY.get(currency.upper())
        if c and c in STATUTORY_RATES:
            return STATUTORY_RATES[c], f"currency:{currency.upper()}->{c}"

    return GLOBAL_DEFAULT_RATE, "global_default"

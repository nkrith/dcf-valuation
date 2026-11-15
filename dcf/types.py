from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class DcfAssumptions:
    forecast_years: int
    wacc: float
    terminal_growth: float


@dataclass(frozen=True)
class CapitalStructure:
    cash_and_equivalents: float
    total_debt: float
    minority_interest: float = 0.0
    preferred_equity: float = 0.0


@dataclass(frozen=True)
class ShareCount:
    diluted_shares: float


@dataclass(frozen=True)
class ForecastFcff:
    fcff: List[float]


@dataclass(frozen=True)
class DcfResult:
    enterprise_value: float
    equity_value: float
    intrinsic_price_per_share: float
    pv_of_explicit_period: float
    pv_of_terminal_value: float
    # Share of enterprise value attributable to the terminal value. A high
    # share (> ~75%) signals that the valuation rests mainly on the perpetuity
    # assumptions rather than on the explicit forecast — a standard diagnostic.
    terminal_value_share: Optional[float] = None
    # "mid_year" or "year_end" — the discounting convention applied.
    discounting_convention: str = "year_end"

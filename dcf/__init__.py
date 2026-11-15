"""
dcf — Automated intrinsic-value engine (FCFF DCF with ROIC-consistent terminal value).

Pulls live market data via yfinance, derives operating metrics from financial
statements, builds a multi-year operating forecast with margin and tax-rate
convergence, and computes intrinsic value per share with mid-year discounting
and WACC × terminal-growth sensitivity analysis.

Assumptions are generated algorithmically and each carries provenance
(method, basis) so that the assumption layer can be audited and benchmarked.
Industry benchmarks (Damodaran) supply bottom-up betas and sales-to-capital
ratios; a synthetic credit rating prices debt from interest coverage.
"""

__version__ = "2.0.0"

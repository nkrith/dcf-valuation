"""
Data snapshots: fetch once, value many times, offline.

WHY THIS EXISTS
---------------
Until now each of the three conditions - public, pseudo-private A and
pseudo-private B - fetched its own copy of every company's data. Three runs of
five hundred companies meant fifteen hundred round trips to a rate-limited
public API, and the three conditions saw whatever the provider happened to
return at the moment each of them asked.

That is a reproducibility problem before it is a performance one. The
comparison between conditions is only interpretable if they valued the same
company from the same figures; if prices moved between run A and run B, part
of the measured difference is the market rather than the method. It is also a
correctness problem: one run lost its network partway through condition B and
369 of 503 companies failed, while the surviving 107 produced a summary that
looked entirely normal.

A snapshot separates acquisition from valuation. Every ticker is fetched once,
written to disk with its retrieval timestamp, and every subsequent valuation
reads from that file. Runs become repeatable, an interrupted run resumes
against the same data rather than against a moved market, and the whole
evaluation can be re-run offline after any code change - which is what makes a
before-and-after comparison a measurement rather than two observations taken
at different times.


BLINDNESS IS UNAFFECTED
-----------------------
A snapshot contains the price, the market capitalisation and the vendor beta,
because the public condition needs them and the harness needs the price to
score against. Holding them on disk does not make them available to a blind
valuation: `split_snapshot` in modes.py still separates what the engine may
receive from what only the harness may hold, and the blind pipeline is handed
the share count alone. Storage and access are different questions, and only
the second one the experiment cares about.


PROVENANCE
----------
Each snapshot records the code version, the snapshot identifier and a hash of
every industry dataset in use. Two runs that report the same snapshot id and
the same dataset hashes were computed from identical inputs; if a figure moves
between them, the cause is in the code. That is the property the thesis needs
in order to attribute a change to a change.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import pickle
import subprocess
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)

SNAPSHOT_ROOT = Path("snapshots")
MANIFEST_NAME = "manifest.json"
FORMAT_VERSION = 2


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------

def code_version() -> str:
    """Current commit, with a marker when the tree has uncommitted changes."""
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                    stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"],
                                        stderr=subprocess.DEVNULL, text=True).strip()
        return f"{h}{'+dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def dataset_hashes() -> dict:
    """
    SHA-256 of each cached industry dataset.

    Damodaran refreshes these annually. Recording the hash rather than the
    filename means a silent replacement of the file shows up as a different
    run instead of as an unexplained shift in every bottom-up beta.
    """
    out = {}
    data_dir = Path(__file__).resolve().parent / "data"
    if not data_dir.exists():
        return out
    for f in sorted(data_dir.glob("*.xls*")):
        out[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    return out


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------

@dataclass
class TickerSnapshot:
    """
    Everything the pipeline needs for one company, as retrieved at one moment.

    `error` is populated when retrieval failed, and the record is kept rather
    than discarded. A company that could not be fetched is a fact about the
    run and belongs in the output; silently omitting it changes the sample
    without saying so.
    """
    ticker: str
    fetched_at: str
    profile: Optional[dict] = None
    market: Optional[dict] = None
    income: Optional[bytes] = None
    balance: Optional[bytes] = None
    cashflow: Optional[bytes] = None
    fiscal_periods: Optional[list] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.income is not None


def _df_to_bytes(df: Optional[pd.DataFrame]) -> Optional[bytes]:
    return None if df is None else pickle.dumps(df, protocol=4)


def _df_from_bytes(b: Optional[bytes]) -> Optional[pd.DataFrame]:
    return None if b is None else pickle.loads(b)


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def build_snapshot(
    tickers: list[str],
    out_dir: Path,
    *,
    rf: Optional[float] = None,
    erp: float = 0.05,
    resume: bool = True,
    abort_after_consecutive_failures: int = 25,
) -> dict:
    """
    Fetch every ticker once and write the result to `out_dir`.

    Resumes by default: a ticker already on disk is not fetched again, so an
    interrupted run continues against the same data rather than a re-priced
    market.

    `abort_after_consecutive_failures` stops the run when the network has
    plainly gone rather than continuing through several hundred predictably
    failing calls. The threshold is on *consecutive* failures, so an isolated
    bad ticker does not halt a long run, while a dropped connection does.
    Whatever was fetched before the stop is retained and the run can be
    resumed.
    """
    from dcf.yf_data import (fetch_company_profile, fetch_market_snapshot,
                             fetch_statements_annual, fetch_risk_free_rate_from_tnx,
                             ProfileFetchError)

    out_dir.mkdir(parents=True, exist_ok=True)
    snap_id = out_dir.name
    if rf is None:
        rf = fetch_risk_free_rate_from_tnx()

    manifest_path = out_dir / MANIFEST_NAME
    manifest = {
        "snapshot_id": snap_id,
        "format_version": FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_version": code_version(),
        "dataset_hashes": dataset_hashes(),
        "risk_free_rate": rf,
        "equity_risk_premium": erp,
        "tickers": [],
        "aborted": False,
    }
    if manifest_path.exists() and resume:
        try:
            manifest = json.loads(manifest_path.read_text())
            manifest["resumed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            rf = manifest.get("risk_free_rate", rf)
            erp = manifest.get("equity_risk_premium", erp)
            log.info("Resuming snapshot %s (rf=%.4f fixed from the original fetch)", snap_id, rf)
        except Exception:
            log.warning("Manifest unreadable; starting a new one")

    done = {p.stem for p in out_dir.glob("*.pkl.gz")}
    consecutive = 0

    for i, t in enumerate(tickers, 1):
        if resume and t in done:
            continue

        rec = TickerSnapshot(ticker=t,
                             fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        try:
            prof = fetch_company_profile(t)
            rec.profile = asdict(prof)
            rec.market = asdict(fetch_market_snapshot(t))
            st = fetch_statements_annual(t)
            rec.income = _df_to_bytes(st.income)
            rec.balance = _df_to_bytes(st.balance)
            rec.cashflow = _df_to_bytes(st.cashflow)
            if st.income is not None:
                rec.fiscal_periods = [str(c) for c in st.income.columns]
            consecutive = 0
        except ProfileFetchError as exc:
            rec.error = f"ProfileFetchError: {exc}"
            consecutive += 1
        except Exception as exc:
            rec.error = f"{type(exc).__name__}: {exc}"
            consecutive += 1

        _write(out_dir, rec)
        manifest["tickers"].append({"ticker": t, "ok": rec.ok, "error": rec.error})

        if i % 25 == 0:
            print(f"  {i}/{len(tickers)} fetched")
            manifest_path.write_text(json.dumps(manifest, indent=1))

        if consecutive >= abort_after_consecutive_failures:
            log.error("Aborting: %d consecutive failures. The network has most "
                      "likely dropped. %d tickers fetched; resume with the same "
                      "snapshot directory.", consecutive, i)
            manifest["aborted"] = True
            manifest["aborted_after"] = i
            break

    manifest_path.write_text(json.dumps(manifest, indent=1))
    ok = sum(1 for x in manifest["tickers"] if x["ok"])
    print(f"\nSnapshot {snap_id}: {ok}/{len(manifest['tickers'])} retrieved"
          f"{' (ABORTED)' if manifest['aborted'] else ''}")
    print(f"  rf={rf:.4%}  erp={erp:.2%}  code={manifest['code_version']}")
    return manifest


def _write(out_dir: Path, rec: TickerSnapshot) -> None:
    with gzip.open(out_dir / f"{rec.ticker}.pkl.gz", "wb") as fh:
        pickle.dump(asdict(rec), fh, protocol=4)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

class Snapshot:
    """
    Read-only view over a snapshot directory.

    Performs no network access. A valuation driven from here is reproducible
    by construction: the same snapshot and the same code produce the same
    numbers, today or in three months.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        mp = self.path / MANIFEST_NAME
        if not mp.exists():
            raise FileNotFoundError(f"No manifest in {self.path}; not a snapshot directory")
        self.manifest = json.loads(mp.read_text())
        self.rf = self.manifest["risk_free_rate"]
        self.erp = self.manifest["equity_risk_premium"]
        self.snapshot_id = self.manifest["snapshot_id"]

    def tickers(self, ok_only: bool = True) -> list[str]:
        return [t["ticker"] for t in self.manifest["tickers"]
                if t["ok"] or not ok_only]

    def get(self, ticker: str) -> TickerSnapshot:
        f = self.path / f"{ticker}.pkl.gz"
        if not f.exists():
            raise KeyError(f"{ticker} is not in snapshot {self.snapshot_id}")
        with gzip.open(f, "rb") as fh:
            return TickerSnapshot(**pickle.load(fh))

    def frames(self, ticker: str) -> tuple:
        """(income, balance, cashflow) as DataFrames."""
        r = self.get(ticker)
        return (_df_from_bytes(r.income), _df_from_bytes(r.balance),
                _df_from_bytes(r.cashflow))

    def provenance(self) -> dict:
        """Identifiers that must accompany any result computed from this snapshot."""
        return {
            "snapshot_id": self.snapshot_id,
            "snapshot_created": self.manifest["created_at"],
            "code_version_at_fetch": self.manifest["code_version"],
            "code_version_now": code_version(),
            "dataset_hashes": self.manifest["dataset_hashes"],
            "rf": self.rf,
            "erp": self.erp,
        }

    def check_datasets(self) -> list[str]:
        """
        Warn where an industry dataset has changed since the snapshot was taken.

        Not an error: a valuation can legitimately be re-run against refreshed
        benchmarks. But it means results are no longer directly comparable with
        earlier runs from the same snapshot, and that has to be visible rather
        than inferred later from a shift nobody can explain.
        """
        now, then = dataset_hashes(), self.manifest.get("dataset_hashes", {})
        changed = [k for k in then if now.get(k) != then[k]]
        for k in changed:
            log.warning("Industry dataset %s has changed since snapshot %s was taken. "
                        "Results are not directly comparable with earlier runs.",
                        k, self.snapshot_id)
        return changed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    import csv as _csv

    p = argparse.ArgumentParser(
        prog="dcf.snapshot",
        description="Fetch a reusable data snapshot so that public, A and B "
                    "value the same companies from the same figures.")
    p.add_argument("tickers", nargs="*")
    p.add_argument("--sp500", action="store_true")
    p.add_argument("--out", type=Path, required=True,
                   help="Snapshot directory, e.g. snapshots/2026-09-14")
    p.add_argument("--erp", type=float, default=0.05)
    p.add_argument("--rf", type=float, default=None)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    if args.sp500:
        f = Path(__file__).resolve().parent / "data" / "sp500_constituents.csv"
        with f.open(encoding="utf-8") as fh:
            tickers = [r["Symbol"].strip() for r in _csv.DictReader(fh) if r.get("Symbol")]
    else:
        tickers = args.tickers
    if not tickers:
        p.error("supply tickers or --sp500")
    if args.limit:
        tickers = tickers[:args.limit]

    build_snapshot(tickers, args.out, rf=args.rf, erp=args.erp,
                   resume=not args.no_resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
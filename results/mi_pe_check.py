"""
mi_pe_check.py - size of the claims that the reported runs did not deduct.

In version 2.2, batch.py and validate.py build the capital structure from cash and total debt only, so the
equity bridge of equation (3.12) ran with minority interest (MI) = 0 and preferred equity (PE) = 0 for every
company. This script retrieves MI and PE from the same provider and the same annual balance sheet that the
engine reads, deducts them per share from the saved estimates of all three conditions, and rescores.

It does not re-run any valuation and does not change the saved outputs. The balance sheets and share counts are
retrieved on the day the script is run, not on 14 September 2026; for companies that have published a new annual
balance sheet since then, the amounts are those of the later year. The result is a sensitivity check.

Run from the repository root (needs network access):
    python results/mi_pe_check.py results/batch_20260914_192139.csv results/validation_v7.csv

Writes results/mi_pe_amounts.csv (one row per security) and prints the comparison.
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcf.yf_data import fetch_statements_annual, fetch_market_snapshot   # same source as the engine
from dcf.app import _pick_balance_value                                 # same row-matching rule
from rescore import load, levels, paired, mcnemar, MULTI_CLASS

MI_ROWS = ["Minority Interest", "MinorityInterest", "Minority Interests"]
PE_ROWS = ["Preferred Stock Equity", "Preferred Stock", "PreferredStockEquity", "PreferredStock"]


def amounts(ticker):
    stmts = fetch_statements_annual(ticker)
    bal = stmts.balance
    mi = _pick_balance_value(bal, MI_ROWS, [["minority", "interest"]])
    pe = _pick_balance_value(bal, PE_ROWS, [["preferred", "stock"]])
    snap = fetch_market_snapshot(ticker)
    date = str(bal.columns[0])[:10] if bal is not None and len(bal.columns) else ""
    return dict(ticker=ticker, mi=mi, pe=pe, shares=snap.shares_outstanding, balance_date=date)


def main(pub_csv, val_csv):
    d_all, _ = load(pub_csv, val_csv)
    out_csv = Path(pub_csv).with_name("mi_pe_amounts.csv")
    if out_csv.exists():                       # resume: reuse amounts already retrieved
        got = pd.read_csv(out_csv)
    else:
        got = pd.DataFrame(columns=["ticker", "mi", "pe", "shares", "balance_date", "error"])
    todo = [t for t in d_all.ticker if t not in set(got.ticker)]
    rows = []
    for i, t in enumerate(todo, 1):
        try:
            rows.append(amounts(t))
        except Exception as exc:                # recorded, not hidden
            rows.append(dict(ticker=t, error=f"{type(exc).__name__}: {exc}"[:200]))
        if i % 25 == 0:
            print(f"  {i}/{len(todo)} retrieved"); time.sleep(1)
    got = pd.concat([got, pd.DataFrame(rows)], ignore_index=True)
    for c in ("mi", "pe", "shares"):
        got[c] = pd.to_numeric(got[c], errors="coerce")
    got.to_csv(out_csv, index=False)

    d = d_all.merge(got, on="ticker", how="left")
    failed = d["shares"].isna() | (d["shares"] <= 0)
    print(f"\nRetrieved for {int((~failed).sum())} of {len(d)} securities; failures: {int(failed.sum())}")
    d.loc[failed, ["mi", "pe"]] = np.nan
    d["claims"] = d[["mi", "pe"]].clip(lower=0).sum(axis=1, min_count=1)
    d["per_share"] = d["claims"] / d["shares"]
    equity = (d["V_P"] * d["shares"]).abs()
    d["share_of_equity"] = d["claims"] / equity

    prim = ~d.ticker.isin(MULTI_CLASS)
    p = d[prim]
    print("\nPrimary sample (n = %d)" % len(p))
    print("  companies with MI > 0:            ", int((p.mi > 0).sum()))
    print("  companies with PE > 0:            ", int((p.pe > 0).sum()))
    for th in (0.01, 0.05, 0.10):
        print(f"  claims above {th:.0%} of the public equity estimate: {int((p.share_of_equity > th).sum())}")
    print("  largest cases:")
    print(p.nlargest(10, "share_of_equity")[["ticker", "mi", "pe", "per_share", "V_P", "P", "share_of_equity"]]
          .to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    # deduct the same per-share amount in all three conditions (the bridge is common to all of them)
    adj = d.copy()
    for k in "PAB":
        adj["V_" + k] = adj["V_" + k] - adj["per_share"].fillna(0.0)
        adj["e" + k] = (adj["V_" + k] - adj["P"]) / adj["P"] * 100.0
        adj["ae" + k] = adj["e" + k].abs()

    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
    for label, a, b in [("REPORTED (MI = PE = 0)", d[prim], adj[prim]), ]:
        print("\n" + "=" * 20, label, "vs WITH MI AND PE DEDUCTED", "n =", len(a))
        print("reported:\n", levels(a).to_string(index=False))
        print("deducted:\n", levels(b).to_string(index=False))
        print(pd.DataFrame([paired(b, "A", "P"), paired(b, "B", "A"), paired(b, "B", "P")]).to_string(index=False))
        print(pd.DataFrame([mcnemar(b, "A", "P"), mcnemar(b, "B", "A")]).to_string(index=False))
        ch = b["aeP"] - a["aeP"]
        print(f"\npublic baseline: companies whose absolute deviation changes by more than 1 point: "
              f"{int((ch.abs() > 1).sum())}; worse: {int((ch > 1).sum())}, better: {int((ch < -1).sum())}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

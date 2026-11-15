"""
rescore.py - reproduces the Chapter 5 comparison from the saved run outputs.

Reads the public batch CSV and the pseudo-private validation CSV, scores every
estimate against ONE reference price (the price recorded in the public batch),
and prints the tables used in Sections 5.1-5.3.

It does not re-run any valuation. A common scoring price does not make the
valuation inputs identical: statements, risk-free rate and industry data were
retrieved separately by each run.

Usage:  python rescore.py batch_20260914_192139.csv validation_v7.csv
"""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import binomtest, norm

MULTI_CLASS = ["GOOG", "GOOGL", "FOX", "FOXA", "NWS", "NWSA"]

def load(pub_csv, val_csv):
    p = pd.read_csv(pub_csv)
    v = pd.read_csv(val_csv)
    a = v[(v["mode"] == "pseudo_private_a") & (v["status"] == "valued")]
    b = v[(v["mode"] == "pseudo_private_b") & (v["status"] == "valued")]
    d = p.rename(columns={"intrinsic_price": "V_P", "market_price": "P"})
    d = d.merge(a.add_suffix("_A").rename(columns={"ticker_A": "ticker", "intrinsic_price_A": "V_A"}), on="ticker")
    d = d.merge(b.add_suffix("_B").rename(columns={"ticker_B": "ticker", "intrinsic_price_B": "V_B"}), on="ticker")
    for k in "PAB":
        d["e" + k] = (d["V_" + k] - d["P"]) / d["P"] * 100.0
        d["ae" + k] = d["e" + k].abs()
    return d, v

def levels(d):
    rows = []
    for k, name in [("P", "Public"), ("A", "Condition A"), ("B", "Condition B")]:
        e = d["e" + k]
        rows.append(dict(condition=name, n=len(d), median_signed=e.median(), median_abs=e.abs().median(),
                         mean_abs=e.abs().mean(), within25=int((e.abs() <= 25).sum()),
                         within50=int((e.abs() <= 50).sum()), below_price=int((e < 0).sum()),
                         negative_value=int((d["V_" + k] < 0).sum())))
    return pd.DataFrame(rows)

def paired(d, x, y):
    diff = d["ae" + x] - d["ae" + y]
    imp, wor = int((diff < -1e-9).sum()), int((diff > 1e-9).sum())
    nz = imp + wor
    z = (imp - nz / 2) / np.sqrt(nz / 4)
    s = diff.sort_values(); k = int(0.05 * len(s))
    return dict(pair=f"{x} vs {y}", n=len(d), improved=imp, worse=wor, ties=len(d) - nz, z=z,
                p_normal=2 * norm.sf(abs(z)), p_exact=binomtest(imp, nz, 0.5).pvalue,
                median_d_abs=diff.median(), median_d_abs_nonties=diff[diff.abs() > 1e-9].median(),
                mean_d_abs=diff.mean(), trimmed_mean_5pct=s.iloc[k:len(s) - k].mean(),
                median_d_signed=(d["e" + x] - d["e" + y]).median())

def mcnemar(d, x, y):
    ix, iy = d["ae" + x] <= 25, d["ae" + y] <= 25
    lost, gained = int((iy & ~ix).sum()), int((~iy & ix).sum())
    return dict(pair=f"{x} vs {y}", lost=lost, gained=gained,
                p_exact=binomtest(min(lost, gained), lost + gained, 0.5).pvalue if lost + gained else 1.0)

if __name__ == "__main__":
    d, v = load(sys.argv[1], sys.argv[2])
    pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format)
    for label, dd in [("ALL SECURITIES", d), ("PRIMARY (multi-class securities excluded)", d[~d.ticker.isin(MULTI_CLASS)])]:
        print("=" * 20, label, "n =", len(dd))
        print(levels(dd).to_string(index=False))
        print(pd.DataFrame([paired(dd, "A", "P"), paired(dd, "B", "A"), paired(dd, "B", "P")]).to_string(index=False))
        print(pd.DataFrame([mcnemar(dd, "A", "P"), mcnemar(dd, "B", "A")]).to_string(index=False))
    d.to_csv("rescored_pairs.csv", index=False)

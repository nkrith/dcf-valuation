"""
tables_ch5.py - recomputes every figure of Sections 5.1-5.3 from the two saved run outputs.

    python tables_ch5.py batch_20260914_192139.csv validation_v7.csv

Uses the same loading and scoring rules as rescore.py (one reference price per company: the price recorded
in the public run). No valuation is re-run. With --check, each figure is compared with the value printed in
the thesis and any difference is reported.
"""
import re, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from rescore import load, levels, paired, mcnemar, MULTI_CLASS

pd.set_option("display.width", 200)
OUT = []          # (label, computed, value printed in the thesis)

def rec(label, value, thesis=None):
    clean = lambda x: float(x) if isinstance(x, np.floating) else (int(x) if isinstance(x, np.integer) else x)
    value = tuple(clean(x) for x in value) if isinstance(value, tuple) else clean(value)
    OUT.append((label, value, thesis))

def pct(x):
    return round(float(x), 1)

def main(pub_csv, val_csv, check=False):
    d_all, v = load(pub_csv, val_csv)
    d = d_all[~d_all.ticker.isin(MULTI_CLASS)].copy()
    A = v[v["mode"] == "pseudo_private_a"]

    # ---------------------------------------------------------------- Table 5.1 sample construction
    rec("S&P 500 constituents", len(A), 503)
    cat = A.loc[A.status == "not_applicable", "note"].str.extract(r"category=(\w+)")[0].value_counts()
    for k, t in [("reit", 29), ("insurance", 17), ("bank", 14), ("asset_management", 13),
                 ("credit_services", 6), ("capital_markets", 5)]:
        rec(f"excluded: {k}", int(cat.get(k, 0)), t)
    rec("not valued: missing data", int((A.status == "failed").sum()), 2)
    rec("valued", len(d_all), 417)
    rec("primary sample", len(d), 411)

    # ---------------------------------------------------------------- Table 5.2 public baseline
    e, ae = d.eP, d.aeP
    rec("median signed (public)", pct(e.median()), -52.7)
    rec("IQR low", pct(e.quantile(.25)), -77.7); rec("IQR high", pct(e.quantile(.75)), -16.5)
    rec("median abs (public)", pct(ae.median()), 61.3)
    rec("MAPE (public)", pct(ae.mean()), 79.7)
    rec("within 25 (public)", int((ae <= 25).sum()), 66)
    rec("within 50 (public)", int((ae <= 50).sum()), 159)
    rec("below price (public)", int((e < 0).sum()), 332)
    rec("negative value (public)", int((d.V_P < 0).sum()), 60)
    rec("more than double the price", int((e > 100).sum()), 24)

    # ---------------------------------------------------------------- Table 5.3 by sector
    sec = d.groupby("sector").agg(n=("eP", "size"), med=("eP", "median"), mabs=("aeP", "median"),
                                  w25=("aeP", lambda s: int((s <= 25).sum())),
                                  neg=("V_P", lambda s: int((s < 0).sum())))
    thesis_sec = {"Communication Services": (17, -15.2, 106.0, 2, 5), "Consumer Cyclical": (53, -31.8, 47.4, 13, 7),
                  "Energy": (21, -38.9, 57.1, 3, 1), "Healthcare": (58, -39.3, 62.4, 7, 5),
                  "Consumer Defensive": (33, -41.7, 41.7, 7, 5), "Industrials": (76, -57.6, 57.6, 16, 3),
                  "Technology": (84, -58.3, 62.3, 12, 7), "Basic Materials": (20, -72.8, 74.2, 2, 5),
                  "Utilities": (31, -84.1, 86.9, 1, 12), "Financial Services": (15, -125.9, 141.5, 3, 8),
                  "Real Estate": (2, -127.2, 127.2, 0, 2)}
    for s, t in thesis_sec.items():
        r = sec.loc[s]
        rec(f"sector {s}", (int(r.n), pct(r.med), pct(r.mabs), int(r.w25), int(r.neg)), t)
    rec("no sector label", int(d.sector.isna().sum()), 1)
    fin = d[d.sector.isin(["Financial Services", "Real Estate"])]
    rec("financial + real estate in sample", len(fin), 17)
    rec("of which negative", int((fin.V_P < 0).sum()), 10)

    # ---------------------------------------------------------------- negative values
    neg = d[d.V_P < 0]; pos = d[d.V_P >= 0]
    rec("negative with ROIC <= 10%", int((neg.roic_pct <= 10).sum()), 53)
    rec("median year-1 reinvestment, negative", round(neg.reinv_rate_y1_pct.median()), 88)
    rec("median year-1 reinvestment, rest", round(pos.reinv_rate_y1_pct.median()), 18)
    rec("negative with rating D", int((neg.credit_rating == "D").sum()), 20)
    rec("without negatives: n", len(pos), 351)
    rec("without negatives: median signed", pct(pos.eP.median()), -43.6)
    rec("without negatives: median abs", pct(pos.aeP.median()), 53.1)

    # ---------------------------------------------------------------- frequency of fixed rules
    rec("beta at 0.60", int(np.isclose(d.beta, 0.60).sum()), 56)
    rec("beta at 1.80", int(np.isclose(d.beta, 1.80).sum()), 10)
    rec("S2C own ratio", int((d.s2c_basis == "firm").sum()), 203)
    rec("S2C industry ratio", int((d.s2c_basis == "industry").sum()), 207)
    rec("S2C own ratio, no industry check", int((d.s2c_basis == "firm_unanchored").sum()), 1)
    rec("starting growth at 0", int(np.isclose(d.start_growth_pct, 0).sum()), 74)
    rec("starting growth at 30%", int(np.isclose(d.start_growth_pct, 30).sum()), 16)
    rec("ROIC from margin bands", int((d.roic_basis == "margin_band").sum()), 41)

    # ---------------------------------------------------------------- Table 5.4 by input level
    def grp(mask, label, t):
        s = d[mask]
        rec(label, (len(s), pct(s.eP.median()), pct(s.aeP.median())), t)
    r, w, g = d.roic_pct, d.wacc_pct, d.start_growth_pct
    grp(r <= 10, "ROIC <=10", (166, -74.9, 78.5)); grp((r > 10) & (r <= 15), "ROIC 10-15", (78, -39.0, 50.7))
    grp((r > 15) & (r <= 25), "ROIC 15-25", (87, -32.1, 50.0)); grp(r > 25, "ROIC >25", (80, -34.2, 43.2))
    grp(w <= 8, "WACC <=8", (128, -32.9, 48.4)); grp((w > 8) & (w <= 9), "WACC 8-9", (76, -40.6, 49.7))
    grp((w > 9) & (w <= 10), "WACC 9-10", (86, -61.8, 63.7)); grp(w > 10, "WACC >10", (121, -69.7, 73.2))
    grp(g <= 5, "growth <=5", (183, -58.8, 62.3)); grp((g > 5) & (g <= 10), "growth 5-10", (107, -52.9, 57.0))
    grp((g > 10) & (g <= 20), "growth 10-20", (79, -30.3, 49.8)); grp(g > 20, "growth >20", (42, -37.3, 95.5))
    grp(d.s2c_basis == "firm", "S2C own", (203, -47.4, 59.1)); grp(d.s2c_basis == "industry", "S2C industry", (207, -57.0, 63.8))
    rec("growth held at zero: median signed", pct(d.loc[np.isclose(g, 0), "eP"].median()), -68.7)
    rec("growth >20: horizon (years, all)", sorted(d.loc[g > 20, "forecast_years"].unique().tolist()), [18])
    for col, t in [("roic_pct", 0.40), ("s2c_used", 0.36), ("wacc_pct", -0.34), ("start_growth_pct", 0.19),
                   ("forecast_years", 0.15)]:
        rec(f"Spearman eP vs {col}", round(spearmanr(d.eP, d[col], nan_policy="omit")[0], 2), t)

    # ---------------------------------------------------------------- condition A: rating, beta, horizon
    rec("rating changed public -> A", int((d.credit_rating != d.credit_rating_A).sum()), 1)
    bd = (d.beta_levered_A - d.beta).abs()
    rec("rank corr bottom-up vs vendor beta", round(spearmanr(d.beta, d.beta_levered_A)[0], 2), 0.51)
    rec("median abs beta difference", round(bd.median(), 2), 0.15)
    ch = d.aeA - d.aeP
    third = pd.qcut(bd.rank(method="first"), 3, labels=["small", "middle", "large"])
    for lab, t in zip(["small", "middle", "large"], [(137, 0.04, 4.5, -0.1, 51.8), (137, 0.15, 6.6, -0.3, 56.2),
                                                     (137, 0.39, 16.8, 4.0, 46.0)]):
        m = third == lab
        rec(f"beta third {lab}", (int(m.sum()), round(bd[m].median(), 2), pct(ch[m].abs().median()),
                                  pct(ch[m].median()), pct(100 * (ch[m] < 0).mean())), t)
    same_h = d.forecast_years == d.forecast_years_A
    rec("horizon same / differs", (int(same_h.sum()), int((~same_h).sum())), (325, 86))
    rec("horizon longer / shorter in A", (int((d.forecast_years_A > d.forecast_years).sum()),
                                          int((d.forecast_years_A < d.forecast_years).sum())), (64, 22))
    rec("horizon same: median change, % improved", (pct(ch[same_h].median()), pct(100 * (ch[same_h] < 0).mean())), (-0.2, 52.9))
    rec("horizon differs: median change, % improved", (pct(ch[~same_h].median()), pct(100 * (ch[~same_h] < 0).mean())), (2.5, 45.3))

    # ---------------------------------------------------------------- condition B against A
    same_r = d.credit_rating_A == d.credit_rating_B
    rec("same rating A/B", int(same_r.sum()), 168)
    rec("same rating -> identical value", bool(np.allclose(d.loc[same_r, "V_A"], d.loc[same_r, "V_B"])), True)
    order = ["AAA", "AA", "A+", "A", "A-", "BBB", "BB+", "BB", "B+", "B", "B-", "CCC", "CC", "C", "D"]
    rk = {k: i for i, k in enumerate(order)}
    weaker = d.credit_rating_B.map(rk) > d.credit_rating_A.map(rk)
    stronger = d.credit_rating_B.map(rk) < d.credit_rating_A.map(rk)
    rec("weaker rating in B / stronger", (int(weaker.sum()), int(stronger.sum())), (243, 0))
    rec("median increase in Rd (pp)", round(100 * (d.rd_pre_tax_B - d.rd_pre_tax_A)[weaker].median(), 2), 0.29)
    rec("median increase in WACC (pp)", round(100 * (d.wacc_B - d.wacc_A)[weaker].median(), 2), 0.04)
    fall = 100 * (d.V_B - d.V_A) / d.V_A.abs()
    rec("value fell in all affected", bool((d.V_B < d.V_A)[weaker].all()), True)
    rec("median fall (%)", pct(-fall[weaker].median()), 1.0)
    rec("affected with fall > 30% (count, %)", (int((fall[weaker] < -30).sum()), round(100 * (fall[weaker] < -30).mean())), (27, 11))

    # ---------------------------------------------------------------- Tables 5.6-5.7 and Section 5.3 text
    L = levels(d).set_index("condition")
    for k, t in [("Public", (-52.7, 61.3, 79.7, 66, 60)), ("Condition A", (-54.5, 61.1, 80.0, 53, 53)),
                 ("Condition B", (-55.5, 63.4, 80.6, 54, 59))]:
        r = L.loc[k]
        rec(f"Table 5.6 {k}", (pct(r.median_signed), pct(r.median_abs), pct(r.mean_abs), int(r.within25),
                               int(r.negative_value)), t)
    for x, y, t in [("A", "P", (211, 200, 0, -0.1, 0.54, 0.59)), ("B", "A", (40, 203, 168, 0.3, -10.46, None)),
                    ("B", "P", (193, 218, 0, 0.7, -1.23, 0.22))]:
        q = paired(d, x, y)
        med = q["median_d_abs_nonties"] if (x, y) == ("B", "A") else q["median_d_abs"]
        rec(f"Table 5.7 {x} vs {y}", (q["improved"], q["worse"], q["ties"], pct(med), round(q["z"], 2),
                                      round(q["p_normal"], 2) if q["p_normal"] >= 0.001 else None), t)
    rec("A vs public: median |change|", pct(ch.abs().median()), 7.4)
    rec("A vs public: share with |change| > 35 points (%)", round(100 * (ch.abs() > 35).mean()), 10)
    m = mcnemar(d, "A", "P")
    rec("McNemar A vs public (lost, gained, p)", (m["lost"], m["gained"], round(m["p_exact"], 3)), (30, 17, 0.079))
    chb = d.aeB - d.aeA
    imp_b, wor_b = chb < -1e-9, chb > 1e-9
    rec("B vs A improvements above price", int((imp_b & (d.eA > 0)).sum()), 40)
    rec("B vs A deteriorations below price", int((wor_b & (d.eA < 0)).sum()), 201)
    rec("B vs A median change among affected (pp)", round(chb[weaker].median(), 2), 0.29)
    rec("B vs A mean change, all 411 (pp)", round(chb.mean(), 2), None)
    rec("mean change A vs public, primary / all 417", (round(ch.mean(), 2), round((d_all.aeA - d_all.aeP).mean(), 2)), (0.27, 0.06))

    # ---------------------------------------------------------------- Table 5.8 all 417
    L2 = levels(d_all).set_index("condition")
    for k, t in [("Public", (-52.2, 61.3, 79.6, 69)), ("Condition A", (-53.9, 61.1, 79.6, 56)),
                 ("Condition B", (-55.1, 63.4, 80.2, 57))]:
        r = L2.loc[k]
        rec(f"Table 5.8 {k}", (pct(r.median_signed), pct(r.median_abs), pct(r.mean_abs), int(r.within25)), t)
    q1, q2 = paired(d_all, "A", "P"), paired(d_all, "B", "A")
    rec("Table 5.8 A vs public", (q1["improved"], q1["worse"], q1["ties"], round(q1["z"], 2)), (215, 202, 0, 0.64))
    rec("Table 5.8 B vs A", (q2["improved"], q2["worse"], q2["ties"], round(q2["z"], 2)), (42, 203, 172, -10.29))

    bad = 0
    for label, val, t in OUT:
        flag = ""
        if t is not None and check:
            ok = (val == t) if not isinstance(t, tuple) else all(
                (b is None) or (a == b) or (isinstance(a, float) and abs(a - b) <= 0.051) for a, b in zip(val, t))
            if isinstance(t, float) and isinstance(val, float):
                ok = abs(val - t) <= 0.051
            if not ok:
                flag = f"   <-- thesis: {t}"; bad += 1
        print(f"{label:48s} {val}{flag}")
    if check:
        print(f"\n{len(OUT)} figures, {bad} differ from the thesis")

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0], args[1], check="--check" in sys.argv)

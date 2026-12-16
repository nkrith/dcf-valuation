"""
dcf.ai_layer - tabular correction layer for the DCF estimates (thesis Section 3.4).

What it does
------------
For every security the layer predicts the log deviation between the market
price P and the DCF estimate V,

    y = ln(P / V),        corrected value  V* = V * exp(y_hat),

and compares four steps out of sample:

    0  raw             the DCF estimate, uncorrected
    1  constant        V times one constant, the median of y in the training data
    1b sector          V times the median of y of the security's sector (training data)
    2  elastic_net     regularised linear regression
    3  boosting        gradient boosting (scikit-learn HistGradientBoostingRegressor)

It reads the saved outputs of the evaluation runs and does not run any
valuation. The price is used only as the target; it is never an input.

What it is not
--------------
The layer is calibrated on market prices of large listed companies. The
corrected value is an estimate of the price a market would be likely to assign,
not of intrinsic value, and the transfer to private companies is an assumption.

Rules against leakage
---------------------
* Inputs are limited to BLIND_FEATURES; FORBIDDEN_COLUMNS can never be inputs.
* All share classes of one issuer are kept in the same fold (grouped folds).
* Imputation, winsorisation, scaling and encoding are fitted on training folds only.
* The constants of steps 1 and 1b come from the training folds only.
* Model settings are chosen by an inner cross-validation inside each training set.
* Predictions are limited to the range of the target seen in training.

Usage
-----
    python -m dcf.ai_layer --public results/batch_20260914_192139.csv ^
        --validation results/validation_v7.csv --out results/ai
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------- constants

#: Securities of issuers with two listed share classes (see thesis Section 4.6).
MULTI_CLASS_ISSUERS = {
    "GOOG": "ALPHABET", "GOOGL": "ALPHABET",
    "FOX": "FOX_CORP", "FOXA": "FOX_CORP",
    "NWS": "NEWS_CORP", "NWSA": "NEWS_CORP",
}

RATING_ORDER = ["AAA", "AA", "A+", "A", "A-", "BBB", "BB+", "BB", "B+", "B", "B-", "CCC", "CC", "C", "D"]

#: Columns that carry market information. They may never be model inputs.
FORBIDDEN_COLUMNS = {
    "P", "V", "y", "market_price", "intrinsic_price", "upside_pct", "signal", "signed_error",
    "abs_pct_error", "beta", "beta_raw", "wacc_pct", "rd_pct", "tv_share_pct", "plausible", "flags",
    "buyback_shrink_pct",
}

#: Inputs for conditions A and B. Left: name used by the model. Right: (file, column).
#: "val" columns come from the pseudo-private run itself. "pub" columns are computed from
#: financial statements and industry data only; they were saved only in the public batch file.
BLIND_NUMERIC = {
    "de_ratio": ("val", "de_ratio"),
    "beta_unlevered": ("val", "beta_unlevered"),
    "beta_levered": ("val", "beta_levered"),
    "wacc": ("val", "wacc"),
    "cost_of_debt": ("val", "rd_pre_tax"),
    "rating_rank": ("val", "credit_rating"),
    "forecast_years": ("val", "forecast_years"),
    "tv_share": ("val", "terminal_value_share"),
    "start_growth": ("pub", "start_growth_pct"),
    "sales_to_capital": ("pub", "s2c_used"),
    "roic": ("pub", "roic_pct"),
    "tax_rate": ("pub", "tax_eff_pct"),
    "reinvestment_rate": ("pub", "reinv_rate_y1_pct"),
    "interest_coverage": ("pub", "interest_coverage"),
}
BLIND_CATEGORICAL = {
    "sector": ("pub", "sector"),
    "s2c_basis": ("pub", "s2c_basis"),
    "roic_basis": ("pub", "roic_basis"),
}

#: Inputs for the public baseline (reference analysis only; these include market-based inputs).
PUBLIC_NUMERIC = {
    "beta_vendor": ("pub", "beta"),
    "wacc": ("pub", "wacc_pct"),
    "cost_of_debt": ("pub", "rd_pct"),
    "rating_rank": ("pub", "credit_rating"),
    "forecast_years": ("pub", "forecast_years"),
    "tv_share": ("pub", "tv_share_pct"),
    "start_growth": ("pub", "start_growth_pct"),
    "sales_to_capital": ("pub", "s2c_used"),
    "roic": ("pub", "roic_pct"),
    "tax_rate": ("pub", "tax_eff_pct"),
    "reinvestment_rate": ("pub", "reinv_rate_y1_pct"),
    "interest_coverage": ("pub", "interest_coverage"),
}

ELASTIC_NET_GRID = {"model__alpha": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0], "model__l1_ratio": [0.1, 0.5, 0.9]}
BOOSTING_GRID = {"model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3], "model__min_samples_leaf": [10, 20]}
BOOSTING_ITERATIONS = 200
STEPS = ["raw", "constant", "sector", "elastic_net", "boosting"]
MIN_SECTOR_OBS = 5


# --------------------------------------------------------------------------- data

@dataclass
class Dataset:
    frame: pd.DataFrame          # one row per security: ticker, issuer, P, V, y and the inputs
    numeric: list
    categorical: list
    n_before_positive_filter: int
    condition: str

    @property
    def X(self) -> pd.DataFrame:
        return self.frame[self.numeric + self.categorical]

    @property
    def y(self) -> np.ndarray:
        return self.frame["y"].to_numpy()

    @property
    def groups(self) -> np.ndarray:
        return self.frame["issuer"].to_numpy()


def load_dataset(public_csv, validation_csv, condition: str = "A", sample: str = "primary") -> Dataset:
    """Build the modelling table from the two saved output files.

    condition: "A", "B" (pseudo-private) or "public" (reference analysis).
    sample:    "primary" drops the six share-class securities; "all" keeps them.
    Securities whose DCF estimate is zero or negative are dropped: ln(P / V) is undefined.
    """
    pub = pd.read_csv(public_csv)
    val = pd.read_csv(validation_csv)
    price = pub[["ticker", "market_price"]].rename(columns={"market_price": "P"})

    if condition in ("A", "B"):
        mode = {"A": "pseudo_private_a", "B": "pseudo_private_b"}[condition]
        est = val[(val["mode"] == mode) & (val["status"] == "valued")]
        numeric_map, cat_map = BLIND_NUMERIC, BLIND_CATEGORICAL
    elif condition == "public":
        est = pub
        numeric_map, cat_map = PUBLIC_NUMERIC, BLIND_CATEGORICAL
    else:
        raise ValueError(f"unknown condition: {condition!r}")

    base = price.merge(est[["ticker", "intrinsic_price"]].rename(columns={"intrinsic_price": "V"}), on="ticker")
    sources = {"pub": pub.set_index("ticker"), "val": est.set_index("ticker")}
    for name, (src, col) in {**numeric_map, **cat_map}.items():
        base[name] = base["ticker"].map(sources[src][col])
    base["rating_rank"] = base["rating_rank"].map({r: i for i, r in enumerate(RATING_ORDER)}).astype(float)
    if "interest_coverage" in base:
        c = pd.to_numeric(base["interest_coverage"], errors="coerce").replace([np.inf, -np.inf], np.nan)
        base["interest_coverage"] = np.sign(c) * np.log1p(c.abs())
    for name in cat_map:
        base[name] = base[name].fillna("unknown").astype(str)

    base["issuer"] = base["ticker"].map(MULTI_CLASS_ISSUERS).fillna(base["ticker"])
    if sample == "primary":
        base = base[~base["ticker"].isin(MULTI_CLASS_ISSUERS)]
    elif sample != "all":
        raise ValueError(f"unknown sample: {sample!r}")

    n_before = len(base)
    base = base[(base["V"] > 0) & (base["P"] > 0)].reset_index(drop=True)
    base["y"] = np.log(base["P"] / base["V"])

    numeric, categorical = list(numeric_map), list(cat_map)
    leaked = FORBIDDEN_COLUMNS.intersection(numeric + categorical)
    if leaked:
        raise AssertionError(f"market columns used as inputs: {sorted(leaked)}")
    if condition in ("A", "B"):
        bad = [n for n, (src, col) in numeric_map.items() if src == "pub" and col in FORBIDDEN_COLUMNS]
        if bad:
            raise AssertionError(f"market-based public columns used in a blind condition: {bad}")
    return Dataset(base, numeric, categorical, n_before, condition)


def restrict_inputs(ds: Dataset, numeric) -> Dataset:
    """Same data with a smaller set of numeric inputs (used for the input ablation)."""
    return Dataset(ds.frame, [n for n in ds.numeric if n in numeric], ds.categorical, ds.n_before_positive_filter, ds.condition)


def permuted_target(ds: Dataset, seed: int = 0) -> Dataset:
    """Negative control: the target is shuffled across securities, so no input can explain it."""
    f = ds.frame.copy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(f))
    f["y"] = f["y"].to_numpy()[perm]
    f["P"] = f["V"] * np.exp(f["y"])            # keeps y = ln(P / V) consistent
    return Dataset(f, ds.numeric, ds.categorical, ds.n_before_positive_filter, ds.condition)


def load_all_securities(public_csv, validation_csv, condition: str = "A", sample: str = "primary") -> pd.DataFrame:
    """Raw absolute deviation of every valued security, including those with a non-positive estimate."""
    pub, val = pd.read_csv(public_csv), pd.read_csv(validation_csv)
    mode = {"A": "pseudo_private_a", "B": "pseudo_private_b"}[condition]
    est = val[(val["mode"] == mode) & (val["status"] == "valued")][["ticker", "intrinsic_price"]]
    d = pub[["ticker", "market_price"]].merge(est, on="ticker")
    if sample == "primary":
        d = d[~d["ticker"].isin(MULTI_CLASS_ISSUERS)]
    d["ape_raw"] = (d["intrinsic_price"] / d["market_price"] - 1.0).abs() * 100.0
    return d.set_index("ticker")


# --------------------------------------------------------------------------- folds and preprocessing

def grouped_folds(groups, n_splits: int = 5, seed: int = 0):
    """Random folds in which every group (issuer) falls entirely into one fold."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    parts = np.array_split(rng.permutation(unique), n_splits)
    idx = np.arange(len(groups))
    return [(idx[~np.isin(groups, part)], idx[np.isin(groups, part)]) for part in parts]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Limits every column to the 1st-99th percentile range seen when fitted."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.nanquantile(X, self.lower, axis=0), np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def make_pipeline(kind: str, numeric, categorical, seed: int = 0) -> Pipeline:
    num_steps = [("impute", SimpleImputer(strategy="median")), ("winsor", Winsorizer())]
    if kind == "elastic_net":
        num_steps.append(("scale", StandardScaler()))
        model = ElasticNet(max_iter=50_000)
    elif kind == "boosting":
        model = HistGradientBoostingRegressor(max_iter=BOOSTING_ITERATIONS, early_stopping=False, random_state=seed)
    else:
        raise ValueError(kind)
    pre = ColumnTransformer([
        ("num", Pipeline(num_steps), list(numeric)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(categorical)),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def tuned_model(kind, numeric, categorical, groups_train, seed):
    grid = ELASTIC_NET_GRID if kind == "elastic_net" else BOOSTING_GRID
    return GridSearchCV(make_pipeline(kind, numeric, categorical, seed), grid,
                        cv=grouped_folds(groups_train, 5, seed + 1000),
                        scoring="neg_mean_absolute_error", n_jobs=-1)


def sector_constants(y_train, sector_train):
    overall = float(np.median(y_train))
    s = pd.Series(y_train).groupby(pd.Series(sector_train).to_numpy())
    med, cnt = s.median(), s.size()
    return overall, {k: float(med[k]) for k in med.index if cnt[k] >= MIN_SECTOR_OBS}


# --------------------------------------------------------------------------- nested cross-validation

def predict_out_of_fold(ds: Dataset, folds, seed: int = 0, keep_models: bool = False):
    """Out-of-fold predictions of y for every step. `folds` is a list of (train, test) index arrays."""
    X, y, g = ds.X, ds.y, ds.groups
    pred = {k: np.full(len(y), np.nan) for k in STEPS}
    pred["raw"][:] = 0.0
    clipped = {k: 0 for k in ("elastic_net", "boosting")}
    fitted = []
    for tr, te in folds:
        assert not set(g[tr]) & set(g[te]), "issuer present in both training and test fold"
        lo, hi = y[tr].min(), y[tr].max()
        overall, by_sector = sector_constants(y[tr], X["sector"].iloc[tr])
        pred["constant"][te] = overall
        pred["sector"][te] = [by_sector.get(s, overall) for s in X["sector"].iloc[te]]
        models = {}
        for kind in ("elastic_net", "boosting"):
            m = tuned_model(kind, ds.numeric, ds.categorical, g[tr], seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X.iloc[tr], y[tr])
            p = m.predict(X.iloc[te])
            clipped[kind] += int(((p < lo) | (p > hi)).sum())
            pred[kind][te] = np.clip(p, lo, hi)
            models[kind] = m.best_estimator_
        if keep_models:
            fitted.append((tr, te, models))
    assert not any(np.isnan(v).any() for v in pred.values())
    return pred, clipped, fitted


def ape(ds: Dataset, y_hat) -> np.ndarray:
    """Absolute percentage deviation of the corrected value from the market price."""
    v_star = ds.frame["V"].to_numpy() * np.exp(y_hat)
    return np.abs(v_star / ds.frame["P"].to_numpy() - 1.0) * 100.0


def signed(ds: Dataset, y_hat) -> np.ndarray:
    return (ds.frame["V"].to_numpy() * np.exp(y_hat) / ds.frame["P"].to_numpy() - 1.0) * 100.0


def metrics(ds: Dataset, y_hat) -> dict:
    a, s = ape(ds, y_hat), signed(ds, y_hat)
    return {"median_ape": float(np.median(a)), "mape": float(a.mean()), "within25": float((a <= 25).mean() * 100),
            "within50": float((a <= 50).mean() * 100), "median_signed": float(np.median(s)),
            "mae_log": float(np.abs(ds.y - y_hat).mean())}


def sign_test(a, b) -> dict:
    """Paired two-sided sign test: is `a` smaller than `b` more often than chance?"""
    better, worse = int((a < b - 1e-9).sum()), int((a > b + 1e-9).sum())
    n = better + worse
    z = (better - n / 2) / np.sqrt(n / 4) if n else 0.0
    return {"better": better, "worse": worse, "ties": int(len(a) - n), "z": float(z),
            "p_normal": float(2 * norm.sf(abs(z))), "p_exact": float(binomtest(better, n, 0.5).pvalue) if n else 1.0}


def mcnemar(a, b, limit: float = 25.0) -> dict:
    ia, ib = a <= limit, b <= limit
    gained, lost = int((ia & ~ib).sum()), int((~ia & ib).sum())
    n = gained + lost
    return {"gained": gained, "lost": lost, "p_exact": float(binomtest(min(gained, lost), n, 0.5).pvalue) if n else 1.0}


def bootstrap_median_difference(a, b, n_boot: int = 5000, seed: int = 0) -> dict:
    """Paired bootstrap of median(a) - median(b), resampling securities."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = np.median(a[idx], axis=1) - np.median(b[idx], axis=1)
    return {"difference": float(np.median(a) - np.median(b)), "ci_low": float(np.quantile(d, 0.025)),
            "ci_high": float(np.quantile(d, 0.975)), "share_below_zero": float((d < 0).mean())}


# --------------------------------------------------------------------------- interpretation

def _parent(name: str, categorical) -> str:
    name = name.split("__", 1)[-1]
    for c in categorical:
        if name.startswith(c + "_"):
            return c
    return name


def shap_out_of_fold(ds: Dataset, fitted):
    """Mean absolute SHAP value per input, computed on the test fold of each boosting model."""
    import shap  # optional dependency
    rows = []
    for tr, te, models in fitted:
        pipe = models["boosting"]
        Xt = pipe.named_steps["pre"].transform(ds.X.iloc[te])
        names = [_parent(n, ds.categorical) for n in pipe.named_steps["pre"].get_feature_names_out()]
        sv = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xt)
        frame = pd.DataFrame(sv, columns=names).T.groupby(level=0).sum().T   # one-hot columns back to their input
        frame.index = ds.frame["ticker"].iloc[te].to_numpy()
        rows.append(frame)
    values = pd.concat(rows).loc[ds.frame["ticker"]]
    importance = values.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").to_frame()
    # Spearman correlation between the input and its SHAP value: +1 means that higher values of the
    # input push the predicted correction upwards. Descriptive only.
    direction = []
    for f in importance.index:
        if f in ds.numeric and values[f].abs().sum() > 0:
            x = pd.to_numeric(ds.frame[f], errors="coerce")
            direction.append(float(pd.Series(x.to_numpy()).corr(pd.Series(values[f].to_numpy()), method="spearman")))
        else:
            direction.append(np.nan)
    importance["direction"] = direction
    return values, importance


def elastic_net_coefficients(ds: Dataset, fold_sets, seed: int = 0) -> pd.DataFrame:
    """Standardised coefficients of the model fitted on all data, and their stability across training folds."""
    full = tuned_model("elastic_net", ds.numeric, ds.categorical, ds.groups, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full.fit(ds.X, ds.y)
    best = full.best_estimator_
    names = [n.split("__", 1)[-1] for n in best.named_steps["pre"].get_feature_names_out()]
    out = pd.DataFrame({"coefficient": best.named_steps["model"].coef_}, index=names)
    signs = []
    for folds in fold_sets:
        for tr, _ in folds:
            m = make_pipeline("elastic_net", ds.numeric, ds.categorical, seed).set_params(**full.best_params_)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(ds.X.iloc[tr], ds.y[tr])
            c = pd.Series(m.named_steps["model"].coef_,
                          index=[n.split("__", 1)[-1] for n in m.named_steps["pre"].get_feature_names_out()])
            signs.append(np.sign(c))
    signs = pd.DataFrame(signs).reindex(columns=names).fillna(0)
    out["share_nonzero"] = (signs != 0).mean().to_numpy()
    out["share_same_sign"] = [(signs[n] == np.sign(out.loc[n, "coefficient"])).mean() if out.loc[n, "coefficient"] != 0 else np.nan
                              for n in names]
    out.attrs["best_params"] = full.best_params_
    return out.reindex(out["coefficient"].abs().sort_values(ascending=False).index)


def library_versions() -> dict:
    import platform
    import scipy
    import sklearn
    v = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
         "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
    try:
        import shap
        v["shap"] = shap.__version__
    except ImportError:
        v["shap"] = None
    return v


# --------------------------------------------------------------------------- full analysis

def run(public_csv, validation_csv, out_dir, repeats: int = 20, seed: int = 0, quick: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(public_csv, validation_csv, "A", "primary")
    summary = {"condition": "A", "sample": "primary", "n_securities": ds.n_before_positive_filter,
               "n_used": len(ds.frame), "n_excluded_non_positive": ds.n_before_positive_filter - len(ds.frame),
               "n_issuers": int(len(np.unique(ds.groups))), "inputs": ds.numeric + ds.categorical,
               "target_median": float(np.median(ds.y)), "target_sd": float(ds.y.std()), "seed": seed, "repeats": repeats}

    # --- main run (fixed seed): predictions, tests, interpretation
    folds0 = grouped_folds(ds.groups, 5, seed)
    pred, clipped, fitted = predict_out_of_fold(ds, folds0, seed, keep_models=True)
    apes = {k: ape(ds, v) for k, v in pred.items()}
    oof = ds.frame[["ticker", "issuer", "sector", "P", "V", "y"]].copy()
    for k in STEPS:
        oof[f"yhat_{k}"], oof[f"ape_{k}"] = pred[k], apes[k]
    oof.to_csv(out / "oof_predictions.csv", index=False)

    main = pd.DataFrame({k: metrics(ds, pred[k]) for k in STEPS}).T
    main.to_csv(out / "metrics_main.csv")
    tests = []
    for a, b in [("constant", "raw"), ("sector", "constant"), ("elastic_net", "constant"), ("boosting", "constant"),
                 ("elastic_net", "sector"), ("boosting", "sector"), ("boosting", "elastic_net")]:
        tests.append({"step": a, "against": b, **sign_test(apes[a], apes[b]),
                      **{f"mcnemar_{k}": v for k, v in mcnemar(apes[a], apes[b]).items()},
                      **{f"boot_{k}": v for k, v in bootstrap_median_difference(apes[a], apes[b], seed=seed).items()}})
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "paired_tests.csv", index=False)
    summary.update(main=main.round(3).to_dict("index"), clipped_predictions=clipped,
                   chosen_settings=[{k: {p.split("__")[1]: v for p, v in m.get_params().items()
                                         if p in ELASTIC_NET_GRID or p in BOOSTING_GRID} for k, m in models.items()}
                                    for _, _, models in fitted])

    # --- all securities of the sample: corrected where a correction exists, raw DCF otherwise
    allsec = load_all_securities(public_csv, validation_csv, "A", "primary")
    cov = {}
    for k in STEPS:
        a_all = allsec["ape_raw"].copy()
        a_all.loc[ds.frame["ticker"]] = apes[k]
        cov[k] = {"n": int(len(a_all)), "median_ape": float(a_all.median()), "mape": float(a_all.mean()),
                  "within25": float((a_all <= 25).mean() * 100), "within25_count": int((a_all <= 25).sum())}
    pd.DataFrame(cov).T.to_csv(out / "metrics_all_securities.csv")
    summary["all_securities"] = cov

    by_sector = oof.groupby("sector").agg(n=("y", "size"), **{f"median_ape_{k}": (f"ape_{k}", "median") for k in STEPS})
    by_sector.to_csv(out / "metrics_by_sector.csv")

    try:
        shap_values, importance = shap_out_of_fold(ds, fitted)
        shap_values.to_csv(out / "shap_values_oof.csv")
        importance.to_csv(out / "shap_importance.csv")
        summary["shap_available"] = True
    except ImportError:
        summary["shap_available"] = False

    # --- stability across fold assignments
    rep_rows, fold_sets, wins = [], [folds0], {"elastic_net": [], "boosting": []}
    tickers = ds.frame["ticker"].to_numpy()
    rep_pred = [pd.DataFrame({"repeat": 0, "ticker": tickers, "step": k, "yhat": pred[k], "ape": apes[k]}) for k in STEPS]
    for r in range(1, 1 if quick else repeats):
        folds = grouped_folds(ds.groups, 5, seed + r)
        fold_sets.append(folds)
        p, _, _ = predict_out_of_fold(ds, folds, seed + r)
        for k in STEPS:
            rep_rows.append({"repeat": r, "step": k, **metrics(ds, p[k])})
            rep_pred.append(pd.DataFrame({"repeat": r, "ticker": tickers, "step": k, "yhat": p[k], "ape": ape(ds, p[k])}))
        for k in wins:
            wins[k].append(sign_test(ape(ds, p[k]), ape(ds, p["constant"])))
    for k in STEPS:
        rep_rows.append({"repeat": 0, "step": k, **metrics(ds, pred[k])})
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(out / "metrics_repeats.csv", index=False)
    # out-of-fold prediction of every security in every repetition, so that each figure can be checked independently
    pd.concat(rep_pred, ignore_index=True).to_csv(out / "oof_predictions_repeats.csv", index=False)
    stab = rep.groupby("step")[["median_ape", "mape", "within25", "median_signed"]].agg(["median", "min", "max"]).loc[STEPS]
    stab.to_csv(out / "metrics_stability.csv")
    summary["repeats_ml_better_than_constant_p05"] = {
        k: int(sum(w["better"] > w["worse"] and w["p_exact"] < 0.05 for w in v)) for k, v in wins.items()}

    coef = elastic_net_coefficients(ds, fold_sets[:5], seed)
    coef.to_csv(out / "elastic_net_coefficients.csv")
    summary["elastic_net_full_fit_settings"] = {k.split("__")[1]: v for k, v in coef.attrs["best_params"].items()}

    if not quick:
        # --- robustness 1: leave one sector out
        sec = ds.frame["sector"].to_numpy()
        small = [s for s in np.unique(sec) if (sec == s).sum() < 10]
        lab = np.where(np.isin(sec, small), "small_sectors", sec)
        idx = np.arange(len(sec))
        loso = [(idx[lab != s], idx[lab == s]) for s in np.unique(lab)]
        p, _, _ = predict_out_of_fold(ds, loso, seed)
        pd.DataFrame({k: metrics(ds, p[k]) for k in STEPS}).T.to_csv(out / "metrics_leave_sector_out.csv")

        # --- robustness 3: inputs saved by the pseudo-private run only (no input taken from the public file)
        own = restrict_inputs(ds, [n for n, (src, _) in BLIND_NUMERIC.items() if src == "val"])
        rows = []
        for r in range(5):
            p, _, _ = predict_out_of_fold(own, grouped_folds(own.groups, 5, seed + r), seed + r)
            rows += [{"repeat": r, "step": k, **metrics(own, p[k])} for k in STEPS]
        pd.DataFrame(rows).groupby("step")[["median_ape", "mape", "within25"]].median().loc[STEPS].to_csv(
            out / "metrics_inputs_from_run_only.csv")

        # --- negative control: shuffled target
        rows = []
        for r in range(5):
            ctl = permuted_target(ds, seed + r)
            p, _, _ = predict_out_of_fold(ctl, grouped_folds(ctl.groups, 5, seed + r), seed + r)
            c = ape(ctl, p["constant"])
            rows += [{"repeat": r, "step": k, **metrics(ctl, p[k]), **{f"vs_constant_{a}": b for a, b in sign_test(ape(ctl, p[k]), c).items()}}
                     for k in STEPS]
        pd.DataFrame(rows).to_csv(out / "negative_control.csv", index=False)

        # --- robustness 2: other conditions and the full sample (share classes grouped by issuer)
        other = []
        for cond, samp in [("A", "all"), ("B", "primary"), ("public", "primary")]:
            d2 = load_dataset(public_csv, validation_csv, cond, samp)
            for r in range(5):
                p, _, _ = predict_out_of_fold(d2, grouped_folds(d2.groups, 5, seed + r), seed + r)
                for k in STEPS:
                    other.append({"condition": cond, "sample": samp, "n": len(d2.frame), "repeat": r, "step": k, **metrics(d2, p[k])})
        other = pd.DataFrame(other)
        other.to_csv(out / "metrics_other_conditions_repeats.csv", index=False)
        other.groupby(["condition", "sample", "n", "step"])[["median_ape", "mape", "within25"]].median().to_csv(
            out / "metrics_other_conditions.csv")

    summary["versions"] = library_versions()
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tabular correction layer for the DCF estimates (thesis Section 3.4).")
    ap.add_argument("--public", required=True, help="public batch CSV")
    ap.add_argument("--validation", required=True, help="pseudo-private validation CSV")
    ap.add_argument("--out", default="results/ai", help="output folder")
    ap.add_argument("--repeats", type=int, default=20, help="repetitions of the nested cross-validation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="main run only (no repetitions or robustness checks)")
    a = ap.parse_args(argv)
    s = run(a.public, a.validation, a.out, a.repeats, a.seed, a.quick)
    print(f"securities used: {s['n_used']} of {s['n_securities']}  (non-positive DCF estimate: {s['n_excluded_non_positive']})")
    print(pd.DataFrame(s["main"]).T.loc[STEPS].round(2).to_string())
    print(f"results written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests of the correction layer: leakage rules, fold integrity, determinism and the basic identities."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dcf import ai_layer as ai

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "results" / "batch_20260914_192139.csv"
VAL = ROOT / "results" / "validation_v7.csv"
needs_data = pytest.mark.skipif(not (PUB.exists() and VAL.exists()), reason="run outputs not present")


def synthetic(n=120, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 0.7 + (0.8 * x if signal else 0.0) + rng.normal(scale=0.3, size=n)
    f = pd.DataFrame({"ticker": [f"T{i}" for i in range(n)], "V": 50.0, "x1": x, "x2": rng.normal(size=n),
                      "sector": rng.choice(["a", "b", "c"], size=n)})
    f["issuer"] = f["ticker"]
    f.loc[1, "issuer"] = f.loc[0, "issuer"]           # two share classes of one issuer
    f["y"] = y
    f["P"] = f["V"] * np.exp(f["y"])
    return ai.Dataset(f, ["x1", "x2"], ["sector"], n, "A")


def test_no_market_column_is_an_input():
    inputs = set(ai.BLIND_NUMERIC) | set(ai.BLIND_CATEGORICAL)
    assert not inputs & ai.FORBIDDEN_COLUMNS
    from_public = {col for src, col in ai.BLIND_NUMERIC.values() if src == "pub"}
    assert not from_public & ai.FORBIDDEN_COLUMNS


def test_folds_keep_issuers_together_and_cover_everything():
    groups = np.array(["A", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J"])
    folds = ai.grouped_folds(groups, 5, seed=3)
    tested = np.concatenate([te for _, te in folds])
    assert sorted(tested) == list(range(len(groups)))
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])
        assert not set(tr) & set(te)


def test_winsorizer_uses_training_limits_only():
    w = ai.Winsorizer().fit(np.arange(101, dtype=float).reshape(-1, 1))
    out = w.transform(np.array([[-50.0], [50.0], [500.0]]))
    assert out[0, 0] == pytest.approx(1.0) and out[1, 0] == 50.0 and out[2, 0] == pytest.approx(99.0)


def test_constant_step_is_training_median_and_predictions_are_clipped():
    ds = synthetic()
    folds = ai.grouped_folds(ds.groups, 5, 0)
    pred, _, _ = ai.predict_out_of_fold(ds, folds, 0)
    for tr, te in folds:
        assert np.allclose(pred["constant"][te], np.median(ds.y[tr]))
        for k in ("elastic_net", "boosting"):
            assert pred[k][te].min() >= ds.y[tr].min() - 1e-12 and pred[k][te].max() <= ds.y[tr].max() + 1e-12
    assert np.all(pred["raw"] == 0)


def test_corrected_value_identity():
    ds = synthetic()
    assert np.allclose(ai.ape(ds, ds.y), 0.0, atol=1e-9)            # perfect prediction -> V* = P
    assert np.allclose(ai.ape(ds, np.zeros(len(ds.y))), np.abs(ds.frame["V"] / ds.frame["P"] - 1) * 100)


def test_results_are_deterministic():
    ds = synthetic()
    a, _, _ = ai.predict_out_of_fold(ds, ai.grouped_folds(ds.groups, 5, 7), 7)
    b, _, _ = ai.predict_out_of_fold(ds, ai.grouped_folds(ds.groups, 5, 7), 7)
    for k in ai.STEPS:
        assert np.array_equal(a[k], b[k])


def test_models_find_a_real_signal_and_nothing_in_noise():
    ds = synthetic(n=200, signal=True)
    p, _, _ = ai.predict_out_of_fold(ds, ai.grouped_folds(ds.groups, 5, 0), 0)
    assert ai.metrics(ds, p["elastic_net"])["mae_log"] < 0.75 * ai.metrics(ds, p["constant"])["mae_log"]
    noise = synthetic(n=200, signal=False)
    q, _, _ = ai.predict_out_of_fold(noise, ai.grouped_folds(noise.groups, 5, 0), 0)
    assert ai.metrics(noise, q["elastic_net"])["mae_log"] > 0.9 * ai.metrics(noise, q["constant"])["mae_log"]


def test_sign_test_counts():
    r = ai.sign_test(np.array([1.0, 1.0, 3.0, 2.0]), np.array([2.0, 2.0, 1.0, 2.0]))
    assert (r["better"], r["worse"], r["ties"]) == (2, 1, 1)


@needs_data
def test_real_sample_definition():
    ds = ai.load_dataset(PUB, VAL, "A", "primary")
    assert ds.n_before_positive_filter == 411 and len(ds.frame) == 358
    assert not set(ds.frame["ticker"]) & set(ai.MULTI_CLASS_ISSUERS)
    assert (ds.frame["V"] > 0).all() and np.allclose(ds.frame["y"], np.log(ds.frame["P"] / ds.frame["V"]))
    full = ai.load_dataset(PUB, VAL, "A", "all")
    assert full.frame.loc[full.frame["ticker"].isin(["GOOG", "GOOGL"]), "issuer"].nunique() == 1


@needs_data
def test_inputs_do_not_change_when_the_price_changes():
    """Changing every market price must leave the model inputs untouched."""
    ds = ai.load_dataset(PUB, VAL, "A", "primary")
    pub = pd.read_csv(PUB)
    pub["market_price"] = pub["market_price"] * 3.0
    tmp = ROOT / "results" / "_tmp_prices.csv"
    pub.to_csv(tmp, index=False)
    try:
        ds2 = ai.load_dataset(tmp, VAL, "A", "primary")
    finally:
        tmp.unlink()
    pd.testing.assert_frame_equal(ds.X, ds2.X)
    assert np.allclose(ds2.y - ds.y, np.log(3.0))

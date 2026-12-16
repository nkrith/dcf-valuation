# Reproducing the results of Chapter 5

All figures of Chapter 5 are recomputed from the two saved run outputs in `results/`. No valuation is re-run:
the valuations themselves depend on data retrieved live on 14 September 2026 and are reproducible only from
these files.

| File | Content |
|---|---|
| `results/batch_20260914_192139.csv` | Public baseline, one row per valued security (417) |
| `results/validation_v7.csv` | Pseudo-private conditions A and B, one row per security and condition (503 × 2) |

Code of the runs: tag `v2.2-final-runs` (commit 84a1a34). Analysis scripts, correction layer, tests and outputs:
tag `v2.3-analysis`.

## Setup

```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Reported numbers were produced with Python 3.13, pandas 3.0, scikit-learn 1.9.1, shap 0.54.1 and scipy 1.18.
Other library versions may change the decimals of Section 5.4; the committed outputs in `results/ai` are the
reference.

## Sections 5.1 to 5.3

```
cd results
python rescore.py batch_20260914_192139.csv validation_v7.csv          # Tables 5.6, 5.7, 5.8
python tables_ch5.py batch_20260914_192139.csv validation_v7.csv --check   # every figure of 5.1-5.3
```

`tables_ch5.py --check` compares each of the 107 figures with the value printed in the thesis and reports any
difference. Expected last line: `107 figures, 0 differ from the thesis`.

## Section 5.4 (correction layer)

```
python -m dcf.ai_layer --public results/batch_20260914_192139.csv \
       --validation results/validation_v7.csv --out results/ai_check
python results/make_figures.py results/ai   # Figures 5.1 and 5.2
pytest tests                             # 10 tests of the correction layer
```

The full run (20 repetitions and all checks) takes about 15 minutes. `results/ai_check` should match
`results/ai`. Main files:

| File | Content |
|---|---|
| `oof_predictions.csv` | Out-of-fold prediction of every company, first division (Tables 5.9, 5.10) |
| `oof_predictions_repeats.csv` | Out-of-fold prediction of every company in each of the 20 repetitions |
| `metrics_repeats.csv`, `metrics_stability.csv` | Measures per repetition; medians and ranges of Table 5.9 |
| `paired_tests.csv` | Sign tests and bootstrap intervals of Table 5.10 |
| `metrics_by_sector.csv` | Table 5.11 |
| `metrics_leave_sector_out.csv`, `negative_control.csv`, `metrics_inputs_from_run_only.csv`, `metrics_other_conditions.csv` | Table 5.12 |
| `shap_importance.csv`, `shap_values_oof.csv`, `elastic_net_coefficients.csv` | Figure 5.2 and the interpretation |
| `summary.json` | Sample sizes, settings and library versions |

## Minority interests and preferred equity (sensitivity, needs internet)

In version 2.2, `batch.py` and `validate.py` pass only cash and debt to the equity bridge, so minority interests
and preferred equity were zero in every reported valuation (thesis Sections 3.2 and 4.6). The size of the omission
is estimated by

```
python results/mi_pe_check.py results/batch_20260914_192139.csv results/validation_v7.csv
```

which retrieves both items from the provider, deducts them per share from the saved estimates and rescores. The
amounts are retrieved on the day the script runs, not on 14 September 2026. Output: `results/mi_pe_amounts.csv`.


# Validation, Testing, and Reproducibility

## 1. Overview

The 5G Network Performance Analytics project implements a
structured validation strategy to verify dataset integrity,
feature engineering correctness, temporal consistency,
machine learning preprocessing, and analytical reproducibility.

The validation framework combines:

- Automated software tests
- Mathematical verification
- Data integrity checks
- Data leakage prevention tests
- End-to-end pipeline execution
- Regression testing
- Numerical reproducibility checks
- Manual dashboard verification

The primary validation scope is the advanced V2 analytical
pipeline.

---

## 2. Automated Testing Framework

Automated tests are implemented using pytest, NumPy, Pandas,
and Scikit-learn.

The test suite is organized into four modules.

| Test Module | Number of Tests |
|---|---:|
| `test_dataset.py` | 8 |
| `test_feature_engineering.py` | 13 |
| `test_data_leakage.py` | 6 |
| `test_model_utils.py` | 12 |
| Total | 39 |

Module-scoped pytest fixtures are used to generate and reuse
synthetic datasets and processed observations.

The standard test configuration uses:

| Parameter | Value |
|---|---:|
| Synthetic observations | 20,000 |
| Network cells | 20 |
| Random seed | 42 |
| Historical window | 10 observations |
| Processed observations | 19,800 |
| Temporal model features | 34 |

---

## 3. Dataset Integrity Tests

Implementation: `tests/test_dataset.py`

Eight automated tests verify the structural, numerical,
and temporal properties of the synthetic dataset.

| Test Function | Validation Objective |
|---|---|
| `test_dataset_size` | Verify that the dataset contains 20,000 observations |
| `test_required_columns` | Verify that all 12 required columns exist |
| `test_no_missing_values` | Ensure that the dataset contains no missing values |
| `test_network_configuration` | Verify cell counts, technology distribution, and bandwidth |
| `test_kpi_ranges` | Verify configured numerical KPI boundaries |
| `test_anomaly_labels` | Verify anomaly categories and binary label consistency |
| `test_temporal_consistency` | Verify unique cell-timestamp pairs and sampling intervals |
| `test_reproducibility` | Verify identical dataset generation with the same seed |

### 3.1 Dataset Configuration

The tests verify:

- 20 unique network cells.
- 10 LTE cells.
- 10 5G NR cells.
- 10,000 LTE observations.
- 10,000 5G NR observations.
- LTE bandwidth of 20 MHz.
- 5G NR bandwidth of 100 MHz.

### 3.2 Numerical KPI Boundaries

| KPI | Minimum | Maximum |
|---|---:|---:|
| RSRP | -145 dBm | -65 dBm |
| RSRQ | -25 dB | -3 dB |
| SINR | -20 dB | 35 dB |
| Network Load | 0 | 1 |
| Latency | 5 ms | 250 ms |
| Downlink Throughput | 0 Mbps | Not explicitly tested |

These boundaries represent the configured synthetic
simulation constraints.

They are not intended to define universal operational
limits for LTE or 5G NR networks.

### 3.3 Label Consistency

The dataset must contain exactly the following anomaly
categories:

- `normal`
- `congestion`
- `interference`
- `coverage_loss`

The binary anomaly label must satisfy:

`is_anomaly = 1 if anomaly_type != "normal" else 0`

This test verifies consistency between the binary and
multi-class ground-truth labels.

### 3.4 Temporal Consistency

The temporal consistency test verifies that:

- No duplicate cell-timestamp pairs exist.
- Consecutive timestamps within each cell are separated
  by exactly one second.

These properties are important for constructing historical
rolling features.

### 3.5 Dataset Reproducibility

The dataset is generated twice using identical configuration
parameters and random seed 42.

The resulting DataFrames are compared using:

`pd.testing.assert_frame_equal()`

The test verifies reproducibility under the tested software
environment and generator configuration.

---

## 4. Feature Engineering Tests

Implementation: `tests/test_feature_engineering.py`

Thirteen automated tests verify feature structure,
mathematical correctness, numerical validity, and
preservation of the input dataset.

| Test Function | Validation Objective |
|---|---|
| `test_processed_dataset_size` | Verify 19,800 processed observations |
| `test_feature_count` | Verify 40 processed dataset columns |
| `test_no_missing_values` | Ensure no missing values remain |
| `test_no_infinite_values` | Ensure numerical features are finite |
| `test_physical_features_exist` | Verify all four physical engineered features |
| `test_temporal_features_exist` | Verify all 24 temporal engineered features |
| `test_spectral_efficiency` | Verify spectral efficiency calculations |
| `test_theoretical_capacity` | Verify Shannon-inspired capacity calculations |
| `test_capacity_utilization` | Verify capacity utilization calculations |
| `test_latency_excess` | Verify technology-specific latency excess |
| `test_rolling_mean` | Verify the first historical RSRP mean for each cell |
| `test_temporal_deviation` | Verify RSRP deviation calculations |
| `test_input_dataset_not_modified` | Verify that feature engineering preserves the original input |

### 4.1 Processed Dataset Structure

The processed dataset must contain:

| Component | Columns |
|---|---:|
| Original dataset columns | 12 |
| Physical engineered features | 4 |
| Temporal engineered features | 24 |
| Total | 40 |

The first ten observations of each cell are excluded
because sufficient historical measurements are not yet
available.

Expected processed dataset size:

`20,000 - (20 × 10) = 19,800`

### 4.2 Physical Feature Verification

The four physical engineered features are independently
recalculated and compared with the implementation outputs.

#### Spectral Efficiency

`Spectral Efficiency = Downlink Throughput / Bandwidth`

The test verifies numerical agreement between the
implemented feature and the independently calculated
reference values.

#### Theoretical Capacity

The SINR is converted from decibels to linear scale:

`SINR_linear = 10^(SINR_dB / 10)`

The theoretical capacity reference is calculated as:

`Capacity = Bandwidth × log2(1 + SINR_linear)`

This verifies the implementation of the Shannon-inspired
capacity equation.

#### Capacity Utilization

`Capacity Utilization = Throughput / max(Capacity, 0.001)`

The lower bound prevents division by an excessively small
capacity value.

#### Latency Excess

`Latency Excess = Latency - Reference Latency`

The reference latency is defined as:

| Network Technology | Reference Latency |
|---|---:|
| LTE | 30 ms |
| 5G NR | 15 ms |

These reference values are simulation assumptions rather
than standardized latency requirements.

### 4.3 Temporal Feature Verification

The test suite verifies the presence of four temporal
transformations for each of six network KPIs.

| KPI | Change | Rolling Mean | Rolling Std | Deviation |
|---|---|---|---|---|
| RSRP | Yes | Yes | Yes | Yes |
| RSRQ | Yes | Yes | Yes | Yes |
| SINR | Yes | Yes | Yes | Yes |
| Network Load | Yes | Yes | Yes | Yes |
| Downlink Throughput | Yes | Yes | Yes | Yes |
| Latency | Yes | Yes | Yes | Yes |

For each cell, the first available historical RSRP rolling
mean is independently calculated using the first ten
raw observations.

The RSRP deviation is independently verified across the
processed dataset:

`RSRP Deviation = Current RSRP - Historical RSRP Mean`

The test suite verifies the existence of all temporal
features, but does not independently verify every temporal
formula for every KPI and observation.

### 4.4 Numerical Stability

The processed dataset is checked for:

- Missing values.
- Positive infinity.
- Negative infinity.

The numerical validity check uses:

`np.isfinite()`

This verifies that the generated numerical features are
suitable for the tested machine learning pipeline.

### 4.5 Input Dataset Preservation

A deep copy of the original dataset is created before
feature engineering.

After feature engineering, the original input is compared
with the preserved copy.

This verifies that the feature engineering function does
not modify the supplied input dataset in place.

---

## 5. Data Leakage Prevention Tests

Implementation: `tests/test_data_leakage.py`

Data leakage is a significant risk in machine learning
systems involving time-dependent measurements.

The project includes six dedicated tests addressing
temporal leakage, cross-cell contamination, label
dependency, and partition separation.

| Test Function | Validation Objective |
|---|---|
| `test_future_data_does_not_affect_past` | Verify that modified future measurements do not change past features |
| `test_cell_independence` | Verify that modifying one cell does not affect other cells |
| `test_current_sample_excluded_from_history` | Verify that the current RSRP sample is excluded from historical statistics |
| `test_labels_do_not_affect_features` | Verify that changing target labels does not change engineered predictors |
| `test_chronological_split` | Verify the expected chronological partition design |
| `test_input_order_independence` | Verify identical feature engineering after input row shuffling |

### 5.1 Future Information Leakage

The original dataset is processed using the standard
feature engineering pipeline.

A cutoff timestamp is selected at index 500 of the
sorted unique timestamps.

Future observations are modified as follows:

| KPI | Modification |
|---|---|
| RSRP | Decrease by 30 dB |
| SINR | Decrease by 15 dB |
| Network Load | Set to 0.99 |
| Latency | Increase by 100 ms |

Feature engineering is executed again.

All processed observations at or before the cutoff
timestamp must remain identical.

This verifies that the tested future modifications
do not influence historical feature calculations.

### 5.2 Cell Independence

RSRP measurements belonging to cell 1 are reduced
by 40 dB.

The feature engineering pipeline is executed again.

All processed observations belonging to other cells
must remain identical.

This verifies isolation of cell-specific feature
calculations under the tested modification.

### 5.3 Current Observation Exclusion

The RSRP value at observation index 10 of cell 1
is reduced by 50 dB.

The historical rolling mean and historical rolling
standard deviation at the corresponding timestamp
must remain unchanged.

This verifies that the current observation is not
included in its own historical RSRP statistics.

The intended historical feature relationship is:

`History(t) = {x(t-10), ..., x(t-1)}`

The current observation x(t) may be used in current
features, change features, and deviation calculations,
but not in the historical rolling statistics.

### 5.4 Label Independence

All anomaly labels are replaced with normal labels:

- `is_anomaly = 0`
- `anomaly_type = "normal"`

Feature engineering is executed again.

After removing the two label columns, the original
and modified processed datasets must remain identical.

This verifies that engineered predictors do not depend
on the supplied ground-truth labels.

### 5.5 Chronological Partition Validation

The chronological partition design is independently
reconstructed inside the test.

The expected partition sizes are:

| Partition | Observations |
|---|---:|
| Training | 9,900 |
| Validation | 3,760 |
| Testing | 5,740 |
| Excluded boundary observations | 400 |
| Total | 19,800 |

The test verifies:

- Correct partition sizes.
- Training observations precede validation observations.
- Validation observations precede test observations.
- Boundary timestamp separation exceeds ten seconds.
- No shared row indices between partitions.

This test independently verifies the partition design.

The shared production implementation in
`model_utils.py` is tested separately in the model
utility test module.

### 5.6 Input Order Independence

The input dataset is randomly shuffled using seed 42.

Feature engineering is performed on both the original
and shuffled datasets.

The resulting processed DataFrames must be identical.

This verifies that feature engineering correctly
establishes chronological and cell-specific ordering
rather than relying on the original input row order.

---

## 6. Model Utility Tests

Implementation: `tests/test_model_utils.py`

Twelve automated tests verify the shared functions used
by the advanced machine learning scripts.

| Test Function | Validation Objective |
|---|---|
| `test_static_feature_count` | Verify ten unique static features |
| `test_temporal_feature_count` | Verify 34 unique and available temporal features |
| `test_static_feature_order` | Verify consistent static feature ordering |
| `test_no_target_leakage` | Verify exclusion of target and identifier columns |
| `test_split_sizes` | Verify production partition sizes |
| `test_split_chronology` | Verify production partition separation |
| `test_split_no_overlap` | Verify disjoint production partitions |
| `test_scaled_feature_shapes` | Verify scaled array dimensions and finite values |
| `test_scaler_training_only` | Verify training-only scaler fitting |
| `test_scaler_independent_of_test_data` | Verify that test modifications do not change scaler parameters |
| `test_threshold_range` | Verify that the selected threshold lies within the score range |
| `test_threshold_optimization` | Verify F1 optimization on a separable reference example |

### 6.1 Feature Selection

The expected feature configurations are:

| Feature Set | Number of Features |
|---|---:|
| Static | 10 |
| Temporal | 34 |

The tests verify that:

- Feature names are unique.
- Temporal features exist in the processed dataset.
- The first ten temporal model inputs match the
  static feature list in the same order.

This supports consistent comparison between static
and temporal feature representations.

### 6.2 Target and Identifier Exclusion

The following columns are explicitly prohibited from
the temporal model input list:

- `is_anomaly`
- `anomaly_type`
- `timestamp`
- `cell_id`

The exclusion of ground-truth labels prevents direct
target leakage through these columns.

Timestamp and cell identifiers are also excluded as
explicit model inputs.

This does not prevent the model from learning indirect
cell-specific characteristics through physical and
temporal network features.

### 6.3 Production Split Verification

The shared `chronological_split()` function is tested
directly.

The tests verify expected partition sizes, chronological
separation, and non-overlapping row indices.

This complements the independent partition design
verification in `test_data_leakage.py`.

### 6.4 Scaled Feature Dimensions

The expected scaled feature array dimensions are:

| Array | Shape |
|---|---|
| X_train | (9900, 34) |
| X_val | (3760, 34) |
| X_test | (5740, 34) |

All values in the three arrays must be finite.

### 6.5 Training-Only Scaler Fitting

The scaler is verified using three conditions:

1. Its fitted mean must match the mean of the
   training features.
2. The scaled training features must have means
   approximately equal to zero.
3. The number of samples observed by the scaler
   must equal the training dataset size.

Numerical comparisons use an absolute tolerance
of 1e-10 where explicitly configured.

### 6.6 Independence from Test Data

All selected feature values in a copy of the test
dataset are increased by 1,000.

The feature scaling procedure is repeated.

The original and modified scaler means and scaling
parameters must remain numerically equivalent.

This verifies that changes to test observations do
not influence the fitted scaler parameters.

### 6.7 Decision Threshold Optimization

A controlled reference example is used:

`Labels = [0, 0, 0, 1, 1, 1]`

`Scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]`

The tests verify that:

- The selected threshold lies within the observed
  score range.
- Applying the selected threshold produces an
  F1-score of 1.0.

This confirms correct threshold selection for the
tested separable example.

It does not establish optimal threshold behavior
for every possible score distribution.

---

## 7. Automated Test Execution

### 7.1 Running the Complete Test Suite

From the repository root, execute:

```bash
python -m pytest -v
```

For a compact test summary:

```bash
python -m pytest -q
```

### 7.2 Running Individual Test Modules

Dataset validation:

```bash
python -m pytest tests/test_dataset.py -v
```

Feature engineering validation:

```bash
python -m pytest tests/test_feature_engineering.py -v
```

Data leakage validation:

```bash
python -m pytest tests/test_data_leakage.py -v
```

Model utility validation:

```bash
python -m pytest tests/test_model_utils.py -v
```

### 7.3 Recorded Test Results

| Test Category | Passed | Total |
|---|---:|---:|
| Dataset Integrity | 8 | 8 |
| Feature Engineering | 13 | 13 |
| Data Leakage Prevention | 6 | 6 |
| Model Utilities | 12 | 12 |
| Total | 39 | 39 |

Recorded test summary:

```text
39 passed in 4.11s
```

All automated tests passed during the recorded
end-to-end verification.

The execution time is environment-dependent and is
not intended as a performance benchmark.

The 100% test pass rate does not represent 100%
source code coverage.

---

## 8. End-to-End Pipeline Validation

The advanced analytical pipeline has been executed
from synthetic dataset generation through model
evaluation and explainability.

The following scripts are executed from the
repository root:

```bash
python src/generate_dataset.py
python src/feature_engineering.py
python src/compare_temporal_models.py
python src/classify_root_causes.py
python src/explain_model.py
```

The automated test suite is subsequently executed:

```bash
python -m pytest -q
```

### 8.1 Pipeline Verification

| Pipeline Stage | Recorded Status |
|---|---|
| V2 dataset generation | Passed |
| Physical feature engineering | Passed |
| Temporal feature engineering | Passed |
| Binary anomaly detection | Passed |
| Static versus temporal comparison | Passed |
| Multi-class classification | Passed |
| Random Forest feature importance | Passed |
| Permutation importance | Passed |
| SHAP global explanation | Passed |
| SHAP local explanation | Passed |
| Automated test suite | Passed |

The V1 dataset and historical result files are retained
as development artifacts.

The recorded advanced end-to-end execution does not
regenerate the complete historical V1 pipeline.

---

## 9. Regression Testing

Regression verification is performed to determine
whether code refactoring or repeated execution changes
the analytical results.

Before the end-to-end execution, existing datasets
and analytical output files are backed up.

After execution, file hashes are compared against
the reference artifacts.

### 9.1 Regression Comparison Results

| Comparison | Result |
|---|---:|
| Total compared artifacts | 36 |
| Byte-for-byte identical artifacts | 34 |
| Artifacts with differences | 2 |

The two artifacts exhibiting differences are:

- `root_cause_predictions.csv`
- `shap_summary.png`

The comparison includes retained historical V1 artifacts.

Unchanged V1 files are not evidence of successful
V1 regeneration because those files were not regenerated
during this execution.

### 9.2 Numerical Regression Results

The regenerated advanced dataset and the main
analytical metric files remain byte-for-byte identical.

The following analytical result groups retain their
reference numerical outputs:

- Static versus temporal model comparison.
- Anomaly-specific detection rates.
- Temporal Random Forest predictions.
- Root cause classification metrics.
- Root cause classification report.
- Hyperparameter optimization results.
- Root cause feature importance.
- Random Forest feature importance.
- Permutation importance.
- SHAP numerical feature importance.

This provides evidence that the tested code changes
and repeated execution preserve the principal
analytical results.

---

## 10. Floating-Point Reproducibility

The regenerated root cause prediction file exhibits
minor differences in floating-point values.

The differences occur in the prediction confidence
and class probability columns.

| Verification Property | Result |
|---|---|
| Dataset dimensions | Identical |
| Number of rows | 5,740 |
| Number of columns | 46 |
| Predicted class labels | Identical |
| Maximum absolute numerical difference | Approximately 4.44e-16 |
| Absolute comparison tolerance | 1e-12 |
| Numerical equivalence | Passed |

Numerical equivalence is verified using:

```python
pd.testing.assert_frame_equal(
    reference,
    regenerated,
    check_exact=False,
    rtol=0,
    atol=1e-12
)
```

The observed differences are substantially smaller
than the selected numerical tolerance.

Consequently, the regenerated root cause predictions
are considered numerically equivalent under the
defined regression comparison.

Exact byte-level equivalence is not claimed for
this file.

---

## 11. Visualization Reproducibility

The regenerated SHAP summary image differs slightly
from its reference image.

The two images are compared at the pixel level.

| Comparison Property | Result |
|---|---|
| Image dimensions | Identical |
| Image array shape | (2218, 2348, 3) |
| Percentage of differing pixels | Approximately 2.23% |
| Mean absolute channel-value difference | Approximately 0.775 |
| Maximum channel-value scale | 255 |
| Numerical SHAP importance results | Identical |

The differences are consistent with minor graphical
rendering or layout variation.

The precise cause of the image differences has not
been independently established.

The numerical SHAP importance table remains
byte-for-byte identical.

Therefore, the numerical explanation results are
reproducible under the tested configuration, while
exact pixel-level reproducibility is not guaranteed.

---

## 12. Dashboard Validation

The Streamlit dashboard is manually executed using:

```bash
python -m streamlit run app.py
```

All seven dashboard sections are manually inspected.

| Dashboard Section | Recorded Status |
|---|---|
| Network Overview | Passed |
| LTE vs 5G Comparison | Passed |
| Anomaly Detection | Passed |
| Model Comparison | Passed |
| Temporal Feature Analysis | Passed |
| Root Cause Classification | Passed |
| Explainable AI | Passed |

The dashboard verification includes visual inspection
of the displayed metrics, tables, and charts.

A Pandas compatibility warning related to filling
missing hyperparameter depth values was identified
during execution.

The original expression was replaced with explicit
string conversion before filling missing values:

```python
optimization["max_depth"].astype("string").fillna("None")
```

The dashboard was subsequently executed without
the previously observed warning.

Dashboard verification is currently manual.

Automated browser-based UI testing, cross-browser
compatibility testing, and load testing have not
been established.

---

## 13. Dependency and Environment Validation

The recorded development environment uses:

| Component | Configuration |
|---|---|
| Operating System | Windows |
| Python | 3.13.14 |
| Development Environment | Visual Studio Code |
| Environment Management | Python virtual environment |
| Automated Testing | pytest |
| Machine Learning | Scikit-learn |
| Explainability | SHAP |
| Dashboard | Streamlit |

Dependency consistency is checked using:

```bash
python -m pip check
```

The recorded dependency check reported:

```text
No broken requirements found.
```

The project maintains dependency specification files
to support reproducible installation.

However, successful execution in the existing
development environment does not independently
establish reproducibility in a newly created
environment.

### Clean-Environment Verification

An independent virtual environment was created outside
the project directory to verify installation and execution
without relying on previously installed packages.

| Verification item | Result |
|---|---|
| Operating system | Windows |
| Python version | 3.13.14 |
| Initial environment | pip only |
| Dependency installation | Passed |
| Dependency consistency (pip check) | Passed |
| Automated tests | 39/39 passed |
| Test execution time | 21.54 seconds |
| Streamlit dashboard startup | Passed |
| Manual dashboard verification | 7/7 pages passed |

Dependencies were installed using requirements-dev.txt,
which includes the runtime requirements.

The original development environment remained unchanged.

These results confirm successful installation, automated
testing, and dashboard execution in an independent
Windows environment.

Full model retraining in the clean environment and
cross-platform compatibility remain unverified.

---

## 14. Validation Traceability

| Validation Objective | Verification Method |
|---|---|
| Dataset structure | Automated dataset tests |
| Required schema | Automated column checks |
| KPI boundaries | Automated range checks |
| Label consistency | Automated label checks |
| Mathematical feature correctness | Independent numerical calculations |
| Historical feature construction | Rolling mean and deviation tests |
| Future information isolation | Future data modification test |
| Cross-cell isolation | Cell modification test |
| Target independence | Label modification test |
| Chronological separation | Independent and production split tests |
| Training-only preprocessing | Scaler statistics tests |
| Test data independence | Test feature modification test |
| Threshold optimization | Controlled reference example |
| Analytical reproducibility | End-to-end execution and regression comparison |
| Floating-point equivalence | Tolerance-based DataFrame comparison |
| Visualization consistency | File hash and pixel-level comparison |
| Dashboard functionality | Manual execution and inspection |

---

## 15. Validation Limitations

The current validation framework provides evidence
of software correctness and experimental consistency
within the tested configuration.

The following limitations remain:

- Tests primarily use the default synthetic dataset
  configuration and random seed.
- Source code coverage has not been measured.
- Not every mathematical transformation is independently
  tested for every KPI and observation.
- Invalid input handling and extreme edge cases are
  not comprehensively tested.
- Threshold optimization is tested using a simple
  separable reference example.
- Model robustness across multiple independent simulation
  seeds has not been established.
- The same simulated cells appear across chronological
  training, validation, and test partitions.
- Temporal separation does not guarantee complete
  statistical independence between partitions.
- Real-world network measurements have not been used
  for external validation.
- Exact graphical reproducibility is not guaranteed.
- Dashboard verification is manual.
- Clean-environment verification was completed on Windows.
- Linux and macOS compatibility remains unverified.
- Full model retraining in the clean environment remains unverified.
- Continuous integration has not yet been established
  as part of the recorded validation process.

Passing the automated test suite does not establish
the absence of all software defects or all potential
data leakage mechanisms.

The framework is not a certification of production
readiness.

---

## 16. Validation Summary

| Validation Category | Status |
|---|---|
| Automated software tests | 39/39 passed |
| Dataset integrity | Passed |
| Mathematical feature verification | Passed for tested calculations |
| Temporal leakage safeguards | Passed for tested scenarios |
| Model utility verification | Passed |
| Advanced end-to-end execution | Passed |
| Numerical regression verification | Passed |
| Exact artifact reproducibility | 34/36 identical |
| Root cause numerical equivalence | Passed |
| Exact SHAP image reproducibility | Minor differences |
| Manual dashboard verification | Passed |
| Dependency consistency | Passed |
| Clean-environment verification | Passed on Windows |
| Real-world network validation | Not performed |
| Code coverage measurement | Not performed |

---

## 17. Conclusion

The project implements a structured validation framework
covering synthetic dataset integrity, telecommunications
feature calculations, temporal information isolation,
machine learning preprocessing, threshold optimization,
and analytical reproducibility.

The recorded verification demonstrates that all 39
automated tests pass and that the advanced analytical
pipeline executes successfully in the tested environment.

The main analytical results remain reproducible following
refactoring and repeated execution, subject to minor
floating-point and visualization differences.

These results provide a foundation for further development,
independent experimental validation, continuous integration,
and eventual evaluation using operational network data.

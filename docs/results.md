
# Results and Performance Analysis

## 1. Overview

This document presents the experimental results of the advanced V2
network performance analytics pipeline.

The evaluation focuses on:

- LTE and 5G NR network performance
- Binary anomaly detection
- Static versus temporal feature comparison
- Anomaly-specific detection performance
- Multi-class root cause classification
- Hyperparameter optimization
- Explainable artificial intelligence

All results are based on synthetic network measurements and should
not be interpreted as validated performance on operational networks.

---

## 2. Experimental Dataset

| Parameter | Value |
|---|---:|
| Total observations | 20,000 |
| LTE observations | 10,000 |
| 5G NR observations | 10,000 |
| Network cells | 20 |
| Raw dataset columns | 12 |
| Processed dataset columns | 40 |
| Processed observations | 19,800 |
| Static model features | 10 |
| Temporal model features | 34 |
| Historical window | 10 samples |
| Sampling interval | 1 second |
| Random seed | 42 |

### 2.1 Anomaly Distribution

| Network Condition | Observations | Percentage |
|---|---:|---:|
| Normal | 17,825 | 89.13% |
| Congestion | 982 | 4.91% |
| Interference | 826 | 4.13% |
| Coverage Loss | 367 | 1.84% |
| Total | 20,000 | 100% |

Percentages are rounded independently.

The dataset is imbalanced, with normal network conditions representing
the majority of observations. Consequently, accuracy alone is
insufficient for evaluating anomaly detection performance.

### 2.2 Chronological Evaluation Split

| Dataset | Observations |
|---|---:|
| Training | 9,900 |
| Validation | 3,760 |
| Testing | 5,740 |
| Excluded boundary observations | 400 |

A temporal separation of 10 seconds is applied at both split boundaries
to reduce overlap between historical feature windows.

Feature scaling is fitted exclusively on training observations.
Model selection and binary decision threshold optimization are
performed using validation observations.

The test dataset is reserved for final evaluation and subsequent
model interpretation.

---

## 3. Network Performance Overview

The synthetic network measurements provide a controlled environment
for analyzing relationships between radio signal quality, network
load, throughput, and latency.

### 3.1 Overall Network Indicators

| KPI | Mean Value |
|---|---:|
| SINR | 9.48 dB |
| Downlink Throughput | 70.46 Mbps |
| Latency | 44.42 ms |

### 3.2 LTE versus 5G NR

| KPI | LTE | 5G NR |
|---|---:|---:|
| Configured Bandwidth | 20 MHz | 100 MHz |
| Mean Downlink Throughput | 21.78 Mbps | 119.14 Mbps |
| Mean Latency | 51.81 ms | 37.03 ms |
| Mean Spectral Efficiency | 1.09 bit/s/Hz | 1.19 bit/s/Hz |
| Anomaly Rate | 10.53% | 11.22% |

The higher simulated throughput of 5G NR is strongly influenced
by its larger configured bandwidth.

The lower simulated latency is partly attributable to the
technology-specific baseline latency used by the dataset generator.

These differences reflect the assumptions of the simulation
rather than independently measured technology performance.

---

## 4. Binary Anomaly Detection

Three machine learning algorithms are evaluated using both static
and temporal feature sets:

- Isolation Forest
- Local Outlier Factor
- Random Forest

The unsupervised estimators are fitted without training labels.
However, their decision thresholds are calibrated using labeled
validation observations.

### 4.1 Complete Model Comparison

| Features | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Static | Isolation Forest | 0.8918 | 0.5535 | 0.5575 | 0.5555 | 0.8491 |
| Static | Local Outlier Factor | 0.8666 | 0.4384 | 0.3578 | 0.3940 | 0.7242 |
| Static | Random Forest | 0.9389 | 0.8189 | 0.6365 | 0.7162 | 0.9067 |
| Temporal | Isolation Forest | 0.8655 | 0.4579 | 0.5934 | 0.5169 | 0.8675 |
| Temporal | Local Outlier Factor | 0.8535 | 0.3986 | 0.4095 | 0.4040 | 0.7493 |
| Temporal | Random Forest | 0.9634 | 0.8542 | 0.8420 | 0.8480 | 0.9641 |

Temporal Random Forest achieves the highest F1-score and ROC-AUC
among the evaluated configurations.

### 4.2 Best Binary Detection Model

| Metric | Value |
|---|---:|
| Model | Temporal Random Forest |
| Number of Features | 34 |
| Accuracy | 96.34% |
| Precision | 85.42% |
| Recall | 84.20% |
| F1-Score | 84.80% |
| ROC-AUC | 0.9641 |
| Decision Threshold | 0.4000 |
| Test Observations | 5,740 |

### 4.3 Confusion Matrix

| Actual / Predicted | Normal | Anomaly |
|---|---:|---:|
| Normal | 4,944 | 100 |
| Anomaly | 110 | 586 |

The model correctly identifies 586 out of 696 anomalous
test observations.

The false-positive rate is approximately 1.98%.

Although overall accuracy is high, 110 anomalous observations
remain undetected.

---

## 5. Static versus Temporal Feature Analysis

### 5.1 F1-Score Comparison

| Model | Static F1 | Temporal F1 | Change (Percentage Points) |
|---|---:|---:|---:|
| Isolation Forest | 55.55% | 51.69% | -3.86 |
| Local Outlier Factor | 39.40% | 40.40% | +1.00 |
| Random Forest | 71.62% | 84.80% | +13.18 |

![Static versus Temporal Feature Comparison](../results/temporal_feature_comparison.png)

Temporal features substantially improve supervised Random Forest
performance, but their effect is model-dependent.

Isolation Forest achieves a higher ROC-AUC with temporal features,
while its F1-score decreases at the selected operating threshold.

Local Outlier Factor demonstrates a modest F1-score improvement.

These results indicate that additional temporal information does
not automatically improve every anomaly detection algorithm.

### 5.2 Random Forest Performance Improvement

| Metric | Static | Temporal | Change (Percentage Points) |
|---|---:|---:|---:|
| Accuracy | 93.89% | 96.34% | +2.46 |
| Precision | 81.89% | 85.42% | +3.54 |
| Recall | 63.65% | 84.20% | +20.55 |
| F1-Score | 71.62% | 84.80% | +13.18 |
| ROC-AUC | 90.67% | 96.41% | +5.74 |

Changes are calculated using unrounded metric values.

The largest improvement is observed in recall, indicating that
temporal information enables the model to identify a substantially
larger proportion of anomalous observations.

---

## 6. Anomaly-Specific Detection Performance

### 6.1 Random Forest Detection Rates

| Network Condition | Static | Temporal |
|---|---:|---:|
| Congestion | 83.73% | 98.64% |
| Interference | 61.25% | 81.55% |
| Coverage Loss | 23.08% | 56.92% |
| Normal (False-Positive Rate) | 1.94% | 1.98% |

Temporal features improve detection across all three anomaly types,
while the false-positive rate remains nearly unchanged.

### 6.2 Coverage Loss Detection

| Model | Static | Temporal |
|---|---:|---:|
| Isolation Forest | 39.23% | 51.54% |
| Local Outlier Factor | 62.31% | 62.31% |
| Random Forest | 23.08% | 56.92% |

![Coverage Loss Detection Comparison](../results/coverage_loss_comparison.png)

Coverage loss is particularly challenging for the supervised
binary classifier.

The Random Forest coverage loss detection rate increases by
approximately 33.85 percentage points after introducing
temporal features.

Local Outlier Factor achieves the highest coverage loss detection
rate among the evaluated configurations, despite its lower
overall F1-score.

This illustrates the importance of anomaly-specific evaluation
when selecting models for network monitoring applications.

---

## 7. Root Cause Classification

A separate multi-class Random Forest classifier is developed
to distinguish between four network conditions:

- Normal
- Congestion
- Interference
- Coverage Loss

The classifier operates directly on the 34-feature representation.
It is not a second-stage classifier restricted to anomalies
identified by the binary detector.

### 7.1 Hyperparameter Optimization

A total of 18 configurations are evaluated.

| Hyperparameter | Candidate Values |
|---|---|
| Number of Trees | 200, 300 |
| Maximum Depth | 10, 20, None |
| Minimum Samples per Leaf | 1, 3, 5 |
| Class Weight | Balanced |
| Selection Metric | Validation Macro F1 |

### 7.2 Selected Configuration

| Parameter | Value |
|---|---:|
| Number of Trees | 300 |
| Maximum Depth | None |
| Minimum Samples per Leaf | 3 |
| Best Validation Macro F1 | 0.7830 |

The selected model is retained after training and validation
without refitting on the test dataset.

### 7.3 Final Test Performance

| Metric | Value |
|---|---:|
| Accuracy | 96.25% |
| Balanced Accuracy | 84.61% |
| Macro Precision | 86.61% |
| Macro Recall | 84.61% |
| Macro F1 | 85.46% |
| Weighted F1 | 96.19% |

Macro F1 provides a more balanced assessment of performance
across the four classes than overall accuracy alone.

### 7.4 Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9776 | 0.9798 | 0.9787 | 5,044 |
| Congestion | 0.9119 | 0.9831 | 0.9462 | 295 |
| Interference | 0.8157 | 0.7675 | 0.7909 | 271 |
| Coverage Loss | 0.7589 | 0.6538 | 0.7025 | 130 |

![Root Cause Classification Performance](../results/root_cause_class_performance.png)

### 7.5 Confusion Matrix

![Root Cause Confusion Matrix](../results/root_cause_confusion_matrix.png)

![Normalized Root Cause Confusion Matrix](../results/root_cause_normalized_confusion_matrix.png)

The classifier demonstrates strong congestion identification,
with 290 out of 295 congestion observations correctly classified.

Coverage loss remains the most challenging class, with
85 out of 130 observations correctly classified.

In this test dataset, incorrectly classified anomaly observations
are assigned to the normal class rather than to another anomaly type.

This suggests that distinguishing abnormal conditions from normal
network variability is a primary challenge for the evaluated model.

### 7.6 Root Cause Feature Importance

![Root Cause Feature Importance](../results/root_cause_feature_importance.png)

Network load, historical RSRP variability, capacity utilization,
and RSRP deviation are among the most influential features
according to the classifier's impurity-based importance.

---

## 8. Explainable Artificial Intelligence

Explainability analysis is performed on the temporal binary
Random Forest anomaly detection model.

Three complementary interpretation methods are used:

1. Impurity-based Random Forest feature importance
2. Permutation importance
3. SHAP global and local explanations

### 8.1 Random Forest Feature Importance

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | latency_excess | 0.100595 |
| 2 | spectral_efficiency | 0.081488 |
| 3 | latency_ms | 0.071694 |
| 4 | network_load | 0.049429 |
| 5 | rsrp_dbm_rolling_mean | 0.048384 |

![Random Forest Feature Importance](../results/feature_importance.png)

Impurity-based importance measures how much individual features
contribute to impurity reduction across the fitted decision trees.

Latency-related and efficiency-related features demonstrate
high importance under this interpretation method.

### 8.2 Permutation Importance

Permutation importance is calculated on the test dataset using
five repetitions and the validation-selected decision threshold.

The evaluation metric is binary F1-score.

| Rank | Feature | Mean F1 Decrease | Standard Deviation |
|---:|---|---:|---:|
| 1 | rsrp_dbm_rolling_mean | 0.052759 | 0.003960 |
| 2 | network_load_change | 0.032896 | 0.002663 |
| 3 | rsrp_dbm | 0.029504 | 0.003098 |
| 4 | rsrp_dbm_deviation | 0.027612 | 0.003682 |
| 5 | rsrp_dbm_rolling_std | 0.012156 | 0.003586 |

![Permutation Importance](../results/permutation_importance.png)

Historical RSRP behavior and changes in network load demonstrate
substantial predictive relevance under the permutation-based
evaluation.

Some features exhibit negative permutation importance.

Negative values indicate that shuffling the corresponding feature
improved the measured F1-score in this experiment.

Possible explanations include feature redundancy, correlated
predictors, model interactions, sampling variability, and
threshold-dependent effects.

Negative importance does not independently establish that a
feature should be removed.

### 8.3 SHAP Global Explanation

SHAP values are calculated using TreeExplainer on a reproducible
random sample of 500 test observations.

The analysis focuses on the anomaly class.

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | latency_excess | 0.061866 |
| 2 | spectral_efficiency | 0.046248 |
| 3 | network_load | 0.040197 |
| 4 | latency_ms | 0.037483 |
| 5 | latency_ms_rolling_mean | 0.029181 |

![SHAP Global Explanation](../results/shap_summary.png)

The SHAP analysis highlights both instantaneous network
conditions and historical network behavior.

Original, unscaled feature values are displayed to improve
engineering interpretability.

### 8.4 SHAP Local Explanation

![SHAP Local Explanation](../results/shap_waterfall.png)

The selected observation corresponds to a correctly detected
congestion event with a model-estimated anomaly probability
of 1.0.

The observation is selected as the highest-scoring true positive
in the test dataset.

The waterfall visualization illustrates how individual feature
contributions move the model output away from its baseline
toward the final anomaly prediction.

This example is illustrative and should not be interpreted
as representative of all anomaly predictions.

A model-estimated probability of 1.0 does not establish
absolute certainty or probability calibration.

### 8.5 Comparison of Explainability Methods

| Method | Highest-Ranked Feature |
|---|---|
| Random Forest Importance | latency_excess |
| Permutation Importance | rsrp_dbm_rolling_mean |
| SHAP | latency_excess |

The methods provide different perspectives on model behavior.

Impurity-based importance measures contributions to tree splits.

Permutation importance measures changes in predictive performance
after individual features are shuffled.

SHAP estimates feature contributions to model outputs.

Differences between their rankings are expected, particularly
when network KPIs and engineered features are correlated.

None of these methods independently establishes physical causality.

---

## 9. Engineering Interpretation

### 9.1 Congestion

Congestion is associated with elevated network load, reduced
available capacity, and increased latency.

Temporal network load features help characterize changes
relative to historical network behavior.

Congestion achieves the highest anomaly-specific detection
rate in the temporal Random Forest model.

### 9.2 Interference

Interference affects SINR and RSRQ, with downstream effects
on achievable throughput and latency.

Historical signal-quality statistics provide additional
information beyond instantaneous measurements.

The temporal Random Forest interference detection rate
increases from 61.25% to 81.55%.

### 9.3 Coverage Loss

Coverage loss is associated with reductions in received
signal power.

A single low RSRP measurement may be difficult to distinguish
from the normal operating conditions of a weak-coverage cell.

Historical RSRP statistics and deviations help characterize
changes relative to cell-specific behavior.

The improvement in coverage loss detection is consistent
with the usefulness of this temporal context.

However, coverage loss remains difficult to identify reliably.

### 9.4 Operational Considerations

The experimental results suggest several potential priorities
for future network monitoring research:

- Improving detection of coverage-related anomalies
- Evaluating event-level detection rather than individual samples
- Measuring detection delay
- Reducing false alarms
- Assessing performance on previously unseen network cells
- Validating the approach using operational network measurements

These are proposed research directions rather than demonstrated
production capabilities.

---

## 10. Reproducibility and Validation

The advanced analytical pipeline has been executed end to end.

Validation includes:

- Reproducible synthetic dataset generation
- Deterministic feature engineering
- Chronological dataset splitting
- Training-only feature scaling
- Validation-based model selection
- Validation-based threshold optimization
- Regression comparison of generated outputs
- 39 passing automated tests

The regenerated dataset and most analytical output files
were byte-for-byte identical to the reference outputs.

Root cause prediction outputs were numerically equivalent,
with minor floating-point representation differences.

The SHAP summary visualization exhibited minor pixel-level
differences while the corresponding numerical SHAP importance
results remained identical.

Exact image-level reproducibility is therefore not claimed
for every visualization.

---

## 11. Key Findings

1. Temporal Random Forest achieves an anomaly detection
   F1-score of 0.8480 and ROC-AUC of 0.9641.

2. Temporal feature engineering improves Random Forest
   F1-score by approximately 13.18 percentage points.

3. Random Forest recall increases from 63.65% to 84.20%.

4. Coverage loss detection improves substantially with
   temporal Random Forest features but remains challenging.

5. Multi-class root cause classification achieves 96.25%
   accuracy and 85.46% macro F1.

6. Explainability analysis identifies latency, network load,
   spectral efficiency, and historical RSRP behavior as
   influential model inputs.

7. Temporal feature effectiveness depends on the selected
   machine learning algorithm.

8. The results demonstrate the feasibility of the proposed
   analytical approach within a controlled synthetic environment.

---

## 12. Result Files

The complete numerical results are available in the
[results directory](../results/).

### Binary Anomaly Detection

- [Model Comparison](../results/temporal_model_comparison.csv)
- [Anomaly Detection Rates](../results/temporal_detection_rates.csv)
- [Temporal Random Forest Predictions](../results/temporal_anomaly_predictions.csv)

### Root Cause Classification

- [Classification Metrics](../results/root_cause_metrics.csv)
- [Classification Report](../results/root_cause_classification_report.csv)
- [Hyperparameter Optimization](../results/root_cause_optimization.csv)
- [Root Cause Predictions](../results/root_cause_predictions.csv)
- [Root Cause Feature Importance](../results/root_cause_feature_importance.csv)

### Explainable AI

- [Random Forest Feature Importance](../results/feature_importance.csv)
- [Permutation Importance](../results/permutation_importance.csv)
- [SHAP Feature Importance](../results/shap_importance.csv)

---

## 13. Conclusion

The experimental results demonstrate that combining
telecommunications-domain knowledge with temporal feature
engineering and machine learning can improve anomaly detection
and network condition classification within the proposed
synthetic environment.

The integration of model comparison, root cause classification,
explainability, and interactive visualization provides a
foundation for further network performance analytics research.

Additional validation using real network measurements,
unseen network cells, and more diverse operating conditions
is required before operational deployment.

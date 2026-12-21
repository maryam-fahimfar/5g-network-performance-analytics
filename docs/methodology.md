# Research and Experimental Methodology

## 1. Research Overview

The 5G Network Performance Analytics project investigates the application of telecommunications domain knowledge, temporal feature engineering, machine learning, and explainable artificial intelligence to LTE and 5G NR network performance analysis.

The project implements an experimental framework for detecting abnormal network behavior, classifying simulated network fault categories, and interpreting machine learning predictions.

The primary methodology focuses on the advanced V2 dataset and its associated analytical pipeline.

## 2. Research Objectives

The main objectives are:

- Analyze LTE and 5G NR network performance indicators.
- Investigate the contribution of temporal information to anomaly detection.
- Compare supervised and unsupervised anomaly detection algorithms.
- Evaluate detection performance across different anomaly categories.
- Classify underlying simulated network fault categories.
- Identify influential network performance indicators using explainable AI.
- Establish a reproducible and leakage-aware experimental workflow.

### 2.1 Research Questions

**RQ1:** How does temporal feature engineering affect network anomaly detection performance compared with static features?

**RQ2:** How do supervised and unsupervised anomaly detection algorithms perform under identical experimental conditions?

**RQ3:** Does temporal information improve the detection of congestion, interference, and coverage loss events?

**RQ4:** Can a multi-class machine learning model distinguish different simulated network fault categories?

**RQ5:** Which physical and temporal network features contribute most strongly to anomaly detection predictions?

## 3. Experimental Workflow

The advanced analytical workflow consists of the following stages:

1. Synthetic network dataset generation.
2. Physical feature engineering.
3. Cell-specific temporal feature engineering.
4. Chronological dataset partitioning.
5. Training-only feature scaling.
6. Machine learning model training.
7. Validation-based threshold or hyperparameter optimization.
8. Test-set performance evaluation.
9. Global and local model interpretation.
10. Interactive visualization and result reporting.

The system architecture is documented in [System Architecture](architecture.md).

## 4. Dataset and Simulation Design

The advanced dataset contains 20,000 synthetic cell-level observations representing LTE and 5G NR networks.

| Parameter | Configuration |
|---|---|
| Number of cells | 20 |
| LTE cells | 10 |
| 5G NR cells | 10 |
| LTE bandwidth | 20 MHz |
| 5G NR bandwidth | 100 MHz |
| Sampling interval | 1 second |
| Random seed | 42 |
| Raw dataset columns | 12 |
| Processed dataset columns | 40 |
| Processed observations | 19,800 |

The simulation incorporates correlated shadowing, time-dependent network load, radio quality variations, throughput, latency, and non-overlapping anomaly events.

Three anomaly categories are simulated:

- Congestion
- Interference
- Coverage loss

The complete dataset schema, generation equations, and feature definitions are provided in [Data Dictionary](data_dictionary.md).

## 5. Feature Engineering

### 5.1 Physical Feature Engineering

Telecommunications domain knowledge is incorporated through four engineered features:

| Feature | Engineering Interpretation |
|---|---|
| Spectral efficiency | Achieved throughput relative to bandwidth |
| Theoretical capacity | Shannon-inspired capacity reference |
| Capacity utilization | Achieved throughput relative to theoretical capacity |
| Latency excess | Deviation from technology-specific reference latency |

The theoretical capacity is used as an intermediate quantity for calculating capacity utilization and is not directly included in the model inputs.

### 5.2 Temporal Feature Engineering

Temporal features are calculated independently for each cell using six network performance indicators:

- RSRP
- RSRQ
- SINR
- Network load
- Downlink throughput
- Latency

Four transformations are applied to each metric:

- Change relative to the previous observation.
- Historical rolling mean.
- Historical rolling standard deviation.
- Deviation from the historical rolling mean.

The historical window contains ten previous observations and excludes the current observation.

This produces 24 additional temporal features.

### 5.3 Static and Temporal Feature Sets

| Feature Category | Static | Temporal |
|---|---:|---:|
| Original numerical network features | 7 | 7 |
| Selected physical engineered features | 3 | 3 |
| Temporal engineered features | 0 | 24 |
| Total model inputs | 10 | 34 |

Both feature sets are evaluated using the same processed observations and chronological partitions.

Consequently, differences in performance are associated with the feature representations and their interaction with the learning algorithms, rather than differences in the evaluated observations.

## 6. Chronological Experimental Design

Random observation-level splitting is avoided because adjacent network measurements are temporally correlated.

The processed dataset is partitioned according to unique timestamps.

| Partition | Observations | Purpose |
|---|---:|---|
| Training | 9,900 | Model fitting and preprocessing |
| Validation | 3,760 | Threshold and hyperparameter selection |
| Testing | 5,740 | Final performance evaluation |
| Excluded temporal gaps | 400 | Separation between partitions |
| Total | 19,800 | Processed dataset |

The nominal training boundary is defined at 50% of the unique processed timestamps.

The nominal validation end boundary is defined at 70%.

A temporal gap of ten seconds is introduced after each boundary.

These gaps reduce direct overlap between historical feature windows and observations belonging to the preceding partitions.

Historical features may use measurements from the excluded gap periods, representing information that would already be available at prediction time.

The experimental design evaluates future observations from the same simulated cell population rather than generalization to unseen cells.

## 7. Data Preprocessing

Feature scaling is performed using `StandardScaler`.

For feature x:

`z = (x - μ_train) / σ_train`

Where:

- `μ_train` is the training feature mean.
- `σ_train` is the training feature standard deviation.

The scaler is fitted exclusively on training observations.

Validation and test observations are transformed using the same fitted scaler.

Separate scalers are fitted for the static and temporal feature sets.

Feature scaling is particularly relevant to distance-based algorithms such as Local Outlier Factor.

Random Forest and Isolation Forest generally do not require standardization in the same way, but the project applies a consistent preprocessing interface across the compared models.

## 8. Binary Anomaly Detection

The binary anomaly detection task distinguishes normal network observations from anomalous observations.

| Target Value | Interpretation |
|---:|---|
| 0 | Normal |
| 1 | Anomalous |

Three machine learning algorithms are evaluated.

### 8.1 Isolation Forest

Isolation Forest is an unsupervised anomaly detection algorithm based on random partitioning.

Observations that can be isolated using relatively short paths in random trees are considered more anomalous.

The algorithm is suitable for investigating unusual combinations of network performance indicators without requiring anomaly labels during model fitting.

Configuration:

| Parameter | Value |
|---|---|
| `n_estimators` | 300 |
| `max_samples` | 256 |
| `contamination` | auto |
| `random_state` | 42 |
| `n_jobs` | -1 |

The model is fitted using all training observations without supplying target labels.

The anomaly score is defined as:

`anomaly_score = -model.score_samples(X)`

Higher values indicate more anomalous observations.

The final classification threshold is selected independently using labeled validation observations.

### 8.2 Local Outlier Factor

Local Outlier Factor (LOF) is a density-based anomaly detection algorithm.

It evaluates the local density of an observation relative to the densities of its nearest neighbors.

Observations with substantially lower local density than their neighbors may represent anomalies.

LOF is included to investigate whether abnormal network conditions can be identified through local relationships in the feature space.

Configuration:

| Parameter | Value |
|---|---|
| `n_neighbors` | 20 |
| `novelty` | True |
| `n_jobs` | -1 |

Novelty detection mode enables scoring observations that were not used during model fitting.

The model is fitted using all training observations without supplying target labels.

The anomaly score is defined as:

`anomaly_score = -model.score_samples(X)`

Higher values indicate more anomalous observations.

### 8.3 Random Forest

Random Forest is a supervised ensemble learning algorithm that combines multiple decision trees.

Individual trees learn nonlinear decision boundaries and interactions between network performance indicators.

The ensemble combines tree-level predictions to produce class probability estimates.

Random Forest is selected because it can model nonlinear relationships, accommodate heterogeneous numerical features, and provide feature importance information.

Configuration:

| Parameter | Value |
|---|---|
| `n_estimators` | 300 |
| `class_weight` | balanced |
| `random_state` | 42 |
| `n_jobs` | -1 |

The model is fitted using training features and binary anomaly labels.

The anomaly score is obtained from the estimated probability of the positive class:

`anomaly_score = model.predict_proba(X)[:, 1]`

Balanced class weighting compensates for the unequal representation of normal and anomalous observations during model training.

The resulting probability estimates are not explicitly calibrated.

### 8.4 Supervised and Unsupervised Learning Distinction

| Algorithm | Model Fitting | Threshold Selection |
|---|---|---|
| Isolation Forest | Unsupervised | Labeled validation data |
| Local Outlier Factor | Unsupervised | Labeled validation data |
| Random Forest | Supervised | Labeled validation data |

Although Isolation Forest and LOF are trained without labels, the complete binary classification workflow uses supervised threshold selection.

Therefore, the unsupervised experiments should be interpreted as unsupervised model fitting with label-informed decision threshold calibration, rather than fully label-free anomaly detection.

The unsupervised models are trained on the complete training partition, which includes both normal and anomalous observations.

## 9. Decision Threshold Optimization

A separate decision threshold is optimized for each algorithm and feature set.

The optimization procedure is implemented in `src/model_utils.py`.

### 9.1 Candidate Threshold Generation

Candidate thresholds are generated from the validation anomaly score distribution.

The procedure evaluates 200 evenly spaced quantile levels between the first and ninety-ninth percentiles.

`quantile_levels = linspace(0.01, 0.99, 200)`

Repeated score values may produce duplicate candidate thresholds.

### 9.2 Binary Decision Rule

For an observation with anomaly score s and threshold τ:

- Predict anomaly when `s >= τ`.
- Predict normal otherwise.

### 9.3 Optimization Objective

The selected threshold maximizes the binary F1-score on validation observations.

`τ_best = argmax F1_validation(τ)`

F1-score is selected because the dataset is imbalanced and both missed anomalies and false alarms are relevant.

The selected threshold is subsequently applied to test observations without further optimization.

The threshold values of different algorithms are not directly comparable because their anomaly scores have different numerical interpretations.

## 10. Static versus Temporal Model Comparison

The main binary anomaly detection experiment evaluates six configurations.

| Experiment | Feature Set | Algorithm |
|---|---|---|
| E1 | Static | Isolation Forest |
| E2 | Static | Local Outlier Factor |
| E3 | Static | Random Forest |
| E4 | Temporal | Isolation Forest |
| E5 | Temporal | Local Outlier Factor |
| E6 | Temporal | Random Forest |

All experiments use:

- The same advanced dataset.
- The same processed observations.
- Identical chronological partitions.
- Training-only feature scaling.
- Validation-based threshold selection.
- Identical evaluation metrics.

Algorithm configurations are held constant between the static and temporal experiments for each model.

This design supports a controlled comparison of the two feature representations under the selected model configurations.

It does not constitute an exhaustive hyperparameter comparison between algorithms.

### 10.1 Anomaly-Type Detection Analysis

Binary detection performance is additionally evaluated separately for:

- Congestion
- Interference
- Coverage loss
- Normal observations

For anomaly category c:

`Detection Rate(c) = Number of observations of c predicted as anomalous / Total observations of c`

For actual anomaly categories, this measures the proportion successfully detected as anomalous.

For the normal category, the same calculation represents the false positive rate.

The binary model is not required to identify the specific anomaly category in this experiment.

### 10.2 Experimental Outputs

The temporal comparison produces:

- `temporal_model_comparison.csv`
- `temporal_detection_rates.csv`
- `temporal_anomaly_predictions.csv`
- `temporal_feature_comparison.png`
- `coverage_loss_comparison.png`

Detailed observation-level binary predictions are retained for the temporal Random Forest model.

## 11. Multi-Class Root Cause Classification

The second machine learning task identifies the simulated network condition associated with each observation.

The classification problem contains four classes:

| Class | Network Condition |
|---|---|
| `normal` | Normal operation |
| `congestion` | Elevated network load |
| `interference` | Increased interference |
| `coverage_loss` | Reduced received signal strength |

The model uses all 34 temporal input features.

A supervised Random Forest classifier is trained using the multi-class ground-truth labels.

This model operates independently of the binary anomaly detector. It directly classifies all evaluated observations into one of the four categories.

The implementation does not require an observation to be detected as anomalous by the binary model before multi-class classification.

### 11.1 Class Imbalance

The training dataset has the following class distribution:

| Class | Training Observations |
|---|---:|
| Normal | 8,873 |
| Congestion | 507 |
| Interference | 379 |
| Coverage loss | 141 |
| Total | 9,900 |

Balanced class weighting is applied during model training.

For class c, the balanced weighting strategy is:

`weight(c) = N / (K × N_c)`

Where:

- N is the total number of training observations.
- K is the number of classes.
- N_c is the number of training observations belonging to class c.

### 11.2 Hyperparameter Optimization

An explicit grid search evaluates 18 parameter combinations.

| Hyperparameter | Candidate Values |
|---|---|
| `n_estimators` | 200, 300 |
| `max_depth` | 10, 20, None |
| `min_samples_leaf` | 1, 3, 5 |

Number of combinations:

`2 × 3 × 3 = 18`

Fixed parameters:

- `class_weight="balanced"`
- `random_state=42`
- `n_jobs=-1`

Each candidate model is fitted on the training partition and evaluated on the validation partition.

### 11.3 Model Selection

The optimization objective is validation macro-averaged F1-score.

`Best Model = argmax Macro F1_validation`

Macro F1 assigns equal importance to all classes regardless of their frequency.

This is particularly relevant because coverage loss and interference are substantially less frequent than normal observations.

The selected model is retained as fitted on the training partition. It is not retrained on the combined training and validation datasets before test evaluation.

### 11.4 Final Classification

The selected model generates:

- Predicted network condition.
- Estimated probability for each class.
- Maximum predicted class probability.
- Classification metrics.
- Confusion matrices.
- Feature importance rankings.

The maximum predicted class probability is stored as prediction confidence.

This confidence value is a model-derived estimate and should not be interpreted as a calibrated probability of correctness.

The term root cause classification refers to identifying predefined simulated fault categories. It does not establish causal diagnosis in an operational telecommunications network.

## 12. Evaluation Metrics

### 12.1 Binary Confusion Matrix

| Term | Definition |
|---|---|
| TP | Anomaly correctly predicted as anomalous |
| TN | Normal observation correctly predicted as normal |
| FP | Normal observation incorrectly predicted as anomalous |
| FN | Anomaly incorrectly predicted as normal |

### 12.2 Accuracy

`Accuracy = (TP + TN) / (TP + TN + FP + FN)`

Accuracy measures the proportion of correct predictions.

Accuracy alone may be misleading when normal observations dominate the dataset.

### 12.3 Precision

`Precision = TP / (TP + FP)`

Precision measures the proportion of predicted anomalies that are actual anomalies.

High precision reduces unnecessary network alarms.

### 12.4 Recall

`Recall = TP / (TP + FN)`

Recall measures the proportion of actual anomalies successfully detected.

High recall reduces missed network incidents.

### 12.5 F1-Score

`F1 = 2 × Precision × Recall / (Precision + Recall)`

F1-score is the harmonic mean of precision and recall.

It is used as the primary binary threshold optimization criterion.

### 12.6 False Positive Rate

`FPR = FP / (FP + TN)`

The false positive rate measures the proportion of normal observations incorrectly identified as anomalous.

### 12.7 ROC-AUC

The Receiver Operating Characteristic curve describes the relationship between the true positive rate and false positive rate across decision thresholds.

ROC-AUC measures the area under this curve.

It evaluates anomaly score discrimination independently of the selected operating threshold.

A higher ROC-AUC indicates stronger ranking performance between normal and anomalous observations.

### 12.8 Multi-Class Macro Averaging

For K classes:

`Macro Precision = (1/K) × sum(Precision_c)`

`Macro Recall = (1/K) × sum(Recall_c)`

`Macro F1 = (1/K) × sum(F1_c)`

Each class receives equal weight.

Macro F1 is calculated by averaging individual class F1-scores rather than by calculating the harmonic mean of macro precision and macro recall.

### 12.9 Balanced Accuracy

For multi-class classification:

`Balanced Accuracy = (1/K) × sum(Recall_c)`

Balanced accuracy is equivalent to macro recall when all evaluated classes are represented.

It provides a performance measure that is less dominated by majority-class observations.

### 12.10 Weighted F1

`Weighted F1 = sum(N_c × F1_c) / N`

Weighted F1 accounts for the number of observations belonging to each class.

It reflects overall classification performance while assigning greater influence to more frequent classes.

### 12.11 Normalized Confusion Matrix

The normalized confusion matrix divides each row by the number of observations belonging to its actual class.

This enables comparison of class-specific classification behavior independently of class frequency.

## 13. Explainable Artificial Intelligence

The explainability pipeline focuses on the temporal binary Random Forest model.

The model is independently reconstructed using the same dataset, feature set, chronological split, scaling procedure, model configuration, and validation threshold optimization.

Model performance is verified before explanations are generated.

Three complementary interpretation methods are applied.

### 13.1 Mean Decrease in Impurity

Random Forest feature importance is obtained from:

`model.feature_importances_`

This method measures the normalized contribution of each feature to impurity reduction across the decision trees.

It provides a global description of feature usage during model construction.

Limitations include potential preference for features with many possible split points and the distribution of importance among correlated features.

### 13.2 Permutation Importance

Permutation importance measures the reduction in predictive performance when individual feature values are randomly permuted.

The importance of feature j is estimated as:

`Importance_j = Baseline F1 - Permuted F1_j`

The experiment uses the test partition and the validation-optimized binary decision threshold.

The threshold remains fixed during feature permutation.

Configuration:

| Parameter | Value |
|---|---|
| Evaluation dataset | Test partition |
| Scoring function | Binary F1 at fixed threshold |
| Number of repetitions | 5 |
| Random state | 42 |
| Parallel jobs | 1 |

The mean and standard deviation of the measured performance reductions are reported.

Permutation importance evaluates the dependence of predictive performance on individual features under the selected scoring function.

Correlated features may substitute for one another, reducing their individual measured importance.

Independent permutation may also produce combinations of physical and temporal features that are not realistic network observations.

### 13.3 SHAP Global Explanation

SHAP stands for SHapley Additive exPlanations.

SHAP assigns feature-level contributions to individual model predictions relative to an expected model output.

The implementation uses:

`shap.TreeExplainer(model)`

A random sample of 500 test observations is selected without replacement using seed 42.

SHAP values are calculated for the anomaly class.

The additive explanation can be expressed as:

`f(x) = φ_0 + sum(φ_j)`

Where:

- `f(x)` is the explained model output.
- `φ_0` is the expected model output.
- `φ_j` is the contribution of feature j.

Global feature importance is calculated as the mean absolute SHAP value across the sampled observations.

`Global Importance_j = mean(abs(SHAP_j))`

A beeswarm plot visualizes the magnitude and direction of feature contributions.

The fifteen most prominent display entries are shown, while the numerical importance table contains all model features.

The explanations are computed using scaled model inputs. Original feature values are restored as display metadata to improve engineering interpretability.

### 13.4 SHAP Local Explanation

A local SHAP waterfall plot explains an individual anomaly prediction.

The selected observation is the correctly detected anomaly with the highest predicted anomaly probability in the test partition.

The waterfall visualization illustrates how individual feature contributions move the model output away from its expected value toward the final prediction.

This example is intentionally selected for demonstration and does not represent a randomly selected or typical anomaly.

### 13.5 Interpretation Strategy

The three explanation methods address complementary questions.

| Method | Interpretation Question |
|---|---|
| Impurity-based importance | Which features contribute to decision-tree construction? |
| Permutation importance | Which features affect predictive performance when disrupted? |
| SHAP global explanation | Which features contribute most strongly to model outputs across sampled observations? |
| SHAP local explanation | How do individual features contribute to a particular prediction? |

Agreement between methods may strengthen the interpretation of model behavior.

Disagreement is possible because the methods measure different properties.

None of these methods independently establishes physical causality.

## 14. Data Leakage Prevention

The advanced analytical pipeline implements the following safeguards:

- Cell-specific temporal feature calculations.
- Chronological ordering of network observations.
- Historical rolling windows excluding the current observation.
- No use of future observations in feature engineering.
- Exclusion of ground-truth labels from model inputs.
- Chronological training, validation, and testing partitions.
- Temporal gaps between partitions.
- Training-only feature scaler fitting.
- Validation-only threshold optimization.
- Validation-only hyperparameter selection.
- Test evaluation without additional model fitting or threshold optimization.

Automated tests verify several of these properties, including temporal causality of engineered features, cell independence, partition separation, and preprocessing isolation.

These safeguards reduce identified leakage risks but do not constitute a formal proof that every possible source of leakage has been eliminated.

## 15. Reproducibility

The project supports reproducibility through:

- Fixed random seeds.
- Deterministic synthetic dataset generation.
- Explicit feature definitions.
- Shared model utilities.
- Documented model configurations.
- Chronological experimental partitions.
- Recorded software dependencies.
- Automated tests.
- Regression verification of generated outputs.

The default random seed is 42 for stochastic components where a seed is explicitly configured.

Exact binary equivalence of all generated artifacts is not guaranteed across executions, software versions, or hardware environments.

Minor floating-point differences and graphical layout variations may occur without changing the underlying analytical conclusions.

## 16. Experimental Scope and Limitations

The methodology evaluates machine learning performance under controlled synthetic network conditions.

The following limitations define the scope of the experiments:

- The dataset is not collected from an operational telecommunications network.
- The KPI relationships are embedded in simplified simulation equations.
- The experiments use one default synthetic dataset configuration.
- Training and test partitions contain observations from the same simulated cells.
- Anomaly categories are predefined and mutually exclusive within each cell at a given time.
- Evaluation is performed at the observation level rather than the complete incident level.
- The binary model configurations are fixed rather than exhaustively optimized.
- Unsupervised model thresholds require labeled validation observations.
- Model probability estimates are not explicitly calibrated.
- Feature importance and SHAP explanations do not establish causal relationships.
- Statistical confidence intervals and repeated independent experimental trials are not currently provided.
- Test-set explanations are descriptive analyses of the evaluated model and are not an independent external validation.

The reported performance should therefore be interpreted as experimental evidence within the defined simulation environment.

## 17. Historical Baseline Experiments

The V1 dataset and associated scripts are retained as historical development artifacts.

These experiments represent the initial stages of network analytics, anomaly detection, model comparison, and optimization.

The advanced V2 experiments introduce temporally correlated measurements, cell-specific feature engineering, chronological evaluation, multi-class classification, and explainable AI.

Because V1 and V2 use different datasets and evaluation configurations, their results should not be interpreted as directly comparable experimental benchmarks.

The controlled static-versus-temporal comparison described in this document is conducted entirely within V2.

## 18. Implementation Mapping

| Methodological Component | Implementation |
|---|---|
| Synthetic data generation | `src/generate_dataset.py` |
| Physical and temporal feature engineering | `src/feature_engineering.py` |
| Feature selection | `src/model_utils.py` |
| Chronological partitioning | `src/model_utils.py` |
| Feature scaling | `src/model_utils.py` |
| Threshold optimization | `src/model_utils.py` |
| Binary model comparison | `src/compare_temporal_models.py` |
| Multi-class classification | `src/classify_root_causes.py` |
| Explainable AI | `src/explain_model.py` |
| Interactive visualization | `app.py` |
| Automated verification | `tests/` |

## 19. Methodological References

1. Shannon, C. E. (1948). A Mathematical Theory of Communication. Bell System Technical Journal, 27, 379–423, 623–656.
2. Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32.
3. Liu, F. T., Ting, K. M., and Zhou, Z.-H. (2008). Isolation Forest. IEEE International Conference on Data Mining, 413–422.
4. Breunig, M. M., Kriegel, H.-P., Ng, R. T., and Sander, J. (2000). LOF: Identifying Density-Based Local Outliers. ACM SIGMOD International Conference on Management of Data, 93–104.
5. Lundberg, S. M., and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems, 30.
6. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
7. [SHAP Documentation](https://shap.readthedocs.io/)
8. [Pandas Documentation](https://pandas.pydata.org/docs/)
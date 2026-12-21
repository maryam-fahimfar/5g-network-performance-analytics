
# Limitations and Future Work

## 1. Overview

The 5G Network Performance Analytics project demonstrates
the integration of telecommunications engineering,
temporal feature engineering, machine learning,
explainable AI, and interactive network monitoring.

The current implementation provides a controlled
experimental framework rather than a production-ready
telecommunications monitoring system.

This document identifies the limitations of the current
implementation and potential directions for future
research and engineering development.

---

## 2. Dataset Limitations

### 2.1 Synthetic Network Measurements

The dataset is generated using a reproducible simulation
rather than collected from operational LTE or 5G NR
networks.

Although the simulation incorporates relationships
between radio signal quality, network load, throughput,
and latency, it cannot fully reproduce the complexity
of operational telecommunications environments.

Real networks may exhibit additional effects arising
from:

- User mobility
- Multipath propagation
- Weather and environmental conditions
- Hardware degradation
- Network configuration changes
- Traffic variability
- Scheduling mechanisms
- Handover procedures
- Inter-cell interference
- Measurement uncertainty

Consequently, the reported model performance cannot
be directly generalized to operational networks.

### 2.2 Simplified Network Configuration

The current simulation includes:

| Parameter | Current Configuration |
|---|---|
| Total observations | 20,000 |
| Network cells | 20 |
| LTE cells | 10 |
| 5G NR cells | 10 |
| LTE bandwidth | 20 MHz |
| 5G NR bandwidth | 100 MHz |
| Sampling interval | 1 second |
| Random seed | 42 |

Operational networks contain substantially more diverse
configurations, deployment scenarios, traffic patterns,
and radio environments.

Future experiments should include heterogeneous cell
configurations and a broader range of operating
conditions.

### 2.3 Simplified KPI Relationships

The simulated relationships between RSRP, RSRQ, SINR,
network load, throughput, and latency are defined
through simplified engineering equations.

The theoretical capacity feature uses a
Shannon-inspired reference rather than a detailed
LTE or 5G NR physical-layer throughput model.

The simulation does not explicitly model:

- Modulation and coding schemes
- Physical resource block allocation
- MIMO spatial multiplexing
- HARQ retransmissions
- Beamforming
- Carrier aggregation
- Detailed protocol overhead
- Radio resource scheduling

The generated KPI relationships should therefore
be interpreted as engineering approximations.

### 2.4 Technology Comparison

The simulated LTE and 5G NR performance differences
are influenced by predefined bandwidth and baseline
latency configurations.

Higher simulated 5G NR throughput and lower latency
do not independently establish the performance
advantage of real 5G NR deployments.

A more comprehensive technology comparison would
require controlled network configurations and
operational measurements.

---

## 3. Anomaly Simulation Limitations

### 3.1 Restricted Anomaly Categories

The current implementation models three anomaly types:

- Congestion
- Interference
- Coverage loss

Operational networks may experience additional
fault categories.

| Potential Anomaly | Possible Indicators |
|---|---|
| Hardware failure | Persistent KPI degradation |
| Backhaul congestion | Increased latency and reduced throughput |
| Handover failure | Connection interruption and mobility-related degradation |
| Cell outage | Loss of connectivity or unavailable measurements |
| Configuration error | Unexpected changes in network performance |
| Synchronization failure | Radio quality and connectivity degradation |
| Transport network failure | Packet loss, latency, and service interruption |

These categories are potential extensions and are
not currently implemented.

### 3.2 Non-Overlapping Anomaly Events

The simulation generates non-overlapping anomaly
events within individual cells.

In operational networks, multiple faults may occur
simultaneously.

For example, interference and congestion may jointly
degrade throughput and latency.

Future implementations should investigate overlapping
events and multi-label fault classification.

### 3.3 Anomaly Severity and Duration

Anomaly events are generated using predefined
duration and severity distributions.

These distributions do not necessarily represent
the frequency, duration, or severity of incidents
in operational networks.

Future simulation scenarios should incorporate:

- Short transient disturbances
- Long-duration failures
- Gradual performance degradation
- Intermittent faults
- Recurring anomalies
- Multiple severity levels

### 3.4 Ground-Truth Availability

Synthetic anomaly labels are known because the
underlying events are generated programmatically.

In operational networks, accurate fault labels
may be incomplete, delayed, inconsistent, or
unavailable.

Future research should investigate learning
strategies that require fewer labeled observations.

---

## 4. Temporal Feature Engineering Limitations

### 4.1 Fixed Historical Window

The current implementation uses a historical
window of ten observations.

With one-second sampling, this corresponds to
ten seconds of previous measurements.

A single window size may not adequately represent
all network anomaly characteristics.

Short-duration disturbances may require smaller
windows, while gradual degradation may require
longer historical context.

Future experiments could compare:

| Window Size | Historical Duration |
|---|---|
| 5 observations | 5 seconds |
| 10 observations | 10 seconds |
| 30 observations | 30 seconds |
| 60 observations | 60 seconds |
| 120 observations | 120 seconds |

These configurations are proposed experiments
and have not yet been evaluated.

### 4.2 Limited Temporal Representation

The current temporal features include:

- First-order changes
- Historical rolling means
- Historical rolling standard deviations
- Deviations from historical means

These features capture local temporal behavior
but may not fully represent long-term dependencies,
periodic patterns, or complex temporal dynamics.

Potential extensions include:

- Exponentially weighted moving averages
- Multi-scale rolling statistics
- Autocorrelation features
- Trend estimation
- Frequency-domain features
- Wavelet-based features
- Change-point detection

### 4.3 Cell-Level Feature Independence

Temporal features are calculated independently
for each network cell.

This prevents unintended cross-cell contamination
during feature engineering.

However, operational networks may exhibit meaningful
spatial dependencies between neighboring cells.

The current implementation does not explicitly
model network topology, neighboring-cell behavior,
or spatial interference relationships.

Future work could incorporate spatial-temporal
feature engineering and graph-based models.

---

## 5. Machine Learning Limitations

### 5.1 Limited Algorithm Selection

The current binary anomaly detection experiments
evaluate three algorithms:

- Isolation Forest
- Local Outlier Factor
- Random Forest

The multi-class classification task uses
Random Forest.

These algorithms provide useful experimental
benchmarks but do not represent an exhaustive
comparison of available machine learning methods.

Potential extensions include:

| Algorithm | Potential Research Objective |
|---|---|
| XGBoost | Gradient-boosted classification |
| LightGBM | Efficient learning on larger datasets |
| One-Class SVM | Novelty detection |
| Autoencoder | Reconstruction-based anomaly detection |
| LSTM | Sequential network behavior modeling |
| GRU | Recurrent temporal modeling |
| Temporal CNN | Local temporal pattern extraction |
| Transformer | Longer-range temporal dependencies |
| Graph Neural Network | Spatial-temporal network modeling |

These methods have not been implemented or
benchmarked in the current project.

### 5.2 Binary Model Hyperparameter Optimization

The binary anomaly detection experiments use
fixed algorithm configurations.

Decision thresholds are optimized independently
using validation F1-score.

However, the underlying binary model
hyperparameters are not exhaustively optimized.

Future experiments should investigate systematic
hyperparameter optimization while preserving
chronological validation and test isolation.

### 5.3 Label-Informed Threshold Selection

Isolation Forest and Local Outlier Factor are
trained without anomaly labels.

However, their decision thresholds are optimized
using labeled validation observations.

The complete classification workflow is therefore
not fully label-free.

Future work could investigate threshold selection
methods based on:

- Unlabeled score distributions
- Historical normal-operation statistics
- Adaptive thresholds
- Extreme value theory
- Operational false-alarm constraints

### 5.4 Class Imbalance

Normal observations dominate the dataset.

Balanced class weighting is applied to the
supervised Random Forest models.

Nevertheless, minority-class detection remains
challenging, particularly for coverage loss.

Potential extensions include:

- Cost-sensitive learning
- Class-specific decision thresholds
- Additional minority-class simulation scenarios
- Alternative optimization objectives

Any resampling strategy should be evaluated
carefully to preserve temporal relationships.

### 5.5 Probability Calibration

The Random Forest models produce estimated
class probabilities.

These probabilities are not explicitly calibrated.

A high predicted probability does not necessarily
correspond to an equally high empirical probability
of prediction correctness.

Future work could investigate:

- Calibration curves
- Brier score
- Expected calibration error
- Sigmoid calibration
- Isotonic calibration

Calibration procedures should use separate
validation data rather than the final test set.

---

## 6. Experimental Evaluation Limitations

### 6.1 Generalization to Unseen Cells

The chronological evaluation design uses future
observations from the same simulated cell population.

Although cell identifiers are excluded from model
inputs, the models may learn indirect cell-specific
characteristics through network measurements.

Generalization to previously unseen cells has
not been established.

Future experiments should include cell-based
holdout evaluation and geographically independent
network scenarios.

### 6.2 Single Default Simulation Seed

The primary experiments use random seed 42.

Reproducibility with a fixed seed does not establish
robustness across independent simulation scenarios.

Future experiments should evaluate multiple seeds
and report:

- Mean performance
- Standard deviation
- Confidence intervals
- Sensitivity to anomaly distributions
- Sensitivity to network configuration

### 6.3 Temporal Dependence

Chronological splitting and temporal gaps reduce
identified leakage risks.

However, measurements from the same cells may
remain statistically dependent across partitions.

An anomaly event may also extend across a partition
boundary despite the excluded temporal gap.

Future work could investigate event-aware
partitioning and rolling-origin evaluation.

### 6.4 Observation-Level Evaluation

The current evaluation primarily measures
classification performance for individual
network observations.

Operational monitoring systems must also identify
complete network incidents.

Future evaluation should include:

| Metric | Engineering Purpose |
|---|---|
| Event Detection Rate | Proportion of incidents successfully detected |
| Detection Delay | Time between incident onset and detection |
| False Alarms per Hour | Operational alarm burden |
| Missed Incident Rate | Proportion of incidents not detected |
| Recovery Detection Time | Time required to identify network recovery |
| Alarm Duration | Persistence of generated alerts |

These metrics have not yet been implemented.

### 6.5 External Validation

The current models have not been evaluated using
independent operational network measurements.

External validation is required to assess whether
the learned relationships remain applicable
outside the synthetic simulation environment.

---

## 7. Root Cause Classification Limitations

### 7.1 Predefined Fault Categories

The multi-class Random Forest classifier predicts
one of four predefined simulated conditions:

- Normal
- Congestion
- Interference
- Coverage loss

The classification task identifies patterns
associated with known synthetic fault labels.

It does not establish the underlying physical
cause of an unknown operational network incident.

### 7.2 Independent Classification Architecture

The binary anomaly detector and multi-class
classifier operate independently.

The current implementation does not establish
a hierarchical operational workflow in which
detected incidents are subsequently diagnosed.

Future work could compare:

- Direct multi-class classification
- Hierarchical anomaly detection and classification
- Multi-label fault classification
- Unknown fault detection

### 7.3 Coverage Loss Classification

Coverage loss remains the most challenging class
for the multi-class classifier.

| Class | Test Recall |
|---|---:|
| Normal | 97.98% |
| Congestion | 98.31% |
| Interference | 76.75% |
| Coverage Loss | 65.38% |

Future research should investigate whether additional
radio measurements, improved temporal representations,
or alternative model architectures can improve
coverage-related fault classification.

---

## 8. Explainable AI Limitations

### 8.1 Correlated Network Features

Telecommunications KPIs are often correlated.

For example:

- SINR influences achievable throughput.
- Network load affects available capacity.
- Network load and radio conditions influence latency.
- Temporal features are derived from existing KPIs.

Correlated predictors may distribute or obscure
individual feature importance.

Feature rankings should therefore be interpreted
in the context of network engineering relationships.

### 8.2 Impurity-Based Feature Importance

Random Forest impurity-based importance measures
feature contributions to tree construction.

It does not directly measure physical causality
or the independent operational significance of
individual KPIs.

The importance values may also be affected by
feature distributions and available split points.

### 8.3 Permutation Importance

Permutation importance independently shuffles
individual feature values.

This may disrupt realistic relationships between
physical and temporal network measurements.

Negative importance values may arise from feature
redundancy, model interactions, sampling variability,
or threshold-dependent behavior.

Future research could investigate grouped or
conditional permutation importance.

### 8.4 SHAP Sample Size

The global SHAP analysis uses a reproducible
sample of 500 test observations.

Although this provides a computationally manageable
interpretation, the sample may not fully represent
all network operating conditions and minority
anomaly categories.

Future experiments could investigate larger samples
and class-stratified explanation analysis.

### 8.5 Local Explanation Selection

The local SHAP example is selected from correctly
detected anomalies using the highest predicted
anomaly probability.

This example illustrates a high-confidence
prediction rather than typical model behavior.

Future explainability analysis should include:

- True positives
- True negatives
- False positives
- False negatives
- Low-confidence predictions
- Examples from each anomaly category

### 8.6 Explainability versus Causality

Feature importance and SHAP explain model behavior.

They do not independently establish causal
relationships between network parameters and
physical network faults.

Causal diagnosis would require additional
experimental evidence, domain-specific reasoning,
and operational validation.

---

## 9. Dashboard and Deployment Limitations

### 9.1 Offline Analytical Dashboard

The current Streamlit dashboard visualizes
previously generated datasets and analytical
result files.

It does not currently receive live network
telemetry or perform continuous production
inference.

### 9.2 Real-Time Monitoring

The current implementation does not provide:

- Live KPI ingestion
- Continuous anomaly detection
- Automated incident notification
- Real-time model serving
- Persistent monitoring infrastructure
- Integration with network management systems

A future real-time architecture could incorporate
streaming data ingestion, model inference services,
persistent storage, and operational dashboards.

### 9.3 Scalability

The project has been evaluated using a relatively
small synthetic dataset.

Computational scalability has not been established
for large telecommunications networks.

Future benchmarking should evaluate:

- Feature engineering execution time
- Model training time
- Inference latency
- Memory consumption
- Concurrent dashboard users
- High-volume telemetry processing

### 9.4 Operational Integration

Integration with existing telecommunications
management and observability systems has not
been implemented.

Potential future technologies include:

- Apache Kafka
- MQTT
- PostgreSQL
- TimescaleDB
- Prometheus
- Grafana
- FastAPI
- Docker

These technologies are proposed architectural
extensions, not current project dependencies.

### 9.5 Production Readiness

Production deployment would require additional
engineering capabilities, including:

- Authentication and authorization
- Secure telemetry handling
- Error handling and recovery
- Model monitoring
- Data quality monitoring
- Model version management
- Operational logging
- Infrastructure reliability
- Privacy and security controls

The current project should not be interpreted
as a production-certified monitoring platform.

---

## 10. Software Validation Limitations

The current automated test suite contains 39 tests
covering dataset integrity, feature engineering,
data leakage safeguards, and shared model utilities.

All 39 tests passed during the recorded validation.

However, the following activities remain incomplete
or have not been established:

| Validation Activity | Current Status |
|---|---|
| Automated software tests | 39/39 passed |
| Advanced end-to-end execution | Passed |
| Numerical regression testing | Passed |
| Source code coverage measurement | Not performed |
| Comprehensive edge-case testing | Limited |
| Automated dashboard testing | Not established |
| Clean-environment verification | Passed on Windows |
| Continuous integration | Not established |
| Large-scale performance testing | Not performed |
| Operational network validation | Not performed |

Successful testing within the current configuration
does not guarantee correctness under every possible
input or operating condition.

---

## 11. Reproducibility Limitations

The project uses fixed random seeds, documented
dependencies, shared preprocessing utilities,
and automated regression verification.

The main analytical results were reproduced during
the recorded end-to-end execution.

Minor differences were observed in:

- Floating-point representation of root cause
  prediction probabilities.
- Pixel-level rendering of the SHAP summary image.

The root cause predictions remained numerically
equivalent within the defined comparison tolerance.

The numerical SHAP importance results remained
identical.

Exact reproducibility across different operating
systems, hardware configurations, and dependency
versions has not yet been established.

---

## 12. Proposed Research Extensions

### 12.1 Telecommunications and Signal Processing

Potential research directions include:

- Frequency-domain analysis of KPI time series
- Wavelet-based anomaly detection
- Statistical change-point detection
- Multi-scale temporal feature extraction
- Radio propagation-aware feature engineering
- Spatial-temporal interference analysis
- Mobility-aware network monitoring
- Network degradation trend estimation

These extensions could strengthen the connection
between telecommunications engineering, digital
signal processing, and machine learning.

### 12.2 Advanced Machine Learning

Potential machine learning research directions include:

- Deep learning-based anomaly detection
- Semi-supervised learning
- Self-supervised representation learning
- Online learning
- Transfer learning across network cells
- Domain adaptation between synthetic and real data
- Uncertainty estimation
- Concept drift detection
- Multi-label fault classification

### 12.3 Network Digital Twin

The synthetic network generator could be extended
toward a more comprehensive network simulation
framework.

Potential capabilities include:

- Geographic cell deployment
- User mobility models
- Traffic generation
- Radio propagation models
- Neighboring-cell interactions
- Network configuration changes
- Multiple simultaneous failure scenarios

A network digital twin would require substantially
more detailed modeling and validation than the
current synthetic dataset generator provides.

---

## 13. Proposed Development Roadmap

The following roadmap identifies possible future
development stages.

### Phase 1: Software Engineering and Reproducibility

- Extend clean-environment verification to Linux and macOS.
- Verify full model retraining in an independent environment.
- Establish continuous integration.
- Measure automated test coverage.
- Improve edge-case testing.
- Introduce configuration management.
- Evaluate execution performance.

### Phase 2: Advanced Network Analytics

- Compare multiple historical window sizes.
- Introduce multi-scale temporal features.
- Evaluate frequency-domain and wavelet features.
- Improve coverage loss detection.
- Investigate event-level performance metrics.

### Phase 3: Advanced Machine Learning

- Benchmark gradient-boosting models.
- Investigate sequential deep learning models.
- Evaluate reconstruction-based anomaly detection.
- Implement probability calibration.
- Investigate adaptive decision thresholds.

### Phase 4: Generalization and Research Validation

- Evaluate multiple simulation seeds.
- Introduce unseen-cell evaluation.
- Investigate overlapping anomaly scenarios.
- Evaluate independent network datasets.
- Report statistical uncertainty.
- Investigate synthetic-to-real domain adaptation.

### Phase 5: Operational Monitoring Architecture

- Implement streaming data ingestion.
- Introduce persistent telemetry storage.
- Develop a model inference service.
- Implement event-level alarm generation.
- Establish model and data monitoring.
- Investigate scalable deployment architectures.

The proposed roadmap represents possible future
development rather than completed functionality
or committed implementation milestones.

---

## 14. Research and Engineering Priorities

| Priority | Development Direction | Expected Purpose |
|---|---|---|
| High | Real network data validation | Assess external generalization |
| High | Unseen-cell evaluation | Assess deployment transferability |
| High | Coverage loss detection | Improve minority anomaly performance |
| High | Event-level evaluation | Improve operational relevance |
| High | Cross-platform verification | Extend reproducibility beyond Windows |
| Medium | Multi-scale temporal features | Capture diverse anomaly durations |
| Medium | Probability calibration | Improve confidence interpretation |
| Medium | Continuous integration | Improve software reliability |
| Medium | Advanced model benchmarking | Compare alternative learning methods |
| Long-term | Real-time monitoring | Enable continuous analytics |
| Long-term | Spatial-temporal modeling | Capture network topology relationships |
| Long-term | Network digital twin | Support more realistic simulation |

The priorities are proposed engineering judgments
based on the current experimental results and
identified limitations.

---

## 15. Conclusion

The current project establishes a reproducible
experimental framework for telecommunications
network performance analytics, anomaly detection,
fault classification, and explainable AI.

Its principal limitations arise from synthetic
data generation, restricted fault scenarios,
simplified network modeling, limited external
validation, and offline analytical execution.

Addressing these limitations could extend the
project toward more realistic telecommunications
research and scalable network monitoring systems.

The current implementation provides a foundation
for these developments without claiming validated
production readiness or operational network
performance.

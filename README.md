# 5G Network Performance Analytics

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-7C3AED)
![Tests](https://img.shields.io/badge/Tests-39%20Passed-brightgreen)
![Data](https://img.shields.io/badge/Dataset-Synthetic-blue)
![Domain](https://img.shields.io/badge/Domain-LTE%20%7C%205G%20NR-0369A1)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://5g-network-performance-analytics.streamlit.app)

An end-to-end telecommunications analytics framework integrating
LTE and 5G NR network performance analysis, domain-informed
temporal feature engineering, machine learning-based anomaly
detection, root cause classification, and explainable AI.

The project combines telecommunications engineering knowledge
with reproducible Python-based analytics and an interactive
Streamlit dashboard.


## Dashboard Preview

The interactive Streamlit dashboard provides seven analytical modules
for exploring LTE and 5G NR network performance, detecting anomalies,
classifying network conditions, and interpreting machine learning models.

All visualizations are based on synthetic network measurements.

### Network Performance Overview

![Network Performance Overview](docs/screenshots/network_overview.png)

### Network Anomaly Detection

![Network Anomaly Detection](docs/screenshots/anomaly_detection.png)

### Root Cause Classification

![Root Cause Classification](docs/screenshots/root_cause_classification.png)

### Explainable AI

![Explainable AI](docs/screenshots/explainable_ai.png)

### Additional Dashboard Views

- [LTE vs 5G NR Performance Comparison](docs/screenshots/lte_vs_5g.png)
- [Machine Learning Model Comparison](docs/screenshots/model_comparison.png)
- [Temporal Network Analysis](docs/screenshots/temporal_analysis.png)

---


> **Project scope:** Research-oriented engineering prototype
> evaluated using synthetic network measurements.
> Not validated for production network deployment.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Results](#key-results)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Dataset](#dataset)
- [Feature Engineering](#feature-engineering)
- [Machine Learning](#machine-learning)
- [Experimental Results](#experimental-results)
- [Explainable AI](#explainable-ai)
- [Interactive Dashboard](#interactive-dashboard)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Repository Structure](#repository-structure)
- [Testing and Validation](#testing-and-validation)
- [Technical Documentation](#technical-documentation)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Author](#author)
- [License](#license)

---

## Project Overview

Modern telecommunications networks generate large volumes
of performance measurements that must be analyzed to
identify service degradation, abnormal network behavior,
and potential network faults.

Traditional threshold-based monitoring may struggle to
distinguish between temporary KPI fluctuations, persistent
performance degradation, and different anomaly categories.

This project investigates how telecommunications-domain
knowledge and temporal machine learning features can
support network performance analytics.

The main engineering objectives are:

- Analyze LTE and 5G NR network performance indicators.
- Identify abnormal network behavior.
- Evaluate the contribution of temporal features.
- Classify predefined network fault categories.
- Interpret machine learning predictions.
- Establish a reproducible analytical workflow.
- Present results through an interactive dashboard.

---

## Key Results

| Metric | Result |
|---|---:|
| Synthetic Network Observations | 20,000 |
| Simulated Network Cells | 20 |
| Processed Dataset Columns | 40 |
| Temporal Model Features | 34 |
| Binary Anomaly Detection Accuracy | **96.34%** |
| Binary Anomaly Detection F1 | **84.80%** |
| Binary Anomaly Detection ROC-AUC | **0.9641** |
| Root Cause Classification Accuracy | **96.25%** |
| Root Cause Classification Macro F1 | **85.46%** |
| Automated Tests Passed | **39/39** |
| Interactive Dashboard Sections | 7 |

### Main Experimental Finding

Temporal feature engineering improves Random Forest
anomaly detection F1-score from **71.62% to 84.80%**,
an increase of approximately **13.18 percentage points**.

![Temporal Feature Comparison](results/temporal_feature_comparison.png)

The improvement is model-dependent and does not apply
uniformly to all evaluated algorithms.

All reported metrics are obtained from the synthetic
experimental dataset.

---

## Key Features

### Telecommunications Network Analytics

- LTE and 5G NR KPI analysis
- RSRP, RSRQ, and SINR evaluation
- Network load analysis
- Throughput and latency analysis
- Spectral efficiency estimation
- Shannon-inspired theoretical capacity
- Capacity utilization analysis

### Temporal Feature Engineering

- Cell-specific historical measurements
- First-order KPI changes
- Historical rolling means
- Historical rolling standard deviations
- Deviations from historical network behavior
- Chronological evaluation with temporal separation

### Machine Learning

- Isolation Forest
- Local Outlier Factor
- Random Forest
- Static versus temporal feature comparison
- Validation-based decision threshold optimization
- Multi-class fault classification
- Hyperparameter optimization
- Class imbalance-aware evaluation

### Explainable AI

- Random Forest feature importance
- Permutation importance
- SHAP global explanations
- SHAP local prediction explanations
- Telecommunications-oriented interpretation

### Software Engineering

- Modular Python implementation
- Shared model utilities
- Automated pytest test suite
- Data leakage prevention tests
- End-to-end execution verification
- Regression testing
- Documented dependencies
- Technical architecture and methodology documentation

---

## System Architecture

![System Architecture](docs/architecture.svg)

The advanced analytical pipeline consists of:

1. Synthetic LTE and 5G NR dataset generation.
2. Physical and temporal feature engineering.
3. Chronological training, validation, and test splitting.
4. Training-only feature scaling.
5. Binary anomaly detection and model comparison.
6. Independent multi-class root cause classification.
7. Explainable AI analysis.
8. Result storage and interactive visualization.

The repository also retains historical V1 datasets,
scripts, and results from earlier development stages.

The advanced V2 pipeline is the primary experimental
implementation.

See the [Architecture Documentation](docs/architecture.md)
for additional details.

---

## Dataset

The advanced dataset contains reproducible synthetic
network measurements.

### Dataset Configuration

| Parameter | Value |
|---|---:|
| Total Observations | 20,000 |
| LTE Observations | 10,000 |
| 5G NR Observations | 10,000 |
| LTE Cells | 10 |
| 5G NR Cells | 10 |
| LTE Bandwidth | 20 MHz |
| 5G NR Bandwidth | 100 MHz |
| Sampling Interval | 1 second |
| Random Seed | 42 |
| Raw Dataset Columns | 12 |

### Network Performance Indicators

| KPI | Description | Unit |
|---|---|---|
| RSRP | Reference Signal Received Power | dBm |
| RSRQ | Reference Signal Received Quality | dB |
| SINR | Signal-to-Interference-plus-Noise Ratio | dB |
| Network Load | Normalized network utilization | Ratio |
| Downlink Throughput | Simulated downlink data rate | Mbps |
| Latency | Simulated network delay | ms |
| Bandwidth | Configured channel bandwidth | MHz |

### Network Condition Distribution

| Condition | Observations |
|---|---:|
| Normal | 17,825 |
| Congestion | 982 |
| Interference | 826 |
| Coverage Loss | 367 |
| Total | 20,000 |

The generator introduces non-overlapping anomaly events
within individual cells using variable event durations
and severity levels.

### Dataset Files

- [Advanced V2 Dataset](data/network_measurements_v2.csv)
- [Historical V1 Dataset](data/network_measurements.csv)

For complete variable definitions and simulation
assumptions, see the
[Data Dictionary](docs/data_dictionary.md).

---

## Feature Engineering

The feature engineering pipeline combines physical
telecommunications relationships with temporal
network behavior.

### Physical Features

| Feature | Definition |
|---|---|
| Spectral Efficiency | Throughput / Bandwidth |
| Theoretical Capacity | Bandwidth × log2(1 + SINR_linear) |
| Capacity Utilization | Throughput / max(Theoretical Capacity, 0.001) |
| Latency Excess | Latency - Technology-Specific Reference Latency |

The theoretical capacity is a Shannon-inspired reference,
not a detailed LTE or 5G NR physical-layer capacity model.

### Temporal Features

Four temporal transformations are applied to six KPIs:

| KPI | Change | Rolling Mean | Rolling Std | Deviation |
|---|---|---|---|---|
| RSRP | Yes | Yes | Yes | Yes |
| RSRQ | Yes | Yes | Yes | Yes |
| SINR | Yes | Yes | Yes | Yes |
| Network Load | Yes | Yes | Yes | Yes |
| Throughput | Yes | Yes | Yes | Yes |
| Latency | Yes | Yes | Yes | Yes |

Historical rolling statistics use the previous ten
observations of the corresponding network cell,
excluding the current observation.

### Feature Representation

| Representation | Count |
|---|---:|
| Original Dataset Columns | 12 |
| Physical Engineered Features | 4 |
| Temporal Engineered Features | 24 |
| Processed Dataset Columns | 40 |
| Static Model Features | 10 |
| Temporal Model Features | 34 |
| Processed Observations | 19,800 |

Target labels and explicit cell and timestamp identifiers
are excluded from the model feature lists.

---

## Machine Learning

### Binary Anomaly Detection

Three algorithms are evaluated using both static and
temporal feature representations.

| Algorithm | Learning Approach |
|---|---|
| Isolation Forest | Unsupervised estimator |
| Local Outlier Factor | Unsupervised novelty-mode estimator |
| Random Forest | Supervised classification |

Isolation Forest and Local Outlier Factor are fitted
without training labels, using the full training dataset,
including normal and anomalous observations.

All binary decision thresholds are optimized using
labeled validation observations and F1-score.

The complete unsupervised-estimator workflows are
therefore not fully label-free.

### Root Cause Classification

A separate multi-class Random Forest classifier predicts
four predefined network conditions:

- Normal
- Congestion
- Interference
- Coverage Loss

The classifier is evaluated using 18 hyperparameter
configurations and validation macro F1-score.

The binary detector and multi-class classifier operate
independently rather than as a sequential detection
and diagnosis pipeline.

### Chronological Evaluation

| Partition | Observations |
|---|---:|
| Training | 9,900 |
| Validation | 3,760 |
| Testing | 5,740 |
| Excluded Boundary Observations | 400 |
| Total | 19,800 |

The partitioning strategy includes ten-second excluded
intervals at the training-validation and validation-test
boundaries.

Feature scaling is fitted exclusively on training data.

Model selection and decision threshold optimization
use validation data.

The test partition is used for final performance
evaluation and subsequent model interpretation.

For the complete experimental design, see
[Methodology](docs/methodology.md).

---

## Experimental Results

### Binary Anomaly Detection

| Features | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Static | Isolation Forest | 0.8918 | 0.5535 | 0.5575 | 0.5555 | 0.8491 |
| Static | Local Outlier Factor | 0.8666 | 0.4384 | 0.3578 | 0.3940 | 0.7242 |
| Static | Random Forest | 0.9389 | 0.8189 | 0.6365 | 0.7162 | 0.9067 |
| Temporal | Isolation Forest | 0.8655 | 0.4579 | 0.5934 | 0.5169 | 0.8675 |
| Temporal | Local Outlier Factor | 0.8535 | 0.3986 | 0.4095 | 0.4040 | 0.7493 |
| Temporal | **Random Forest** | **0.9634** | **0.8542** | **0.8420** | **0.8480** | **0.9641** |

Temporal Random Forest achieves the highest F1-score
and ROC-AUC among the evaluated configurations.

### Binary Random Forest Confusion Matrix

| Actual / Predicted | Normal | Anomaly |
|---|---:|---:|
| Normal | 4,944 | 100 |
| Anomaly | 110 | 586 |

Selected decision threshold: **0.4000**

False-positive rate: **1.98%**

### Anomaly-Specific Detection

| Anomaly Type | Static RF | Temporal RF |
|---|---:|---:|
| Congestion | 83.73% | **98.64%** |
| Interference | 61.25% | **81.55%** |
| Coverage Loss | 23.08% | **56.92%** |

![Coverage Loss Detection](results/coverage_loss_comparison.png)

Historical network behavior substantially improves
Random Forest coverage loss detection, although
coverage-related anomalies remain challenging.

### Root Cause Classification

| Metric | Result |
|---|---:|
| Accuracy | 96.25% |
| Balanced Accuracy | 84.61% |
| Macro Precision | 86.61% |
| Macro Recall | 84.61% |
| Macro F1 | 85.46% |
| Weighted F1 | 96.19% |

### Per-Class Classification Results

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Normal | 97.76% | 97.98% | 97.87% |
| Congestion | 91.19% | 98.31% | 94.62% |
| Interference | 81.57% | 76.75% | 79.09% |
| Coverage Loss | 75.89% | 65.38% | 70.25% |

![Root Cause Classification](results/root_cause_class_performance.png)

![Root Cause Confusion Matrix](results/root_cause_confusion_matrix.png)

Detailed experimental findings are available in
[Results and Performance Analysis](docs/results.md).

---

## Explainable AI

The temporal binary Random Forest model is interpreted
using three complementary methods.

### Random Forest Feature Importance

![Random Forest Feature Importance](results/feature_importance.png)

### Permutation Importance

![Permutation Importance](results/permutation_importance.png)

### SHAP Global Explanation

![SHAP Summary](results/shap_summary.png)

### SHAP Local Explanation

![SHAP Waterfall](results/shap_waterfall.png)

The local explanation illustrates a correctly detected
anomaly selected using the highest predicted anomaly
probability. It represents a high-confidence example
rather than typical model behavior.

### Engineering Interpretation

| Interpretation Method | Highest-Ranked Feature |
|---|---|
| Random Forest Importance | latency_excess |
| Permutation Importance | rsrp_dbm_rolling_mean |
| SHAP | latency_excess |

The results highlight the relevance of latency,
network load, spectral efficiency, and historical
RSRP behavior.

The interpretation methods describe model behavior
and do not independently establish physical causality.

---

## Interactive Dashboard

The Streamlit dashboard provides seven analytical
sections.

| Section | Functionality |
|---|---|
| Network Overview | Network KPIs and dataset exploration |
| LTE vs 5G Comparison | Technology-specific performance comparison |
| Anomaly Detection | Binary detection metrics and predictions |
| Model Comparison | Static and temporal algorithm evaluation |
| Temporal Feature Analysis | Cell-specific historical KPI analysis |
| Root Cause Classification | Multi-class performance and optimization |
| Explainable AI | Feature importance and SHAP explanations |

Run the dashboard locally:

```bash
python -m streamlit run app.py
```

The application displays previously generated datasets
and analytical results.

It is an offline analytical dashboard rather than
a live network monitoring system.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Static Visualization | Matplotlib |
| Interactive Visualization | Plotly |
| Dashboard | Streamlit |
| Automated Testing | pytest |
| Version Control | Git and GitHub |
| Development Environment | Visual Studio Code |

### Tested Development Environment

- Windows
- Python 3.13.14
- Python virtual environment

The dependency files contain pinned package versions.

Clean-environment verification was successfully completed
on Windows using Python 3.13.14. All dependencies were
installed successfully, all 39 automated tests passed,
and all seven dashboard pages were manually verified.

Cross-platform compatibility with Linux and macOS
remains unverified.

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/maryam-fahimfar/5g-network-performance-analytics.git
cd 5g-network-performance-analytics
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

The Linux and macOS activation commands are provided
for convenience; full pipeline execution on these
platforms has not yet been verified.

### 3. Install Runtime Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For development and automated testing:

```bash
python -m pip install -r requirements-dev.txt
```

For installation using the recorded full dependency
snapshot, use the alternative:

```bash
python -m pip install -r requirements-lock.txt
```

### 4. Verify Dependencies

```bash
python -m pip check
```

---

## Quick Start

Execute all commands from the repository root.

### Option A: Explore Existing Results

The repository includes generated datasets and
analytical result files.

Launch the dashboard directly:

```bash
python -m streamlit run app.py
```

### Option B: Regenerate the Advanced Analytical Pipeline

Generate the synthetic V2 dataset:

```bash
python src/generate_dataset.py
```

Execute and inspect feature engineering:

```bash
python src/feature_engineering.py
```

Evaluate static and temporal anomaly detection models:

```bash
python src/compare_temporal_models.py
```

Train and evaluate the multi-class classifier:

```bash
python src/classify_root_causes.py
```

Generate model explanations:

```bash
python src/explain_model.py
```

Launch the dashboard:

```bash
python -m streamlit run app.py
```

Regenerating the analytical pipeline overwrites the
corresponding generated V2 dataset and result files.

The historical V1 dataset is not regenerated by this
workflow.

---

## Repository Structure

```text
5g-network-performance-analytics/
│
├── app.py
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
├── requirements-lock.txt
│
├── data/
│   ├── network_measurements.csv
│   └── network_measurements_v2.csv
│
├── src/
│   ├── generate_dataset.py
│   ├── feature_engineering.py
│   ├── model_utils.py
│   ├── compare_temporal_models.py
│   ├── classify_root_causes.py
│   ├── explain_model.py
│   ├── analyze_network.py
│   ├── detect_anomalies.py
│   ├── compare_models.py
│   └── optimize_model.py
│
├── tests/
│   ├── test_dataset.py
│   ├── test_feature_engineering.py
│   ├── test_data_leakage.py
│   └── test_model_utils.py
│
├── docs/
│   ├── architecture.md
│   ├── architecture.svg
│   ├── data_dictionary.md
│   ├── methodology.md
│   ├── results.md
│   ├── validation.md
│   └── limitations.md
│
└── results/
    ├── Analytical metrics
    ├── Model predictions
    ├── Hyperparameter optimization results
    ├── Confusion matrices
    ├── Feature importance results
    └── SHAP visualizations
```

The entries under `results/` describe categories of
generated artifacts rather than separate subdirectories.

### Dependency Files

| File | Purpose |
|---|---|
| requirements.txt | Direct runtime dependencies |
| requirements-dev.txt | Runtime and testing dependencies |
| requirements-lock.txt | Recorded full dependency snapshot |

The repository structure omits local virtual environments,
Python caches, and empty development directories.

---

## Testing and Validation

The project includes 39 automated tests.

| Test Category | Passed |
|---|---:|
| Dataset Integrity | 8/8 |
| Feature Engineering | 13/13 |
| Data Leakage Prevention | 6/6 |
| Model Utilities | 12/12 |
| Total | **39/39** |

Run the complete test suite:

```bash
python -m pytest -v
```

Compact execution summary:

```bash
python -m pytest -q
```

Latest recorded result:

```text
39 passed in 4.11s
```

### Validation Scope

The validation process includes:

- Synthetic dataset integrity.
- Mathematical feature verification.
- Historical feature consistency.
- Cell-specific feature independence.
- Future information leakage safeguards.
- Target label independence.
- Chronological partition separation.
- Training-only feature scaling.
- Decision threshold verification.
- Advanced end-to-end execution.
- Numerical regression testing.
- Manual dashboard verification.

### Reproducibility

During the recorded end-to-end comparison:

- 34 of 36 compared artifacts were byte-for-byte identical.
- Root cause predictions remained numerically equivalent.
- Numerical SHAP importance results remained identical.
- The SHAP summary image exhibited minor pixel-level differences.

The comparison includes retained historical V1 artifacts
that were not regenerated.

Passing all tests does not establish complete source code
coverage or the absence of all possible defects.

See [Validation, Testing, and Reproducibility](docs/validation.md)
for the complete verification report.

---

## Technical Documentation

| Document | Description |
|---|---|
| [System Architecture](docs/architecture.md) | Components, data flow, and software organization |
| [Architecture Diagram](docs/architecture.svg) | Visual representation of the analytical pipeline |
| [Data Dictionary](docs/data_dictionary.md) | Dataset schema, KPI definitions, and engineered features |
| [Methodology](docs/methodology.md) | Experimental design, algorithms, and evaluation strategy |
| [Results](docs/results.md) | Model performance and engineering interpretation |
| [Validation](docs/validation.md) | Automated tests and reproducibility verification |
| [Limitations](docs/limitations.md) | Research limitations and future development roadmap |

---

## Limitations

The main limitations of the current implementation are:

- Synthetic rather than operational network measurements.
- Simplified radio and network performance relationships.
- Restricted anomaly categories.
- Non-overlapping simulated anomaly events.
- Fixed historical feature window.
- Evaluation using a single default simulation seed.
- The same simulated cells across chronological partitions.
- No external validation on unseen operational networks.
- Uncalibrated model-estimated probabilities.
- Offline rather than real-time network monitoring.
- Manual dashboard verification.
- Clean-environment verification completed on Windows.
- Cross-platform compatibility remains unverified.
- Full model retraining in the clean environment has not been verified.

The reported performance should not be interpreted
as evidence of operational network generalization
or production readiness.

---

## Future Work

Potential research and engineering extensions include:

- Real-world telecommunications dataset validation.
- Unseen-cell generalization experiments.
- Multi-scale temporal feature engineering.
- Frequency-domain KPI analysis.
- Wavelet-based anomaly detection.
- Statistical change-point detection.
- Event-level anomaly evaluation.
- Advanced machine learning benchmarks.
- Probability calibration.
- Spatial-temporal network modeling.
- Streaming telemetry ingestion.
- Real-time model inference.
- Continuous integration and deployment.

These directions represent proposed extensions rather
than implemented project functionality.

For the detailed development roadmap, see
[Limitations and Future Work](docs/limitations.md).

---

## Author

**Maryam Fahimfar**

Electrical and Telecommunications Engineer

M.Sc. Student in Electrical Engineering and Information Technology\
Karlsruhe Institute of Technology (KIT), Germany

Technical interests:

- Wireless and Mobile Communications
- LTE and 5G Network Performance
- Digital Signal Processing
- Telecommunications Network Analytics
- Machine Learning and Explainable AI
- Python-Based Engineering Software

Based in Frankfurt am Main, Germany.

[GitHub](https://github.com/maryam-fahimfar) |
[LinkedIn](https://www.linkedin.com/in/fahimfar-maryam/)

---

## License

This project is licensed under the MIT License.

Copyright (c) 2026 Maryam Fahimfar.

See the [LICENSE](LICENSE) file for details.

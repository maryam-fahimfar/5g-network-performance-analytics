# System Architecture

## 1. Overview

The 5G Network Performance Analytics project is a Python-based framework for analyzing LTE and 5G NR network performance, detecting network anomalies, classifying underlying anomaly types, and interpreting machine learning predictions.

The system combines telecommunications engineering, time-series feature engineering, machine learning, explainable AI, and interactive data visualization.

## 2. Architectural Components

| Component | Responsibility |
|---|---|
| Data Generation | Reproducible synthetic LTE and 5G NR measurements |
| Feature Engineering | Physical KPI calculations and temporal feature extraction |
| Shared Model Utilities | Feature selection, chronological splitting, scaling, and threshold optimization |
| Baseline Analytics | Exploratory analysis and initial anomaly detection experiments |
| Advanced Analytics | Temporal anomaly detection and multi-class root cause classification |
| Explainable AI | Feature importance, permutation importance, and SHAP analysis |
| Visualization | Interactive Streamlit dashboard |
| Quality Assurance | Automated testing and regression verification |

## 3. System Architecture Diagram

```mermaid
flowchart TD
    G["Synthetic Dataset Generator"] --> D2["Advanced Dataset V2"]
    D1["Baseline Dataset V1"] --> B["Baseline Analytics"]

    D2 --> F["Feature Engineering"]
    F --> T["Temporal Model Comparison"]
    F --> R["Root Cause Classification"]
    F --> X["Explainable AI"]

    U["Shared Model Utilities"] -.-> T
    U -.-> R
    U -.-> X

    B --> O["Results and Visualizations"]
    T --> O
    R --> O
    X --> O

    O --> A["Streamlit Dashboard"]
    D2 --> A

    Q["Automated Tests"] -.-> G
    Q -.-> F
    Q -.-> U
```

## 4. Source Code Organization

### Data Generation

- `generate_dataset.py`: Generates the advanced synthetic LTE and 5G NR dataset.

### Feature Engineering

- `feature_engineering.py`: Computes physical and temporal features from network measurements.

### Shared Utilities

- `model_utils.py`: Provides reusable functions for feature selection, chronological data splitting, feature scaling, and decision threshold optimization.

### Baseline Analytics

- `analyze_network.py`: Exploratory network performance analysis.
- `detect_anomalies.py`: Initial anomaly detection.
- `compare_models.py`: Baseline machine learning model comparison.
- `optimize_model.py`: Baseline model optimization.

### Advanced Analytics

- `compare_temporal_models.py`: Compares static and temporal feature sets using Isolation Forest, Local Outlier Factor, and Random Forest.
- `classify_root_causes.py`: Performs multi-class classification of network conditions.
- `explain_model.py`: Interprets the temporal Random Forest anomaly detection model using multiple explainability techniques.

## 5. Data Flow

The advanced dataset contains 20,000 synthetic measurements distributed across 20 LTE and 5G NR cells.

Feature engineering transforms the original 12 columns into 40 columns, including physical and temporal features. After removing observations without sufficient historical context, 19,800 samples remain.

The advanced machine learning experiments use chronological training, validation, and testing partitions with temporal separation between partitions.

| Partition | Samples |
|---|---:|
| Training | 9,900 |
| Validation | 3,760 |
| Testing | 5,740 |

The static model configuration uses 10 input features, while the temporal configuration uses 34 input features.

## 6. Presentation Layer

The Streamlit application (`app.py`) provides seven analytical pages:

1. Network Overview
2. LTE vs 5G Comparison
3. Anomaly Detection
4. Model Comparison
5. Temporal Feature Analysis
6. Root Cause Classification
7. Explainable AI

The dashboard presents network KPIs, model evaluation metrics, classification results, and explainability visualizations.

## 7. Quality Assurance

The project includes 39 automated tests covering:

- Dataset integrity and reproducibility
- Feature engineering correctness
- Temporal consistency and data leakage prevention
- Shared model utilities

Regression verification also compares regenerated datasets, numerical results, predictions, and visualization artifacts against previous executions.

## 8. Architectural Boundaries

The current implementation is an offline analytics and research prototype rather than a production network monitoring system.

The baseline and advanced experiments use different datasets and evaluation configurations. Their results should not be interpreted as directly comparable benchmarks.

The baseline dataset is retained as a historical project artifact. The current dataset generator produces the advanced V2 dataset.

The system uses synthetic network measurements. Performance on operational telecommunications networks has not yet been established.
# Data Dictionary

## 1. Dataset Overview

The advanced dataset represents synthetic, temporally correlated, cell-level LTE and 5G NR network measurements.

The dataset incorporates telecommunications performance indicators, time-dependent network behavior, and simulated anomaly events.

| Property | Value |
|---|---|
| Dataset | `network_measurements_v2.csv` |
| Generator | `src/generate_dataset.py` |
| Random seed | 42 |
| Total observations | 20,000 |
| Number of cells | 20 |
| LTE cells | 10 |
| 5G NR cells | 10 |
| Observations per cell | 1,000 |
| Sampling interval | 1 second |
| Initial timestamp | 2026-01-01 00:00:00 |
| Raw columns | 12 |
| Engineered columns | 28 |
| Total processed columns | 40 |
| Processed observations | 19,800 |
| Static model features | 10 |
| Temporal model features | 34 |
| Data source | Synthetic simulation |

All dataset characteristics refer to the default generator configuration.

## 2. Raw Dataset Schema

| Column | Logical Type | Unit | Description |
|---|---|---|---|
| `timestamp` | Datetime | Second | Time of the cell-level observation |
| `network_type` | Categorical | — | Radio access technology: LTE or 5G NR |
| `cell_id` | Integer | — | Unique cell identifier |
| `bandwidth_mhz` | Integer | MHz | Configured channel bandwidth |
| `network_load` | Float | Ratio | Normalized network load |
| `rsrp_dbm` | Float | dBm | Reference Signal Received Power |
| `rsrq_db` | Float | dB | Reference Signal Received Quality |
| `sinr_db` | Float | dB | Signal-to-Interference-plus-Noise Ratio |
| `dl_throughput_mbps` | Float | Mbps | Simulated downlink data throughput |
| `latency_ms` | Float | ms | Simulated network latency |
| `anomaly_type` | Categorical | — | Ground-truth network condition |
| `is_anomaly` | Integer | Binary | Binary anomaly ground-truth label |

## 3. Network KPI Definitions

### 3.1 Reference Signal Received Power (RSRP)

RSRP represents the received power of reference signals and provides an indication of radio coverage and signal strength.

- Column: `rsrp_dbm`
- Unit: dBm
- Simulated baseline range: -115 to -80 dBm
- Final clipping range: -145 to -65 dBm
- Coverage loss events introduce additional attenuation.

Lower RSRP generally indicates weaker received signal strength.

### 3.2 Reference Signal Received Quality (RSRQ)

RSRQ represents received reference signal quality and reflects the relationship between useful reference signal power and total received power.

- Column: `rsrq_db`
- Unit: dB
- Final clipping range: -25 to -3 dB

The synthetic generator approximates RSRQ using:

`RSRQ = -10 + 0.15 × (RSRP + 95) - 4 × load - 0.3 × interference + noise`

The noise term follows a zero-mean Gaussian distribution with a standard deviation of 2 dB.

This equation is a simulation heuristic rather than the standardized RSRQ measurement formula.

### 3.3 Signal-to-Interference-plus-Noise Ratio (SINR)

SINR describes the strength of the desired signal relative to interference and noise.

- Column: `sinr_db`
- Unit: dB
- Final clipping range: -20 to 35 dB

The synthetic generator approximates SINR using:

`SINR = 12 + 0.4 × (RSRP + 95) - 5 × load - interference + noise`

The noise term follows a zero-mean Gaussian distribution with a standard deviation of 4 dB.

The corresponding linear SINR is:

`SINR_linear = 10^(SINR_dB / 10)`

### 3.4 Network Load

Network load represents a normalized measure of simulated network resource demand.

- Column: `network_load`
- Unit: Dimensionless ratio
- Baseline load parameter: 0.20 to 0.65
- Initial clipping range: 0.05 to 0.98
- Congestion target range: 0.85 to 0.99

Congestion events increase the load toward a randomly selected target.

The value is a synthetic utilization proxy and does not represent a directly measured Physical Resource Block utilization counter.

### 3.5 Channel Bandwidth

| Network Technology | Configured Bandwidth |
|---|---:|
| LTE | 20 MHz |
| 5G NR | 100 MHz |

These bandwidth values are fixed simulation configurations, not universal bandwidth requirements for LTE or 5G NR.

### 3.6 Downlink Throughput

Downlink throughput represents the simulated rate of successfully transferred data.

- Column: `dl_throughput_mbps`
- Unit: Mbps

The generator uses a Shannon-inspired throughput model:

`Throughput = η × B × log2(1 + SINR_linear) × (1 - 0.85 × load)`

Where:

- `η` is a randomly sampled efficiency factor between 0.35 and 0.65.
- `B` is the channel bandwidth in MHz.
- `SINR_linear` is the linear SINR.
- `load` is the normalized network load.

The throughput model incorporates bandwidth, radio conditions, implementation efficiency, and network load.

It does not explicitly model scheduling, MIMO layers, modulation and coding schemes, or protocol overhead.

### 3.7 Network Latency

Network latency represents the simulated delay associated with network communication.

- Column: `latency_ms`
- Unit: Milliseconds
- Final clipping range: 5 to 250 ms

The generator uses:

`Latency = L_base + 100 / (1 + SINR_linear) + 50 × load^3 + noise`

Where:

- `L_base = 30 ms` for LTE.
- `L_base = 15 ms` for 5G NR.
- The noise term follows a zero-mean Gaussian distribution with a standard deviation of 4 ms.

The reference latency values and coefficients are simulation assumptions, not standardized latency guarantees.

## 4. Temporal Dataset Generation

The generator introduces temporal correlation through autoregressive processes.

### 4.1 Shadowing Process

`shadow[t] = 0.97 × shadow[t-1] + ε[t]`

Where the innovation term follows a zero-mean Gaussian distribution with a standard deviation of 0.8 dB.

RSRP is generated from the cell-specific baseline, correlated shadowing, and additional independent Gaussian noise with a standard deviation of 1.5 dB.

### 4.2 Network Load Process

`load_noise[t] = 0.96 × load_noise[t-1] + ε[t]`

Where the innovation term follows a zero-mean Gaussian distribution with a standard deviation of 0.025.

The correlated load variation is added to the cell-specific baseline load.

These processes introduce temporal dependencies that support the evaluation of time-aware machine learning features.

## 5. Ground-Truth Anomaly Labels

### 5.1 Multi-Class Labels

| Label | Simulated Network Condition |
|---|---|
| `normal` | Normal network operation |
| `congestion` | Elevated network resource demand |
| `interference` | Increased interference affecting radio quality |
| `coverage_loss` | Reduced received signal strength |

### 5.2 Binary Labels

| Value | Meaning |
|---:|---|
| 0 | Normal observation |
| 1 | Anomalous observation |

The binary label is derived from the multi-class label:

`is_anomaly = 1 if anomaly_type != "normal", otherwise 0`

### 5.3 Anomaly Event Configuration

| Parameter | Value |
|---|---|
| Earliest event start | Sample index 30 |
| Event initiation probability | 0.008 per eligible time step |
| Nominal event duration | 8–25 samples |
| Minimum separation after an event | 10 samples |
| Interference event selection probability | 0.40 |
| Congestion event selection probability | 0.40 |
| Coverage loss event selection probability | 0.20 |

Events are non-overlapping within each cell. Event durations may be truncated at the end of the observation sequence.

An event envelope gradually increases and decreases its severity over the event duration.

### 5.4 Anomaly Severity

| Anomaly | Simulation Mechanism |
|---|---|
| Congestion | Load moves toward a target between 0.85 and 0.99 |
| Interference | Interference penalty sampled between 6 and 20 dB |
| Coverage loss | RSRP attenuation sampled between 8 and 25 dB |

The interference penalty is an internal simulation variable and is not included in the exported dataset.

### 5.5 Default Dataset Distribution

| Network Condition | Observations |
|---|---:|
| Normal | 17,825 |
| Congestion | 982 |
| Interference | 826 |
| Coverage loss | 367 |
| Total | 20,000 |

The dataset is intentionally imbalanced, with normal observations representing the majority class.

## 6. Physics-Inspired Engineered Features

Four additional features are calculated in `src/feature_engineering.py`.

### 6.1 Spectral Efficiency

- Column: `spectral_efficiency`
- Unit: bit/s/Hz

`Spectral Efficiency = Downlink Throughput / Bandwidth`

Throughput is expressed in Mbps and bandwidth in MHz, producing a numerically equivalent value in bit/s/Hz.

Purpose: Evaluates achieved throughput relative to the configured channel bandwidth.

### 6.2 Theoretical Capacity

- Column: `theoretical_capacity`
- Unit: Mbps

`Theoretical Capacity = B × log2(1 + SINR_linear)`

This is a Shannon-inspired capacity reference calculated using the configured bandwidth and linear SINR.

Purpose: Provides a theoretical reference for calculating capacity utilization.

This feature is calculated but is not directly included in the model input feature sets.

### 6.3 Capacity Utilization

- Column: `capacity_utilization`
- Unit: Dimensionless ratio

`Capacity Utilization = Throughput / max(Theoretical Capacity, 0.001)`

The minimum denominator prevents division by an excessively small capacity value.

Purpose: Measures achieved throughput relative to the theoretical capacity reference.

This feature is not equivalent to measured radio resource utilization.

### 6.4 Latency Excess

- Column: `latency_excess`
- Unit: Milliseconds

`Latency Excess = Measured Latency - Reference Latency`

| Network Technology | Reference Latency |
|---|---:|
| LTE | 30 ms |
| 5G NR | 15 ms |

Purpose: Quantifies deviation from the technology-specific simulation reference latency.

Negative values are possible because the reference is not a guaranteed minimum latency.

## 7. Temporal Engineered Features

Temporal features are calculated independently for each cell after sorting observations by cell identifier and timestamp.

The default historical window contains 10 previous observations.

At the default sampling interval, this corresponds to 10 seconds of historical measurements.

### 7.1 Source Metrics

| Source Metric | Unit |
|---|---|
| `rsrp_dbm` | dBm |
| `rsrq_db` | dB |
| `sinr_db` | dB |
| `network_load` | Ratio |
| `dl_throughput_mbps` | Mbps |
| `latency_ms` | ms |

### 7.2 Temporal Feature Definitions

For a metric `x` at time index `t`, with historical window size `W = 10`:

#### Change

`change[t] = x[t] - x[t-1]`

Measures the difference between the current and previous observations.

#### Historical Rolling Mean

`rolling_mean[t] = mean(x[t-10], ..., x[t-1])`

Represents the recent historical baseline.

The current observation is excluded.

#### Historical Rolling Standard Deviation

`rolling_std[t] = std(x[t-10], ..., x[t-1])`

Measures historical variability.

The implementation uses the sample standard deviation with `ddof = 1`.

The current observation is excluded.

#### Historical Deviation

`deviation[t] = x[t] - rolling_mean[t]`

Measures the difference between the current observation and its historical baseline.

### 7.3 Complete Temporal Feature Schema

| Metric | Change | Rolling Mean | Rolling Standard Deviation | Deviation |
|---|---|---|---|---|
| RSRP | `rsrp_dbm_change` | `rsrp_dbm_rolling_mean` | `rsrp_dbm_rolling_std` | `rsrp_dbm_deviation` |
| RSRQ | `rsrq_db_change` | `rsrq_db_rolling_mean` | `rsrq_db_rolling_std` | `rsrq_db_deviation` |
| SINR | `sinr_db_change` | `sinr_db_rolling_mean` | `sinr_db_rolling_std` | `sinr_db_deviation` |
| Load | `network_load_change` | `network_load_rolling_mean` | `network_load_rolling_std` | `network_load_deviation` |
| Throughput | `dl_throughput_mbps_change` | `dl_throughput_mbps_rolling_mean` | `dl_throughput_mbps_rolling_std` | `dl_throughput_mbps_deviation` |
| Latency | `latency_ms_change` | `latency_ms_rolling_mean` | `latency_ms_rolling_std` | `latency_ms_deviation` |

The temporal feature engineering stage produces:

`6 source metrics × 4 temporal transformations = 24 temporal features`

Rolling means retain the original metric units. Differences, deviations, and standard deviations of RSRP expressed in dBm are interpreted in dB.

### 7.4 Historical Window Handling

Observations without sufficient historical information are removed.

For the default complete dataset:

- Removed observations per cell: 10
- Total removed observations: 200
- Remaining observations: 19,800

The input dataset is copied before transformation.

The processed dataset is returned as a pandas DataFrame rather than being saved automatically as a separate CSV file.

## 8. Machine Learning Feature Sets

### 8.1 Static Feature Set

The static feature set contains ten features.

| Feature | Category |
|---|---|
| `rsrp_dbm` | Radio performance |
| `rsrq_db` | Radio performance |
| `sinr_db` | Radio performance |
| `network_load` | Network utilization |
| `bandwidth_mhz` | Network configuration |
| `dl_throughput_mbps` | Network performance |
| `latency_ms` | Network performance |
| `spectral_efficiency` | Physics-inspired |
| `capacity_utilization` | Physics-inspired |
| `latency_excess` | Physics-inspired |

### 8.2 Temporal Feature Set

The temporal feature set combines:

- 10 static features
- 24 temporal features

Total: 34 model input features.

### 8.3 Excluded Columns

| Column | Reason for Exclusion |
|---|---|
| `timestamp` | Used for ordering and chronological partitioning |
| `cell_id` | Used for cell-specific feature engineering |
| `network_type` | Used as technology metadata and in latency feature engineering |
| `theoretical_capacity` | Intermediate engineered capacity reference |
| `anomaly_type` | Multi-class target label |
| `is_anomaly` | Binary target label |

Neither ground-truth label is included in the model input features.

### 8.4 Feature Accounting

| Category | Number of Columns |
|---|---:|
| Original dataset columns | 12 |
| Physics-inspired features | 4 |
| Temporal features | 24 |
| Total processed columns | 40 |
| Excluded columns | 6 |
| Temporal model inputs | 34 |

## 9. Chronological Dataset Partitioning

The shared model utilities partition the processed observations according to unique timestamps.

| Partition | Configuration | Observations |
|---|---|---:|
| Training | Before the 50% timestamp boundary | 9,900 |
| Validation | After the first temporal gap and before the 70% timestamp boundary | 3,760 |
| Testing | After the second temporal gap | 5,740 |
| Excluded temporal gaps | Two gaps of 10 seconds | 400 |
| Total | | 19,800 |

The temporal gaps reduce direct overlap between historical feature windows and preceding partition observations.

The partitioning strategy evaluates future observations from the same simulated cell population. It does not evaluate generalization to previously unseen cells.

## 10. Feature Scaling

Feature scaling is implemented using `StandardScaler`.

`z = (x - training_mean) / training_standard_deviation`

The scaler is fitted exclusively on training observations.

The same fitted scaler is then applied to validation and test observations.

This prevents validation and test statistics from influencing the fitted preprocessing parameters.

## 11. Data Integrity and Leakage Prevention

The advanced analytics pipeline incorporates the following safeguards:

- Independent temporal feature engineering for each cell.
- Chronological ordering of observations.
- Historical rolling windows excluding the current observation.
- No use of future observations in temporal feature calculations.
- Exclusion of target labels from model input features.
- Chronological training, validation, and testing partitions.
- Temporal gaps between partitions.
- Feature scaling fitted exclusively on training observations.

These safeguards are supported by automated tests covering dataset integrity, feature engineering, temporal behavior, and preprocessing.

## 12. Interpretation and Limitations

The dataset is synthetic and designed for controlled telecommunications analytics experiments.

The KPI generation equations are simplified, physics-inspired simulation models rather than standardized measurement procedures or calibrated radio network simulators.

Relationships between bandwidth, radio conditions, throughput, latency, and network load are explicitly embedded in the generator.

Consequently, machine learning models may learn patterns introduced by the simulation assumptions.

The dataset does not establish model performance on real operational LTE or 5G NR networks.

The historical V1 dataset is retained separately. The detailed schema and generation methodology documented here apply specifically to V2.
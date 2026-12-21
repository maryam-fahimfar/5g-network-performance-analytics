from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data"
RESULTS_PATH = BASE_DIR / "results"


st.set_page_config(
    page_title="5G Network Performance Analytics",
    page_icon="📡",
    layout="wide"
)


@st.cache_data
def load_data():
    return pd.read_csv(
        DATA_PATH / "network_measurements_v2.csv",
        parse_dates=["timestamp"]
    )


@st.cache_data
def load_anomaly_predictions():
    return pd.read_csv(
        RESULTS_PATH / "temporal_anomaly_predictions.csv",
        parse_dates=["timestamp"]
    )

df = load_data()


st.title("5G Network Performance Analytics")

st.markdown(
    """
    Network performance monitoring, anomaly detection,
    root cause classification and explainable AI
    for LTE and 5G NR networks.
    """
)

st.caption("Research prototype based on synthetic network data.")


st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Network Overview",
        "LTE vs 5G Comparison",
        "Anomaly Detection",
        "Model Comparison",
        "Temporal Feature Analysis",
        "Root Cause Classification",
        "Explainable AI"
    ]
)


if page == "Network Overview":

    st.header("Network Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Samples",
        f"{len(df):,}"
    )

    col2.metric(
        "Average SINR",
        f"{df['sinr_db'].mean():.2f} dB"
    )

    col3.metric(
        "Average Throughput",
        f"{df['dl_throughput_mbps'].mean():.2f} Mbps"
    )

    col4.metric(
        "Average Latency",
        f"{df['latency_ms'].mean():.2f} ms"
    )

    st.divider()

    technologies = st.multiselect(
        "Network Technology",
        options=df["network_type"].unique(),
        default=df["network_type"].unique().tolist()
    )

    filtered = df[
        df["network_type"].isin(technologies)
    ]

    fig = px.scatter(
        filtered,
        x="sinr_db",
        y="dl_throughput_mbps",
        color="network_type",
        hover_data=[
            "rsrp_dbm",
            "rsrq_db",
            "latency_ms"
        ],
        title="SINR vs Downlink Throughput",
        opacity=0.5,
        labels={
            "sinr_db": "SINR (dB)",
            "dl_throughput_mbps": "Throughput (Mbps)",
            "network_type": "Technology"
        }
    )

    st.plotly_chart(fig, width="stretch")

    col1, col2 = st.columns(2)

    with col1:

        distribution = (
            filtered["network_type"]
            .value_counts()
            .reset_index()
        )

        distribution.columns = ["Technology", "Samples"]

        fig = px.pie(
            distribution,
            names="Technology",
            values="Samples",
            title="Network Technology Distribution",
            hole=0.4
        )

        st.plotly_chart(fig, width="stretch")

    with col2:

        anomalies = (
            filtered["anomaly_type"]
            .value_counts()
            .reset_index()
        )

        anomalies.columns = ["Status", "Samples"]

        fig = px.bar(
            anomalies,
            x="Status",
            y="Samples",
            color="Status",
            title="Network Anomaly Distribution"
        )

        st.plotly_chart(fig, width="stretch")

    st.subheader("Network Measurements")

    st.dataframe(
        filtered.head(1000),
        width="stretch"
    )


elif page == "Temporal Feature Analysis":

    st.header("Temporal Network Analysis")

    st.markdown(
        """
        Analyze the temporal behavior of network KPIs
        and identify abnormal changes in individual cells.
        """
    )

    col1, col2 = st.columns(2)

    with col1:

        technology = st.selectbox(
            "Select Network Technology",
            sorted(df["network_type"].unique())
        )

    technology_data = df[
        df["network_type"] == technology
    ]

    with col2:

        cell_id = st.selectbox(
            "Select Cell ID",
            sorted(technology_data["cell_id"].unique())
        )

    cell_data = technology_data[
        technology_data["cell_id"] == cell_id
    ].sort_values("timestamp").copy()

    anomalies = cell_data[
        cell_data["is_anomaly"] == 1
    ]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Cell Measurements",
        f"{len(cell_data):,}"
    )

    col2.metric(
        "Anomaly Samples",
        f"{len(anomalies):,}"
    )

    col3.metric(
        "Anomaly Rate",
        f"{cell_data['is_anomaly'].mean():.2%}"
    )

    col4.metric(
        "Average SINR",
        f"{cell_data['sinr_db'].mean():.2f} dB"
    )

    st.divider()

    kpi_options = {
        "RSRP (dBm)": "rsrp_dbm",
        "RSRQ (dB)": "rsrq_db",
        "SINR (dB)": "sinr_db",
        "Downlink Throughput (Mbps)": "dl_throughput_mbps",
        "Latency (ms)": "latency_ms",
        "Network Load": "network_load"
    }

    selected_kpi = st.selectbox(
        "Select Network KPI",
        list(kpi_options.keys())
    )

    kpi = kpi_options[selected_kpi]

    window = st.slider(
        "Rolling Window (samples)",
        min_value=5,
        max_value=60,
        value=10,
        step=5
    )

    cell_data["rolling_mean"] = (
        cell_data[kpi]
        .rolling(window=window, min_periods=1)
        .mean()
    )

    fig = px.line(
        cell_data,
        x="timestamp",
        y=kpi,
        title=f"{selected_kpi} over Time - Cell {cell_id}",
        labels={
            "timestamp": "Time",
            kpi: selected_kpi
        }
    )

    fig.add_scatter(
        x=cell_data["timestamp"],
        y=cell_data["rolling_mean"],
        mode="lines",
        name="Rolling Mean",
        line=dict(color="orange", width=2)
    )

    anomaly_colors = {
        "congestion": "red",
        "interference": "purple",
        "coverage_loss": "green"
    }

    for anomaly_type, color in anomaly_colors.items():

        subset = anomalies[
            anomalies["anomaly_type"] == anomaly_type
        ]

        fig.add_scatter(
            x=subset["timestamp"],
            y=subset[kpi],
            mode="markers",
            name=anomaly_type,
            marker=dict(
                color=color,
                size=8,
                symbol="diamond"
            )
        )

    fig.update_layout(
        height=500,
        hovermode="x unified"
    )

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Anomaly markers represent synthetic ground-truth "
        "labels, not model predictions."
    )

    st.subheader("Temporal KPI Overview")

    selected_columns = [
        "rsrp_dbm",
        "rsrq_db",
        "sinr_db",
        "dl_throughput_mbps",
        "latency_ms",
        "network_load"
    ]

    for i in range(0, len(selected_columns), 2):

        columns = st.columns(2)

        for j, metric in enumerate(
            selected_columns[i:i + 2]
        ):

            with columns[j]:

                fig = px.line(
                    cell_data,
                    x="timestamp",
                    y=metric,
                    title=metric.replace("_", " ").upper()
                )

                fig.update_layout(height=300)

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

    st.subheader("Anomaly Events")

    if anomalies.empty:

        st.success(
            "No labeled anomalies in the selected cell."
        )

    else:

        st.dataframe(
            anomalies[
                [
                    "timestamp",
                    "anomaly_type",
                    "rsrp_dbm",
                    "rsrq_db",
                    "sinr_db",
                    "dl_throughput_mbps",
                    "latency_ms",
                    "network_load"
                ]
            ],
            width="stretch"
        )
elif page == "Anomaly Detection":

    st.header("Network Anomaly Detection")

    st.markdown(
        """
        Evaluate the Temporal Random Forest model
        and investigate detected network anomalies,
        false alarms and missed anomalies.
        """
    )

    predictions = load_anomaly_predictions()

    threshold = float(
        predictions["decision_threshold"].iloc[0]
    )

    # -----------------------------------
    # Global model performance
    # -----------------------------------

    y_true = predictions["is_anomaly"]
    y_pred = predictions["predicted_anomaly"]
    y_score = predictions["anomaly_probability"]

    st.subheader("Model Performance")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Accuracy",
        f"{accuracy_score(y_true, y_pred):.2%}"
    )

    col2.metric(
        "Precision",
        f"{precision_score(y_true, y_pred, zero_division=0):.2%}"
    )

    col3.metric(
        "Recall",
        f"{recall_score(y_true, y_pred, zero_division=0):.2%}"
    )

    col4.metric(
        "F1-Score",
        f"{f1_score(y_true, y_pred, zero_division=0):.4f}"
    )

    col5.metric(
        "ROC-AUC",
        f"{roc_auc_score(y_true, y_score):.4f}"
    )

    st.caption(
        f"Temporal Random Forest | "
        f"Test samples: {len(predictions):,} | "
        f"Decision threshold: {threshold:.2f}"
    )

    st.divider()

    # -----------------------------------
    # Confusion matrix
    # -----------------------------------

    col1, col2 = st.columns(2)

    with col1:

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

        fig = px.imshow(
            matrix,
            text_auto=True,
            x=["Normal", "Anomaly"],
            y=["Normal", "Anomaly"],
            color_continuous_scale="Blues",
            title="Confusion Matrix",
            labels={
                "x": "Predicted Label",
                "y": "True Label",
                "color": "Samples"
            }
        )

        fig.update_layout(height=400)

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with col2:

        status_counts = (
            predictions["prediction_status"]
            .value_counts()
            .reset_index()
        )

        status_counts.columns = [
            "Prediction Status",
            "Samples"
        ]

        fig = px.bar(
            status_counts,
            x="Prediction Status",
            y="Samples",
            color="Prediction Status",
            title="Prediction Outcome Distribution",
            color_discrete_map={
                "True Positive": "green",
                "True Negative": "steelblue",
                "False Positive": "orange",
                "False Negative": "red"
            }
        )

        fig.update_layout(
            height=400,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    # -----------------------------------
    # Cell selection
    # -----------------------------------

    st.subheader("Cell-Level Anomaly Investigation")

    col1, col2 = st.columns(2)

    with col1:

        technology = st.selectbox(
            "Select Network Technology",
            sorted(
                predictions["network_type"].unique()
            ),
            key="anomaly_technology"
        )

    technology_data = predictions[
        predictions["network_type"] == technology
    ]

    with col2:

        cell_id = st.selectbox(
            "Select Cell ID",
            sorted(
                technology_data["cell_id"].unique()
            ),
            key="anomaly_cell"
        )

    cell_data = technology_data[
        technology_data["cell_id"] == cell_id
    ].sort_values("timestamp").copy()

    # -----------------------------------
    # Cell-level metrics
    # -----------------------------------

    actual_anomalies = cell_data[
        cell_data["is_anomaly"] == 1
    ]

    detected_anomalies = cell_data[
        cell_data["predicted_anomaly"] == 1
    ]

    false_positives = cell_data[
        (cell_data["is_anomaly"] == 0)
        & (cell_data["predicted_anomaly"] == 1)
    ]

    false_negatives = cell_data[
        (cell_data["is_anomaly"] == 1)
        & (cell_data["predicted_anomaly"] == 0)
    ]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Actual Anomalies",
        len(actual_anomalies)
    )

    col2.metric(
        "Predicted Anomalies",
        len(detected_anomalies)
    )

    col3.metric(
        "False Alarms",
        len(false_positives)
    )

    col4.metric(
        "Missed Anomalies",
        len(false_negatives)
    )

    # -----------------------------------
    # Anomaly probability over time
    # -----------------------------------

    fig = px.line(
        cell_data,
        x="timestamp",
        y="anomaly_probability",
        title=f"Anomaly Probability - Cell {cell_id}",
        labels={
            "timestamp": "Time",
            "anomaly_probability": "Anomaly Probability"
        }
    )

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Threshold = {threshold:.2f}"
    )

    status_colors = {
        "True Positive": "green",
        "False Positive": "orange",
        "False Negative": "red"
    }

    for status, color in status_colors.items():

        subset = cell_data[
            cell_data["prediction_status"] == status
        ]

        fig.add_scatter(
            x=subset["timestamp"],
            y=subset["anomaly_probability"],
            mode="markers",
            name=status,
            marker=dict(
                color=color,
                size=9,
                symbol="diamond"
            )
        )

    fig.update_layout(
        height=500,
        hovermode="x unified",
        yaxis_range=[-0.05, 1.05]
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    # -----------------------------------
    # Ground truth vs model predictions
    # -----------------------------------

    st.subheader("Ground Truth vs Model Predictions")

    fig = px.line(
        cell_data,
        x="timestamp",
        y=[
            "is_anomaly",
            "predicted_anomaly"
        ],
        title="Actual vs Predicted Anomalies",
        labels={
            "timestamp": "Time",
            "value": "Anomaly Status",
            "variable": "Label"
        }
    )

    fig.update_traces(
        line_shape="hv"
    )

    fig.update_layout(
        height=350,
        yaxis=dict(
            tickvals=[0, 1],
            ticktext=["Normal", "Anomaly"]
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "Ground truth represents synthetic labels. "
        "Predictions are generated by the trained model."
    )

    # -----------------------------------
    # Prediction investigation table
    # -----------------------------------

    st.subheader("Prediction Investigation")

    selected_status = st.multiselect(
        "Filter Prediction Status",
        options=sorted(
            cell_data["prediction_status"].unique()
        ),
        default=sorted(
            cell_data["prediction_status"].unique()
        )
    )

    filtered_predictions = cell_data[
        cell_data["prediction_status"].isin(
            selected_status
        )
    ]

    st.dataframe(
        filtered_predictions[
            [
                "timestamp",
                "network_type",
                "cell_id",
                "anomaly_type",
                "anomaly_probability",
                "is_anomaly",
                "predicted_anomaly",
                "prediction_status",
                "rsrp_dbm",
                "sinr_db",
                "network_load",
                "dl_throughput_mbps",
                "latency_ms"
            ]
        ],
        width="stretch",
        hide_index=True
    )

    st.download_button(
        label="Download Selected Predictions",
        data=filtered_predictions.to_csv(index=False),
        file_name=f"cell_{cell_id}_predictions.csv",
        mime="text/csv"
    )


elif page == "LTE vs 5G Comparison":

    st.header("LTE vs 5G NR Performance Comparison")

    st.markdown(
        """
        Compare radio signal quality, throughput,
        latency, spectral efficiency and network
        reliability across LTE and 5G NR.
        """
    )

    comparison_data = df.copy()

    comparison_data["spectral_efficiency"] = (
        comparison_data["dl_throughput_mbps"]
        / comparison_data["bandwidth_mhz"]
    )

    comparison_data["theoretical_capacity"] = (
        comparison_data["bandwidth_mhz"]
        * (
            1 + 10 ** (
                comparison_data["sinr_db"] / 10
            )
        ).apply(np.log2)
    )

    comparison_data["capacity_utilization"] = (
        comparison_data["dl_throughput_mbps"]
        / comparison_data["theoretical_capacity"]
    )

    # -----------------------------------
    # Network load filter
    # -----------------------------------

    load_range = st.slider(
        "Network Load Range",
        min_value=0.0,
        max_value=1.0,
        value=(0.0, 1.0),
        step=0.05
    )

    filtered = comparison_data[
        comparison_data["network_load"].between(
            load_range[0],
            load_range[1]
        )
    ].copy()

    if filtered.empty:

        st.warning(
            "No measurements in the selected load range."
        )

        st.stop()

    # -----------------------------------
    # Technology summary
    # -----------------------------------

    st.subheader("Technology Performance Summary")

    summary = filtered.groupby("network_type").agg(
        Samples=("cell_id", "size"),
        Bandwidth_MHz=("bandwidth_mhz", "mean"),
        RSRP_dBm=("rsrp_dbm", "mean"),
        RSRQ_dB=("rsrq_db", "mean"),
        SINR_dB=("sinr_db", "mean"),
        Throughput_Mbps=("dl_throughput_mbps", "mean"),
        Latency_ms=("latency_ms", "mean"),
        Network_Load=("network_load", "mean"),
        Spectral_Efficiency=("spectral_efficiency", "mean"),
        Capacity_Utilization=("capacity_utilization", "mean"),
        Anomaly_Rate=("is_anomaly", "mean")
    )

    st.dataframe(
        summary.style.format({
            "Samples": "{:,.0f}",
            "Bandwidth_MHz": "{:.1f}",
            "RSRP_dBm": "{:.2f}",
            "RSRQ_dB": "{:.2f}",
            "SINR_dB": "{:.2f}",
            "Throughput_Mbps": "{:.2f}",
            "Latency_ms": "{:.2f}",
            "Network_Load": "{:.2%}",
            "Spectral_Efficiency": "{:.2f}",
            "Capacity_Utilization": "{:.2%}",
            "Anomaly_Rate": "{:.2%}"
        }),
        width="stretch"
    )

    st.divider()

    # -----------------------------------
    # KPI distributions
    # -----------------------------------

    st.subheader("Radio and Network KPI Distributions")

    metrics = {
        "rsrp_dbm": "RSRP (dBm)",
        "rsrq_db": "RSRQ (dB)",
        "sinr_db": "SINR (dB)",
        "dl_throughput_mbps": "Downlink Throughput (Mbps)",
        "latency_ms": "Latency (ms)",
        "network_load": "Network Load",
        "spectral_efficiency": "Spectral Efficiency (bit/s/Hz)",
        "capacity_utilization": "Capacity Utilization"
    }

    metric_items = list(metrics.items())

    for i in range(0, len(metric_items), 2):

        columns = st.columns(2)

        for j, (metric, label) in enumerate(
            metric_items[i:i + 2]
        ):

            with columns[j]:

                fig = px.box(
                    filtered,
                    x="network_type",
                    y=metric,
                    color="network_type",
                    title=label,
                    points=False,
                    labels={
                        "network_type": "Technology",
                        metric: label
                    },
                    color_discrete_map={
                        "LTE": "steelblue",
                        "5G NR": "darkorange"
                    }
                )

                fig.update_layout(
                    height=350,
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

    st.divider()

    # -----------------------------------
    # SINR and spectral efficiency
    # -----------------------------------

    st.subheader("Radio Efficiency Analysis")

    fig = px.scatter(
        filtered,
        x="sinr_db",
        y="spectral_efficiency",
        color="network_type",
        hover_data=[
            "bandwidth_mhz",
            "network_load",
            "dl_throughput_mbps"
        ],
        opacity=0.4,
        title="SINR vs Spectral Efficiency",
        labels={
            "sinr_db": "SINR (dB)",
            "spectral_efficiency": "Spectral Efficiency (bit/s/Hz)",
            "network_type": "Technology"
        }
    )

    fig.update_layout(height=450)

    st.plotly_chart(fig, width="stretch")

    # -----------------------------------
    # Network load vs throughput
    # -----------------------------------

    col1, col2 = st.columns(2)

    with col1:

        fig = px.scatter(
            filtered,
            x="network_load",
            y="dl_throughput_mbps",
            color="network_type",
            opacity=0.4,
            title="Network Load vs Throughput"
        )

        st.plotly_chart(fig, width="stretch")

    with col2:

        fig = px.scatter(
            filtered,
            x="network_load",
            y="latency_ms",
            color="network_type",
            opacity=0.4,
            title="Network Load vs Latency"
        )

        st.plotly_chart(fig, width="stretch")

    st.divider()

    # -----------------------------------
    # Network reliability
    # -----------------------------------

    st.subheader("Network Reliability Comparison")

    anomaly_distribution = (
        filtered.groupby(
            ["network_type", "anomaly_type"]
        )
        .size()
        .reset_index(name="Samples")
    )

    anomaly_distribution["Rate"] = (
        anomaly_distribution["Samples"]
        / anomaly_distribution.groupby(
            "network_type"
        )["Samples"].transform("sum")
    )

    anomaly_only = anomaly_distribution[
        anomaly_distribution["anomaly_type"] != "normal"
    ]

    fig = px.bar(
        anomaly_only,
        x="anomaly_type",
        y="Rate",
        color="network_type",
        barmode="group",
        title="Anomaly Rate by Technology",
        labels={
            "anomaly_type": "Anomaly Type",
            "network_type": "Technology",
            "Rate": "Anomaly Rate"
        }
    )

    fig.update_yaxes(tickformat=".1%")

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Anomaly rates are based on synthetic "
        "ground-truth labels, not model predictions."
    )

    # -----------------------------------
    # Engineering interpretation
    # -----------------------------------

    st.subheader("Engineering Considerations")

    st.markdown(
        """
        - Throughput depends on bandwidth, SINR
          and network load.
        - Spectral efficiency enables bandwidth-normalized
          performance comparison.
        - Shannon capacity provides an idealized
          theoretical reference.
        - Higher network load may increase latency
          and reduce available throughput.
        - Synthetic results do not establish the
          real-world superiority of either technology.
        """
    )

    st.download_button(
        label="Download Technology Comparison",
        data=summary.to_csv(),
        file_name="lte_vs_5g_comparison.csv",
        mime="text/csv"
    )

elif page == "Model Comparison":

    st.header("Machine Learning Model Comparison")

    st.markdown(
        """
        Compare supervised and unsupervised anomaly
        detection models using static and temporal
        network features.
        """
    )

    comparison = pd.read_csv(
        RESULTS_PATH / "temporal_model_comparison.csv"
    )

    detection = pd.read_csv(
        RESULTS_PATH / "temporal_detection_rates.csv"
    )

    feature_colors = {
        "Static": "steelblue",
        "Temporal": "darkorange"
    }

    # -----------------------------------
    # Best performing model
    # -----------------------------------

    best = comparison.loc[
        comparison["F1-Score"].idxmax()
    ]

    st.subheader("Best Observed Test Performance")

    st.caption(
        f"{best['Model']} | "
        f"{best['Feature Set']} Features"
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Accuracy",
        f"{best['Accuracy']:.2%}"
    )

    col2.metric(
        "Precision",
        f"{best['Precision']:.2%}"
    )

    col3.metric(
        "Recall",
        f"{best['Recall']:.2%}"
    )

    col4.metric(
        "F1-Score",
        f"{best['F1-Score']:.4f}"
    )

    col5.metric(
        "ROC-AUC",
        f"{best['ROC-AUC']:.4f}"
    )

    st.divider()

    # -----------------------------------
    # Performance comparison
    # -----------------------------------

    st.subheader("Model Performance Analysis")

    selected_metric = st.selectbox(
        "Select Evaluation Metric",
        [
            "F1-Score",
            "Precision",
            "Recall",
            "ROC-AUC",
            "Accuracy"
        ]
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=selected_metric,
        color="Feature Set",
        barmode="group",
        text_auto=".3f",
        color_discrete_map=feature_colors,
        title=f"Model Comparison: {selected_metric}"
    )

    fig.update_yaxes(range=[0, 1.08])

    fig.update_layout(height=450)

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.subheader("Complete Evaluation Results")

    numeric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC",
        "Threshold"
    ]

    st.dataframe(
        comparison.style.format({
            column: "{:.4f}"
            for column in numeric_columns
        }),
        width="stretch",
        hide_index=True
    )

    st.divider()

    # -----------------------------------
    # Temporal feature improvement
    # -----------------------------------

    st.subheader("Impact of Temporal Feature Engineering")

    improvement = comparison.pivot(
        index="Model",
        columns="Feature Set",
        values="F1-Score"
    ).reset_index()

    improvement["F1 Improvement"] = (
        improvement["Temporal"]
        - improvement["Static"]
    )

    improvement["Relative Improvement (%)"] = (
        improvement["F1 Improvement"]
        / improvement["Static"]
        * 100
    )

    fig = px.bar(
        improvement,
        x="Model",
        y="F1 Improvement",
        color="Model",
        text_auto=".3f",
        title="Absolute F1-Score Improvement"
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray"
    )

    fig.update_layout(
        showlegend=False,
        height=400
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.dataframe(
        improvement.style.format({
            "Static": "{:.4f}",
            "Temporal": "{:.4f}",
            "F1 Improvement": "{:+.4f}",
            "Relative Improvement (%)": "{:+.2f}%"
        }),
        width="stretch",
        hide_index=True
    )

    st.divider()

    # -----------------------------------
    # Detection by anomaly type
    # -----------------------------------

    st.subheader("Anomaly-Specific Detection Performance")

    anomaly_types = sorted(
        detection.loc[
            detection["Anomaly Type"] != "normal",
            "Anomaly Type"
        ].unique()
    )

    selected_anomaly = st.selectbox(
        "Select Anomaly Type",
        anomaly_types
    )

    anomaly_results = detection[
        detection["Anomaly Type"] == selected_anomaly
    ]

    fig = px.bar(
        anomaly_results,
        x="Model",
        y="Detection Rate",
        color="Feature Set",
        barmode="group",
        text_auto=".1%",
        color_discrete_map=feature_colors,
        title=f"Detection Rate: {selected_anomaly}"
    )

    fig.update_yaxes(
        range=[0, 1.08],
        tickformat=".0%"
    )

    fig.update_layout(height=450)

    st.plotly_chart(
        fig,
        width="stretch"
    )

    # -----------------------------------
    # False positive comparison
    # -----------------------------------

    st.subheader("False Alarm Analysis")

    normal_results = detection[
        detection["Anomaly Type"] == "normal"
    ]

    fig = px.bar(
        normal_results,
        x="Model",
        y="Detection Rate",
        color="Feature Set",
        barmode="group",
        text_auto=".1%",
        color_discrete_map=feature_colors,
        title="False Positive Rate by Model"
    )

    fig.update_yaxes(
        tickformat=".1%"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "False positive rate is the proportion of "
        "normal samples incorrectly classified "
        "as anomalies."
    )

    st.divider()

    # -----------------------------------
    # Experimental methodology
    # -----------------------------------

    st.subheader("Experimental Methodology")

    st.markdown(
        """
        - Chronological training, validation and test split.
        - Temporal gap between data partitions.
        - Feature scaling fitted on training data only.
        - Decision thresholds optimized on validation data.
        - Final performance evaluated on held-out test data.
        - Random Forest uses supervised learning.
        - Isolation Forest and Local Outlier Factor
          use unsupervised model fitting.
        - All model thresholds use labeled validation data.
        - Results are based on synthetic network measurements.
        """
    )

    st.info(
        "Temporal features can improve anomaly detection "
        "by capturing changes in network behavior. "
        "However, their effectiveness depends on the "
        "learning algorithm and anomaly type."
    )

    st.download_button(
        label="Download Model Comparison",
        data=comparison.to_csv(index=False),
        file_name="model_comparison.csv",
        mime="text/csv"
    )

elif page == "Root Cause Classification":

    st.header("Network Root Cause Classification")

    st.markdown(
        """
        Identify network conditions using a multi-class
        Temporal Random Forest classifier and investigate
        congestion, interference and coverage loss.
        """
    )

    predictions = pd.read_csv(
        RESULTS_PATH / "root_cause_predictions.csv",
        parse_dates=["timestamp"]
    )

    metrics = pd.read_csv(
        RESULTS_PATH / "root_cause_metrics.csv"
    ).iloc[0]

    report = pd.read_csv(
        RESULTS_PATH / "root_cause_classification_report.csv",
        index_col=0
    )

    optimization = pd.read_csv(
        RESULTS_PATH / "root_cause_optimization.csv"
    )

    classes = [
        "normal",
        "congestion",
        "interference",
        "coverage_loss"
    ]

    display_labels = [
        "Normal",
        "Congestion",
        "Interference",
        "Coverage Loss"
    ]

    class_colors = {
        "normal": "steelblue",
        "congestion": "darkorange",
        "interference": "purple",
        "coverage_loss": "red"
    }

    # -----------------------------------
    # Global classification performance
    # -----------------------------------

    st.subheader("Classification Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    col2.metric(
        "Balanced Accuracy",
        f"{metrics['balanced_accuracy']:.2%}"
    )

    col3.metric(
        "Macro F1-Score",
        f"{metrics['macro_f1']:.4f}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Macro Precision",
        f"{metrics['macro_precision']:.2%}"
    )

    col2.metric(
        "Macro Recall",
        f"{metrics['macro_recall']:.2%}"
    )

    col3.metric(
        "Weighted F1-Score",
        f"{metrics['weighted_f1']:.4f}"
    )

    st.caption(
        f"Multi-class Temporal Random Forest | "
        f"Test samples: {len(predictions):,}"
    )

    st.divider()

    # -----------------------------------
    # Confusion matrices
    # -----------------------------------

    st.subheader("Classification Error Analysis")

    col1, col2 = st.columns(2)

    with col1:

        matrix = confusion_matrix(
            predictions["anomaly_type"],
            predictions["predicted_root_cause"],
            labels=classes
        )

        fig = px.imshow(
            matrix,
            text_auto=True,
            x=display_labels,
            y=display_labels,
            color_continuous_scale="Blues",
            title="Confusion Matrix",
            labels={
                "x": "Predicted Condition",
                "y": "Actual Condition",
                "color": "Samples"
            }
        )

        fig.update_layout(height=450)

        st.plotly_chart(fig, width="stretch")

    with col2:

        normalized_matrix = confusion_matrix(
            predictions["anomaly_type"],
            predictions["predicted_root_cause"],
            labels=classes,
            normalize="true"
        )

        fig = px.imshow(
            normalized_matrix,
            text_auto=".1%",
            x=display_labels,
            y=display_labels,
            color_continuous_scale="Blues",
            zmin=0,
            zmax=1,
            title="Normalized Confusion Matrix",
            labels={
                "x": "Predicted Condition",
                "y": "Actual Condition",
                "color": "Proportion"
            }
        )

        fig.update_layout(height=450)

        st.plotly_chart(fig, width="stretch")

    st.divider()

    # -----------------------------------
    # Per-class performance
    # -----------------------------------

    st.subheader("Per-Class Performance")

    class_report = report.loc[
        display_labels,
        ["precision", "recall", "f1-score", "support"]
    ].copy()

    chart_data = (
        class_report[
            ["precision", "recall", "f1-score"]
        ]
        .rename_axis("Network Condition")
        .reset_index()
        .melt(
            id_vars="Network Condition",
            var_name="Metric",
            value_name="Score"
        )
    )

    fig = px.bar(
        chart_data,
        x="Network Condition",
        y="Score",
        color="Metric",
        barmode="group",
        text_auto=".3f",
        title="Precision, Recall and F1-Score by Class"
    )

    fig.update_yaxes(range=[0, 1.08])

    fig.update_layout(height=450)

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        class_report.style.format({
            "precision": "{:.4f}",
            "recall": "{:.4f}",
            "f1-score": "{:.4f}",
            "support": "{:.0f}"
        }),
        width="stretch"
    )

    st.caption(
        "Macro F1 gives equal weight to all classes, "
        "including less frequent network conditions."
    )

    st.divider()

    # -----------------------------------
    # Cell-level investigation
    # -----------------------------------

    st.subheader("Cell-Level Root Cause Investigation")

    col1, col2 = st.columns(2)

    with col1:

        technology = st.selectbox(
            "Select Network Technology",
            sorted(
                predictions["network_type"].unique()
            ),
            key="root_cause_technology"
        )

    technology_data = predictions[
        predictions["network_type"] == technology
    ]

    with col2:

        cell_id = st.selectbox(
            "Select Cell ID",
            sorted(
                technology_data["cell_id"].unique()
            ),
            key="root_cause_cell"
        )

    cell_data = technology_data[
        technology_data["cell_id"] == cell_id
    ].sort_values("timestamp").copy()

    cell_data["correct_prediction"] = (
        cell_data["anomaly_type"]
        == cell_data["predicted_root_cause"]
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Test Samples",
        len(cell_data)
    )

    col2.metric(
        "Classification Accuracy",
        f"{cell_data['correct_prediction'].mean():.2%}"
    )

    col3.metric(
        "Misclassified Samples",
        int((~cell_data["correct_prediction"]).sum())
    )

    col4.metric(
        "Mean Prediction Confidence",
        f"{cell_data['prediction_confidence'].mean():.2%}"
    )

    # -----------------------------------
    # Actual vs predicted conditions
    # -----------------------------------

    timeline = cell_data.melt(
        id_vars=["timestamp"],
        value_vars=[
            "anomaly_type",
            "predicted_root_cause"
        ],
        var_name="Source",
        value_name="Network Condition"
    )

    timeline["Source"] = timeline["Source"].replace({
        "anomaly_type": "Ground Truth",
        "predicted_root_cause": "Model Prediction"
    })

    fig = px.scatter(
        timeline,
        x="timestamp",
        y="Source",
        color="Network Condition",
        color_discrete_map=class_colors,
        title=f"Actual vs Predicted Conditions - Cell {cell_id}"
    )

    fig.update_traces(marker=dict(size=7))

    fig.update_layout(height=350)

    st.plotly_chart(fig, width="stretch")

    # -----------------------------------
    # Class probabilities
    # -----------------------------------

    st.subheader("Root Cause Probability Analysis")

    probability_columns = [
        f"probability_{class_name}"
        for class_name in classes
        if f"probability_{class_name}" in cell_data.columns
    ]

    probability_data = cell_data.melt(
        id_vars=["timestamp"],
        value_vars=probability_columns,
        var_name="Network Condition",
        value_name="Probability"
    )

    probability_data["Network Condition"] = (
        probability_data["Network Condition"]
        .str.replace("probability_", "", regex=False)
    )

    fig = px.line(
        probability_data,
        x="timestamp",
        y="Probability",
        color="Network Condition",
        color_discrete_map=class_colors,
        title=f"Class Probabilities over Time - Cell {cell_id}"
    )

    fig.update_yaxes(
        range=[0, 1.05],
        tickformat=".0%"
    )

    fig.update_layout(
        height=450,
        hovermode="x unified"
    )

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Random Forest probability estimates are not "
        "necessarily calibrated confidence probabilities."
    )

    # -----------------------------------
    # Prediction confidence
    # -----------------------------------

    fig = px.line(
        cell_data,
        x="timestamp",
        y="prediction_confidence",
        title="Prediction Confidence over Time"
    )

    incorrect = cell_data[
        ~cell_data["correct_prediction"]
    ]

    fig.add_scatter(
        x=incorrect["timestamp"],
        y=incorrect["prediction_confidence"],
        mode="markers",
        name="Incorrect Classification",
        marker=dict(
            color="red",
            size=9,
            symbol="diamond"
        )
    )

    fig.update_yaxes(
        range=[0, 1.05],
        tickformat=".0%"
    )

    fig.update_layout(height=350)

    st.plotly_chart(fig, width="stretch")

    st.divider()

    # -----------------------------------
    # Prediction investigation
    # -----------------------------------

    st.subheader("Root Cause Prediction Investigation")

    prediction_filter = st.selectbox(
        "Filter Predictions",
        [
            "All Samples",
            "Incorrect Classifications",
            "Correct Classifications",
            "Predicted Anomalies"
        ]
    )

    filtered = cell_data.copy()

    if prediction_filter == "Incorrect Classifications":

        filtered = filtered[
            ~filtered["correct_prediction"]
        ]

    elif prediction_filter == "Correct Classifications":

        filtered = filtered[
            filtered["correct_prediction"]
        ]

    elif prediction_filter == "Predicted Anomalies":

        filtered = filtered[
            filtered["predicted_root_cause"] != "normal"
        ]

    st.dataframe(
        filtered[
            [
                "timestamp",
                "anomaly_type",
                "predicted_root_cause",
                "prediction_confidence",
                "rsrp_dbm",
                "rsrq_db",
                "sinr_db",
                "network_load",
                "dl_throughput_mbps",
                "latency_ms"
            ]
        ],
        width="stretch",
        hide_index=True
    )

    st.download_button(
        label="Download Root Cause Predictions",
        data=filtered.to_csv(index=False),
        file_name=f"cell_{cell_id}_root_cause.csv",
        mime="text/csv"
    )

    st.divider()

    # -----------------------------------
    # Hyperparameter optimization
    # -----------------------------------

    st.subheader("Hyperparameter Optimization")

    optimization["Configuration"] = (
        "Trees="
        + optimization["n_estimators"].astype(str)
        + " | Depth="
        + optimization["max_depth"].astype("string").fillna("None")
        + " | Leaf="
        + optimization["min_samples_leaf"].astype(str)
    )

    optimization = optimization.sort_values(
        "validation_macro_f1",
        ascending=False
    )

    best_configuration = optimization.iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Best Validation Macro F1",
        f"{best_configuration['validation_macro_f1']:.4f}"
    )

    col2.metric(
        "Number of Trees",
        int(best_configuration["n_estimators"])
    )

    col3.metric(
        "Maximum Depth",
        str(best_configuration["max_depth"])
        if pd.notna(best_configuration["max_depth"])
        else "None"
    )

    col4.metric(
        "Minimum Samples per Leaf",
        int(best_configuration["min_samples_leaf"])
    )

    fig = px.bar(
        optimization,
        x="validation_macro_f1",
        y="Configuration",
        orientation="h",
        text_auto=".4f",
        title="Validation Performance by Configuration"
    )

    fig.update_yaxes(autorange="reversed")

    fig.update_xaxes(range=[0, 1.08])

    fig.update_layout(height=650)

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        optimization,
        width="stretch",
        hide_index=True
    )

    st.divider()

    # -----------------------------------
    # Engineering interpretation
    # -----------------------------------

    st.subheader("Engineering Interpretation")

    st.markdown(
        """
        - **Congestion:** High network load may reduce
          available throughput and increase latency.

        - **Interference:** Degraded SINR and RSRQ may
          indicate increased interference.

        - **Coverage Loss:** Reduced RSRP and deteriorating
          radio quality may indicate weak coverage.

        - **Normal:** Measurements are classified as
          normal network operation.

        - Temporal features capture changes in network
          behavior beyond individual KPI measurements.

        - Hyperparameters are selected using validation
          macro F1-score, not test performance.
        """
    )

    st.info(
        "Root cause classification identifies learned "
        "network-condition patterns. It does not establish "
        "physical causality. Results are based on synthetic "
        "network measurements."
    )


elif page == "Explainable AI":

    st.header("Explainable AI for Network Anomaly Detection")

    st.markdown(
        """
        Understand how the Temporal Random Forest model
        identifies abnormal network conditions using
        feature importance, permutation importance
        and SHAP explanations.
        """
    )

    st.caption(
        "Explanations refer to the binary anomaly detection "
        "model, not the multi-class root cause classifier."
    )

    required_files = [
        "feature_importance.csv",
        "permutation_importance.csv",
        "shap_importance.csv",
        "shap_summary.png"
    ]

    missing_files = [
        name for name in required_files
        if not (RESULTS_PATH / name).exists()
    ]

    if missing_files:

        st.error(
            "Missing explainability results: "
            + ", ".join(missing_files)
        )

        st.info(
            "Run src/explain_model.py to generate "
            "the required results."
        )

        st.stop()

    # -----------------------------------
    # Load explainability results
    # -----------------------------------

    importance = pd.read_csv(
        RESULTS_PATH / "feature_importance.csv"
    )

    permutation = pd.read_csv(
        RESULTS_PATH / "permutation_importance.csv"
    )

    shap_importance = pd.read_csv(
        RESULTS_PATH / "shap_importance.csv"
    )

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    permutation = permutation.sort_values(
        "Importance",
        ascending=False
    )

    shap_importance = shap_importance.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    # -----------------------------------
    # Explainability overview
    # -----------------------------------

    st.subheader("Explainability Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Features",
        len(importance)
    )

    col2.metric(
        "Top Random Forest Feature",
        importance.iloc[0]["Feature"]
    )

    col3.metric(
        "Top Permutation Feature",
        permutation.iloc[0]["Feature"]
    )

    col4.metric(
        "Top SHAP Feature",
        shap_importance.iloc[0]["Feature"]
    )

    st.divider()

    top_n = st.slider(
        "Number of Features to Display",
        min_value=1,
        max_value=min(30, len(importance)),
        value=min(15, len(importance))
    )

    # -----------------------------------
    # Random Forest feature importance
    # -----------------------------------

    st.subheader("Random Forest Feature Importance")

    st.markdown(
        """
        Impurity-based feature importance measures
        how much each feature contributes to reducing
        impurity across the decision trees.
        """
    )

    fig = px.bar(
        importance.head(top_n),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Random Forest Feature Ranking",
        color_discrete_sequence=["steelblue"]
    )

    fig.update_yaxes(autorange="reversed")

    fig.update_layout(
        height=max(450, top_n * 32)
    )

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Impurity-based importance may favor continuous "
        "features and can distribute importance across "
        "correlated variables."
    )

    st.divider()

    # -----------------------------------
    # Permutation importance
    # -----------------------------------

    st.subheader("Permutation Importance")

    st.markdown(
        """
        Permutation importance measures the change
        in test-set F1-score when individual feature
        values are randomly shuffled.
        """
    )

    fig = px.bar(
        permutation.head(top_n),
        x="Importance",
        y="Feature",
        error_x="Std",
        orientation="h",
        title="Permutation Importance - F1-Score Impact",
        color_discrete_sequence=["darkorange"],
        labels={
            "Importance": "Decrease in F1-Score"
        }
    )

    fig.update_yaxes(autorange="reversed")

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="gray"
    )

    fig.update_layout(
        height=max(450, top_n * 32)
    )

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Error bars represent the standard deviation "
        "across five permutation repetitions. "
        "Negative importance values are possible."
    )

    st.divider()

    # -----------------------------------
    # SHAP global importance
    # -----------------------------------

    st.subheader("SHAP Global Feature Importance")

    st.markdown(
        """
        SHAP values quantify how individual features
        contribute to model predictions relative
        to a baseline model output.
        """
    )

    fig = px.bar(
        shap_importance.head(top_n),
        x="Mean_Absolute_SHAP",
        y="Feature",
        orientation="h",
        title="Global SHAP Feature Ranking",
        color_discrete_sequence=["purple"],
        labels={
            "Mean_Absolute_SHAP": "Mean Absolute SHAP Value"
        }
    )

    fig.update_yaxes(autorange="reversed")

    fig.update_layout(
        height=max(450, top_n * 32)
    )

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "SHAP importance is calculated using up to "
        "500 randomly selected held-out test samples."
    )

    # -----------------------------------
    # SHAP summary plot
    # -----------------------------------

    st.subheader("SHAP Summary Plot")

    st.image(
        str(RESULTS_PATH / "shap_summary.png"),
        width="stretch"
    )

    st.markdown(
        """
        - Each point represents a test sample.
        - Positive SHAP values increase the anomaly
          class output relative to the baseline.
        - Negative SHAP values decrease the anomaly
          class output.
        - Color represents the original feature value,
          from low to high.
        - Features are ranked by mean absolute
          SHAP contribution.
        """
    )

    st.divider()

    # -----------------------------------
    # Static vs temporal features
    # -----------------------------------

    st.subheader("Static vs Temporal Feature Contributions")

    temporal_suffixes = (
        "_change",
        "_rolling_mean",
        "_rolling_std",
        "_deviation"
    )

    shap_grouped = shap_importance.copy()

    shap_grouped["Feature Type"] = (
        shap_grouped["Feature"].apply(
            lambda feature: "Temporal"
            if feature.endswith(temporal_suffixes)
            else "Static"
        )
    )

    contribution = (
        shap_grouped.groupby("Feature Type")
        ["Mean_Absolute_SHAP"]
        .sum()
        .reset_index()
    )

    total_contribution = (
        contribution["Mean_Absolute_SHAP"].sum()
    )

    contribution["Contribution Share"] = (
        contribution["Mean_Absolute_SHAP"]
        / total_contribution
        if total_contribution > 0
        else 0.0
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            contribution,
            names="Feature Type",
            values="Mean_Absolute_SHAP",
            title="Aggregated SHAP Importance by Feature Type",
            hole=0.4,
            color="Feature Type",
            color_discrete_map={
                "Static": "steelblue",
                "Temporal": "darkorange"
            }
        )

        st.plotly_chart(fig, width="stretch")

    with col2:

        fig = px.bar(
            shap_grouped.head(top_n),
            x="Mean_Absolute_SHAP",
            y="Feature",
            color="Feature Type",
            orientation="h",
            title="Static and Temporal Feature Ranking",
            color_discrete_map={
                "Static": "steelblue",
                "Temporal": "darkorange"
            }
        )

        fig.update_yaxes(autorange="reversed")

        fig.update_layout(
            height=max(450, top_n * 30)
        )

        st.plotly_chart(fig, width="stretch")

    st.dataframe(
        contribution,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Contribution shares are based on summed mean "
        "absolute SHAP values. They depend on the number "
        "of features in each group and do not establish "
        "independent causal effects."
    )

    st.divider()

    # -----------------------------------
    # Local SHAP explanation
    # -----------------------------------

    st.subheader("Local SHAP Explanation")

    st.markdown(
        """
        The waterfall plot explains an individual
        correctly detected anomaly selected from
        the test dataset.
        """
    )

    waterfall_path = (
        RESULTS_PATH / "shap_waterfall.png"
    )

    if waterfall_path.exists():

        st.image(
            str(waterfall_path),
            width="stretch"
        )

        st.markdown(
            """
            - E[f(X)] represents the baseline model output.
            - Red contributions increase the anomaly output.
            - Blue contributions decrease the anomaly output.
            - f(x) represents the final explained model output.
            """
        )

        st.caption(
            "The example is the correctly detected anomaly "
            "with the highest predicted anomaly probability. "
            "It is not necessarily representative of all "
            "network anomalies."
        )

    else:

        st.warning(
            "No SHAP waterfall plot is available."
        )

    st.divider()

    # -----------------------------------
    # Compare explanation methods
    # -----------------------------------

    st.subheader("Comparison of Explainability Methods")

    comparison = importance.rename(
        columns={
            "Importance": "RF Importance"
        }
    ).merge(
        permutation.rename(
            columns={
                "Importance": "Permutation Importance",
                "Std": "Permutation Std"
            }
        ),
        on="Feature",
        how="inner"
    ).merge(
        shap_importance,
        on="Feature",
        how="inner"
    )

    comparison["RF Rank"] = (
        comparison["RF Importance"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    comparison["Permutation Rank"] = (
        comparison["Permutation Importance"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    comparison["SHAP Rank"] = (
        comparison["Mean_Absolute_SHAP"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    comparison = comparison.sort_values(
        "SHAP Rank"
    )

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "The three methods measure different aspects "
        "of feature importance. Their raw importance "
        "values are not directly comparable."
    )

    st.download_button(
        label="Download Explainability Results",
        data=comparison.to_csv(index=False),
        file_name="explainability_comparison.csv",
        mime="text/csv"
    )

    st.divider()

    # -----------------------------------
    # Telecom engineering interpretation
    # -----------------------------------

    st.subheader("Telecommunications Engineering Interpretation")

    st.markdown(
        """
        **RSRP**

        Indicates received reference signal power.
        Low RSRP may indicate weak radio coverage.

        **RSRQ and SINR**

        Describe radio signal quality and may help
        identify interference-related degradation.

        **Network Load**

        High resource utilization may contribute
        to congestion and reduced available throughput.

        **Throughput and Latency**

        Reflect service performance and may reveal
        degraded network conditions.

        **Spectral Efficiency**

        Measures throughput relative to bandwidth.

        **Capacity Utilization**

        Compares achieved throughput with an
        idealized theoretical capacity reference.

        **Temporal Features**

        Rolling statistics, deviations and changes
        help capture evolving network behavior
        beyond individual measurements.
        """
    )

    st.info(
        "Explainable AI describes learned model behavior. "
        "Feature importance and SHAP contributions do not "
        "prove physical causality. All results are based "
        "on synthetic LTE and 5G NR network measurements."
    )


else:

    st.header(page)

    st.info("This section will be implemented next.")

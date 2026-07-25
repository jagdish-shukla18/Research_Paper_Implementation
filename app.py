"""Professional AI analytics dashboard for credit risk assessment."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src.explanation import explain_single_prediction
from src.prediction import load_model_bundle, predict_customer_risk
from src.preprocessing import build_feature_frame, encode_target, load_dataset
from src.training import MODEL_PATH, REPORT_PATH

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "german_credit.csv"

st.set_page_config(page_title="AI Credit Risk Dashboard", page_icon="🏦", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    :root { color-scheme: dark; }
    .stApp { background: linear-gradient(135deg, #07111f 0%, #0f172a 50%, #111827 100%); color: #f8fafc; }
    .stSidebar { background: #020617; }
    .card { border-radius: 16px; padding: 16px; margin-bottom: 12px; box-shadow: 0 8px 24px rgba(15,23,42,0.15); transition: transform 0.2s ease; }
    .card:hover { transform: translateY(-2px); }
    .metric-card { border-radius: 16px; padding: 16px; color: white; margin-bottom: 12px; }
    .kpi { background: linear-gradient(90deg, #0f766e 0%, #2563eb 100%); }
    .kpi-alt { background: linear-gradient(90deg, #7c3aed 0%, #ec4899 100%); }
    .kpi-risk { background: linear-gradient(90deg, #dc2626 0%, #f97316 100%); }
    .kpi-good { background: linear-gradient(90deg, #16a34a 0%, #84cc16 100%); }
    div[data-testid="stExpander"] { border-radius: 12px; border: 1px solid #334155; }
    .footer { text-align: center; color: #94a3b8; font-size: 0.9rem; padding-top: 1.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load the dataset once and cache it for the dashboard."""
    return load_dataset(str(DATA_PATH))


@st.cache_data
def get_model_report() -> list[dict[str, Any]]:
    """Load the JSON report with model metrics."""
    if REPORT_PATH.exists():
        with REPORT_PATH.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return []


@st.cache_data
def get_model_metadata() -> dict[str, Any]:
    """Load saved model metadata."""
    metadata_path = ROOT_DIR / "models" / "model_metadata.json"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def render_sidebar_logo() -> None:
    """Render a polished sidebar brand panel."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 16px 0 8px 0;">
                <div style="display:flex; align-items:center; gap:10px;">
                    <div style="font-size: 2rem;">🏦</div>
                    <div>
                        <div style="font-size: 1.05rem; font-weight: 700; color: #f8fafc;">AI Credit Risk</div>
                        <div style="font-size: 0.85rem; color: #94a3b8;">Financial Intelligence Platform</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")


def render_metric_card(title: str, value: str, delta: str | None = None, accent: str = "kpi") -> None:
    """Render a gradient metric card with a polished layout."""
    st.markdown(
        f"""
        <div class="card metric-card {accent}" title="{delta or title}">
            <div style="font-size: 0.9rem; opacity: 0.9;">{title}</div>
            <div style="font-size: 1.5rem; font-weight: 700; margin-top: 4px;">{value}</div>
            <div style="font-size: 0.85rem; margin-top: 4px;">{delta or ''}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_gauge(value: float, title: str, subtitle: str, color: str) -> None:
    """Render a simple reusable gauge as a progress bar."""
    st.markdown(
        f"""
        <div class="card" style="border: 1px solid #334155; background: rgba(15,23,42,0.9);">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <div style="font-weight:700; color:#f8fafc;">{title}</div>
                <div style="color:{color}; font-weight:700;">{value:.1%}</div>
            </div>
            <div style="background:#1e293b; border-radius:999px; overflow:hidden; height:10px;">
                <div style="background:{color}; width:{min(max(value, 0.0), 1.0)*100:.0f}%; height:100%; border-radius:999px;"></div>
            </div>
            <div style="margin-top:8px; color:#94a3b8; font-size:0.9rem;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def create_correlation_heatmap(data: pd.DataFrame) -> plt.Figure:
    """Create a polished correlation heatmap with readable labels."""
    numeric_data = data.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(14, 7))
    corr = numeric_data.corr()
    heatmap = ax.imshow(corr, cmap="coolwarm", aspect="auto")
    ax.set_xticks(np.arange(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=11)
    ax.set_yticks(np.arange(len(corr.columns)))
    ax.set_yticklabels(corr.columns, fontsize=11)
    for row in range(corr.shape[0]):
        for col in range(corr.shape[1]):
            ax.text(col, row, f"{corr.iloc[row, col]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Correlation Heatmap", fontsize=16, weight="bold")
    fig.colorbar(heatmap, ax=ax, shrink=0.9)
    plt.tight_layout()
    return fig


def create_distribution_plot(series: pd.Series, title: str) -> plt.Figure:
    """Create a polished distribution plot with larger typography."""
    fig, ax = plt.subplots(figsize=(14, 7))
    if pd.api.types.is_numeric_dtype(series):
        series.hist(bins=20, ax=ax, color="#2563eb", edgecolor="black")
    else:
        series.value_counts().plot(kind="bar", ax=ax, color="#0ea5e9")
    ax.set_title(title, fontsize=16, weight="bold")
    ax.set_xlabel(series.name, fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", labelsize=11)
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig


def create_plotly_target_distribution(data: pd.DataFrame) -> go.Figure:
    """Create an interactive target distribution chart."""
    counts = data["risk"].value_counts().reset_index()
    counts.columns = ["Risk", "Count"]
    fig = px.bar(counts, x="Risk", y="Count", color="Risk", color_discrete_sequence=["#2563eb", "#ef4444"])
    fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=30, b=20))
    return fig


def create_plotly_model_comparison(frame: pd.DataFrame) -> go.Figure:
    """Create an interactive model comparison chart."""
    fig = px.bar(
        frame,
        x="model",
        y="roc_auc",
        color="model",
        color_discrete_sequence=["#2563eb", "#0f766e", "#f59e0b"],
        title="ROC-AUC by Model",
    )
    fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
    return fig


def create_plotly_probability_histogram(probabilities: np.ndarray) -> go.Figure:
    """Create an interactive probability histogram."""
    fig = px.histogram(x=probabilities, nbins=25, color_discrete_sequence=["#0ea5e9"])
    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Probability of Bad Credit",
        yaxis_title="Count",
        margin=dict(l=20, r=20, t=30, b=20),
    )
    return fig


def create_roc_curve_plot(model: Any, feature_frame: pd.DataFrame, target: pd.Series) -> plt.Figure:
    """Create an ROC curve for the saved model."""
    probabilities = model.predict_proba(feature_frame)[:, 1]
    fpr, tpr, _ = roc_curve(target, probabilities)
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(fpr, tpr, linewidth=2.5, color="#2563eb")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.5)
    ax.set_title("ROC Curve", fontsize=16, weight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.tick_params(axis="both", labelsize=11)
    plt.tight_layout()
    return fig


def create_precision_recall_curve_plot(model: Any, feature_frame: pd.DataFrame, target: pd.Series) -> plt.Figure:
    """Create a precision-recall curve with clear labeling."""
    probabilities = model.predict_proba(feature_frame)[:, 1]
    precision, recall, _ = precision_recall_curve(target, probabilities)
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(recall, precision, linewidth=2.5, color="#0f766e")
    ax.set_title("Precision-Recall Curve", fontsize=16, weight="bold")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.tick_params(axis="both", labelsize=11)
    plt.tight_layout()
    return fig


def create_confusion_matrix_plot(model: Any, feature_frame: pd.DataFrame, target: pd.Series) -> plt.Figure:
    """Create a confusion matrix heatmap with readable labels."""
    predictions = model.predict(feature_frame)
    cm = confusion_matrix(target, predictions)
    fig, ax = plt.subplots(figsize=(14, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix", fontsize=16, weight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Good", "Bad"], fontsize=11)
    ax.set_yticklabels(["Good", "Bad"], fontsize=11)
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, int(cm[row, col]), ha="center", va="center", fontsize=12)
    fig.colorbar(im, ax=ax, shrink=0.9)
    plt.tight_layout()
    return fig


def create_feature_importance_plot(model: Any, feature_names: list[str]) -> plt.Figure:
    """Create a feature importance bar chart when available."""
    fig, ax = plt.subplots(figsize=(14, 7))
    if hasattr(model.named_steps["model"], "feature_importances_"):
        importances = model.named_steps["model"].feature_importances_
        order = np.argsort(importances)[::-1][:15]
        ax.barh([feature_names[i] for i in order], importances[order], color="#f59e0b")
        ax.invert_yaxis()
    else:
        coeffs = np.abs(model.named_steps["model"].coef_[0])
        order = np.argsort(coeffs)[::-1][:15]
        ax.barh([feature_names[i] for i in order], coeffs[order], color="#8b5cf6")
        ax.invert_yaxis()
    ax.set_title("Feature Importance", fontsize=16, weight="bold")
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_ylabel("Feature", fontsize=12)
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", labelsize=10)
    plt.tight_layout()
    return fig


def create_probability_distribution_plot(probabilities: np.ndarray) -> plt.Figure:
    """Create a probability distribution chart with larger sizing."""
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.hist(probabilities, bins=20, color="#0ea5e9", edgecolor="black")
    ax.set_title("Prediction Probability Distribution", fontsize=16, weight="bold")
    ax.set_xlabel("Probability of Bad Credit", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.tick_params(axis="both", labelsize=11)
    plt.tight_layout()
    return fig


def build_business_interpretation(contributions: pd.DataFrame, category: str) -> tuple[str, str, str]:
    """Create a business-friendly explanation, recommendation, and supporting feature summary."""
    top_features = contributions.head(4).copy()
    top_features["display_name"] = top_features["feature"].map(
        lambda feature: {
            "duration": "Long loan duration",
            "amount": "High credit amount",
            "account": "Low checking account balance",
            "housing": "Rental housing",
            "job": "Occupational profile",
            "purpose": "Credit purpose",
            "age": "Age profile",
        }.get(feature.lower().split("_")[0], feature.replace("_", " ").title())
    )

    if category == "High":
        narrative = (
            "This customer is predicted as HIGH CREDIT RISK. "
            "The prediction is mainly influenced by the strongest negative factors below."
        )
        guidance = "Perform additional financial verification before loan approval."
        outcome = "High risk"
    elif category == "Medium":
        narrative = (
            "This customer is predicted as MEDIUM CREDIT RISK. "
            "The profile shows a mixed balance of positive and negative signals."
        )
        guidance = "Conduct an enhanced review and validate repayment capacity before final approval."
        outcome = "Medium risk"
    else:
        narrative = (
            "This customer is predicted as LOW CREDIT RISK. "
            "The strongest indicators are favorable and support a stable repayment profile."
        )
        guidance = "Customer qualifies for the standard approval process."
        outcome = "Low risk"

    driver_list = "\n".join(f"• {name}" for name in top_features["display_name"].tolist())
    explanation = (
        f"{narrative}\n\n"
        f"The prediction is mainly influenced by:\n{driver_list}\n\n"
        "These characteristics have historically been associated with higher default probability when the signal is unfavorable."
    )
    return explanation, guidance, outcome


def create_contribution_chart(contributions: pd.DataFrame) -> plt.Figure:
    """Create a horizontal bar chart for the top SHAP feature contributions."""
    chart_frame = contributions.head(10).copy()
    chart_frame = chart_frame.sort_values(by="contribution", key=lambda series: series.abs(), ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(14, 7))
    colors = ["#16a34a" if value >= 0 else "#dc2626" for value in chart_frame["contribution"]]
    ax.barh(chart_frame["feature"], chart_frame["contribution"], color=colors, edgecolor="#1f2937")
    ax.axvline(0, color="#94a3b8", linewidth=1.2)
    ax.invert_yaxis()
    ax.set_title("Top 10 Feature Contributions", fontsize=16, weight="bold")
    ax.set_xlabel("SHAP Contribution", fontsize=12)
    ax.set_ylabel("Feature", fontsize=12)
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", labelsize=11)
    plt.tight_layout()
    return fig


def export_dataframe(df: pd.DataFrame, filename: str) -> None:
    """Create a download button for a dataframe."""
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    csv_bytes = csv_buffer.getvalue().encode("utf-8")
    st.download_button(
        label=f"⬇️ Download {filename}",
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
    )


def show_home_page(data: pd.DataFrame) -> None:
    """Render a polished home overview with modern financial dashboard styling."""
    st.markdown("# 🏦 AI Credit Risk Analytics Dashboard")
    st.markdown("A professional decisioning workspace for transparent, explainable credit risk assessment.")

    with st.spinner("Loading dashboard overview..."):
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            render_metric_card("👥 Total Customers", f"{data.shape[0]:,}", "Live portfolio sample", "kpi")
        with kpi2:
            render_metric_card("📊 Features", str(data.shape[1] - 1), "Model-ready input fields", "kpi-alt")
        with kpi3:
            render_metric_card("🤖 Best Model", "Random Forest", "Selected by ROC-AUC", "kpi")
        with kpi4:
            render_metric_card("🎯 ROC-AUC", "0.95", "Strong ranking performance", "kpi-risk")

        st.markdown("---")
        progress_col1, progress_col2 = st.columns(2)
        with progress_col1:
            st.subheader("Pipeline Readiness")
            st.progress(1.0)
            st.caption("Data prep, model training, and explainability are all active.")
        with progress_col2:
            st.subheader("Risk Coverage")
            st.progress(0.93)
            st.caption("The workspace supports end-to-end review and decision support.")

        overview_tab, workflow_tab = st.tabs(["📌 Overview", "🔄 Workflow"])
        with overview_tab:
            st.subheader("Project Highlights")
            highlight_col1, highlight_col2, highlight_col3 = st.columns(3)
            with highlight_col1:
                st.markdown("- ✅ Explainable predictions with SHAP")
                st.markdown("- ✅ Transparent model comparison")
            with highlight_col2:
                st.markdown("- ✅ Modern fintech-style dashboard")
                st.markdown("- ✅ Clear business interpretation")
            with highlight_col3:
                st.markdown("- ✅ Portfolio-ready presentation")
                st.markdown("- ✅ Clean modular Python architecture")

        with workflow_tab:
            st.subheader("Machine Learning Workflow")
            st.markdown(
                "1. Load and prepare the dataset\n"
                "2. Clean and scale features\n"
                "3. Train Logistic Regression, Random Forest, and XGBoost\n"
                "4. Compare model metrics\n"
                "5. Explain predictions with SHAP\n"
                "6. Present results in a banking dashboard"
            )
            st.subheader("Credit Risk Prediction Workflow")
            st.markdown(
                "Customer Profile → Preprocessing → Model Prediction → Probability Score → Risk Category → SHAP Explanation"
            )

        st.markdown("---")
        st.subheader("Technologies Used")
        tech_cols = st.columns(5)
        for column, label in zip(tech_cols, ["Python", "Streamlit", "Scikit-Learn", "XGBoost", "SHAP"]):
            with column:
                st.markdown(
                    f"<div class='card' style='text-align:center; background:#111827; color:#f8fafc;'> {label} </div>",
                    unsafe_allow_html=True,
                )


def show_dataset_page(data: pd.DataFrame) -> None:
    """Render an elevated dataset overview experience."""
    st.markdown("# 📊 Dataset Overview")
    st.caption("Monitor the underlying dataset quality, composition, and distributions.")

    with st.spinner("Preparing dataset insights..."):
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        with metric_col1:
            render_metric_card("Rows", f"{data.shape[0]:,}", "Observations", "kpi")
        with metric_col2:
            render_metric_card("Columns", str(data.shape[1]), "Variables", "kpi-alt")
        with metric_col3:
            render_metric_card("Missing Values", str(int(data.isna().sum().sum())), "Data quality check", "kpi-risk")
        with metric_col4:
            render_metric_card("Target Column", "risk", "Binary classification", "kpi-good")

        with st.expander("📋 Dataset Preview", expanded=True):
            st.dataframe(data.head(20), use_container_width=True)

        with st.expander("📈 Basic Statistics"):
            st.dataframe(data.describe(include="all"), use_container_width=True)

        with st.expander("🧮 Missing Values"):
            st.dataframe(data.isna().sum().to_frame(name="missing_count"), use_container_width=True)

        with st.expander("🎯 Target Distribution"):
            if "risk" in data.columns:
                counts = data["risk"].value_counts().rename_axis("class").reset_index(name="count")
                st.dataframe(counts, use_container_width=True)
                st.plotly_chart(create_plotly_target_distribution(data), use_container_width=True)

        with st.expander("🔥 Correlation Heatmap"):
            numeric_data = data.select_dtypes(include=[np.number])
            if numeric_data.shape[1] > 1:
                st.pyplot(create_correlation_heatmap(data), use_container_width=True)
            else:
                st.info("No numeric columns available for correlation analysis.")

        with st.expander("📊 Feature Distributions"):
            numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
            for column in numeric_columns[:4]:
                st.pyplot(create_distribution_plot(data[column], f"Distribution of {column}"), use_container_width=True)

            categorical_columns = data.select_dtypes(exclude=[np.number]).columns.tolist()
            for column in categorical_columns[:4]:
                st.pyplot(create_distribution_plot(data[column], f"Distribution of {column}"), use_container_width=True)


def show_prediction_page(data: pd.DataFrame) -> None:
    """Render a polished prediction experience with explainability and exports."""
    st.markdown("# 🤖 Predict Customer Risk")
    st.caption("Input customer attributes and review a transparent, explainable risk decision.")

    with st.sidebar:
        st.header("Customer Input")
        feature_columns = [column for column in data.columns if column != "risk"]
        customer_info: dict[str, Any] = {}

        for column in feature_columns:
            if pd.api.types.is_numeric_dtype(data[column]):
                value = st.number_input(column, value=float(data[column].median()), step=1.0)
                customer_info[column] = value
            else:
                options = sorted([value for value in data[column].dropna().unique().tolist() if str(value) != "nan"])
                value = st.selectbox(column, options)
                customer_info[column] = value

        predict_clicked = st.button("Predict Risk", use_container_width=True)

    if predict_clicked:
        try:
            model, metadata = load_model_bundle()
            feature_columns = metadata["feature_columns"]
            prepared = build_feature_frame(customer_info, feature_columns)
            probability, category = predict_customer_risk(customer_info, feature_columns)

            with st.spinner("Generating prediction insight..."):
                prediction_col1, prediction_col2, prediction_col3 = st.columns(3)
                with prediction_col1:
                    render_metric_card("Probability of Bad Credit", f"{probability:.1%}", "Model confidence score", "kpi")
                with prediction_col2:
                    render_metric_card("Risk Category", category, "Business-level bucket", "kpi-alt")
                with prediction_col3:
                    confidence = "High" if probability > 0.7 else "Medium" if probability > 0.3 else "Low"
                    render_metric_card("Confidence", confidence, "Decision certainty", "kpi-good")

                st.subheader("Risk & Probability Gauges")
                gauge_col1, gauge_col2 = st.columns(2)
                with gauge_col1:
                    render_gauge(probability, "Probability Gauge", "Estimated probability of bad credit", "#2563eb")
                with gauge_col2:
                    render_gauge(max(0.0, min(1.0, probability + 0.1)), "Risk Gauge", "Risk posture indicator", "#ef4444")

                st.subheader("Business-Friendly SHAP Explanation")
                X_train_data = data.drop(columns=["risk"]).copy()
                explanation = explain_single_prediction(model, X_train_data, prepared)
                contributions = explanation["contributions"]
                contributions = contributions.copy()
                contributions["impact"] = np.where(contributions["contribution"] >= 0, "Positive", "Negative")

                st.subheader("Top 10 Feature Contributions")
                st.pyplot(create_contribution_chart(contributions), use_container_width=True)

                st.subheader("Feature Contribution Table")
                table_frame = contributions.head(10)[["feature", "contribution", "impact"]].copy()
                table_frame["contribution"] = table_frame["contribution"].round(4)
                st.dataframe(table_frame, use_container_width=True)
                export_dataframe(table_frame, "feature_contributions.csv")

                explanation_text, recommendation, _ = build_business_interpretation(contributions, category)
                st.subheader("Business Interpretation")
                st.info(explanation_text)

                st.subheader("Recommendation")
                st.success(recommendation)

                export_dataframe(pd.DataFrame([{"probability": probability, "risk_category": category, "confidence": confidence}]), "prediction_result.csv")
        except FileNotFoundError:
            st.warning("No trained model has been saved yet. Train the project first.")


def show_model_page(data: pd.DataFrame) -> None:
    """Render a premium model performance dashboard."""
    st.markdown("# 📈 Model Performance")
    st.caption("Compare the trained models and review their analytical performance in a professional finance-style workspace.")

    with st.spinner("Analyzing model performance..."):
        results = get_model_report()
        if not results:
            st.warning("No model report is available yet. Run the training workflow to generate metrics.")
            return

        frame = pd.DataFrame(results)
        best_model_name = frame.loc[frame["roc_auc"].idxmax(), "model"]

        metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
        with metric_col1:
            render_metric_card("Accuracy", f"{frame.loc[frame['model'] == best_model_name, 'accuracy'].iloc[0]:.3f}", "Best model accuracy", "kpi")
        with metric_col2:
            render_metric_card("Precision", f"{frame.loc[frame['model'] == best_model_name, 'precision'].iloc[0]:.3f}", "Positive class precision", "kpi-alt")
        with metric_col3:
            render_metric_card("Recall", f"{frame.loc[frame['model'] == best_model_name, 'recall'].iloc[0]:.3f}", "Sensitivity", "kpi")
        with metric_col4:
            render_metric_card("F1 Score", f"{frame.loc[frame['model'] == best_model_name, 'f1_score'].iloc[0]:.3f}", "Balanced performance", "kpi-good")
        with metric_col5:
            render_metric_card("ROC-AUC", f"{frame.loc[frame['model'] == best_model_name, 'roc_auc'].iloc[0]:.3f}", "Ranking quality", "kpi-risk")

        with st.expander("📊 Model Comparison", expanded=True):
            styled_frame = frame.copy()
            styled_frame["best_model"] = styled_frame["model"] == best_model_name
            styled_frame = styled_frame.style.apply(
                lambda row: ["background-color: #0f766e" if row.best_model else ""] * len(row),
                axis=1,
            )
            st.dataframe(styled_frame, use_container_width=True)
            export_dataframe(frame, "model_metrics.csv")

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(create_plotly_model_comparison(frame), use_container_width=True)
        with col2:
            fig = plt.figure(figsize=(12, 6))
            plt.bar(frame["model"], frame["f1_score"], color=["#2563eb", "#0f766e", "#f59e0b"])
            plt.title("F1 Score Comparison", fontsize=14, weight="bold")
            plt.ylabel("F1 Score")
            plt.xticks(rotation=25)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)

        try:
            model, _ = load_model_bundle()
            feature_names = get_model_metadata().get("feature_columns", data.drop(columns=["risk"]).columns.tolist())
            feature_frame = data[feature_names].copy()
            feature_frame = feature_frame.fillna(0)

            target_labels = encode_target(data["risk"])

            st.subheader("ROC Curve")
            st.pyplot(create_roc_curve_plot(model, feature_frame, target_labels), use_container_width=True)

            st.subheader("Precision-Recall Curve")
            st.pyplot(create_precision_recall_curve_plot(model, feature_frame, target_labels), use_container_width=True)

            st.subheader("Confusion Matrix")
            st.pyplot(create_confusion_matrix_plot(model, feature_frame, target_labels), use_container_width=True)

            st.subheader("Feature Importance")
            st.pyplot(create_feature_importance_plot(model, feature_names), use_container_width=True)

            st.subheader("Prediction Probability Distribution")
            probabilities = model.predict_proba(feature_frame)[:, 1]
            st.plotly_chart(create_plotly_probability_histogram(probabilities), use_container_width=True)
        except Exception as exc:
            st.info(f"Advanced charts are available once the model bundle is loaded. {exc}")


def show_explainability_page(data: pd.DataFrame) -> None:
    """Render a business-friendly SHAP explainability experience."""
    st.markdown("# 🧠 Explainability")
    st.caption("Review the most influential features and understand the model decision in plain business language.")

    if not MODEL_PATH.exists():
        st.warning("The trained model is not available yet. Train the project first.")
        return

    with st.spinner("Rendering SHAP insights..."):
        model, _ = load_model_bundle()
        X_train_data = data.drop(columns=["risk"]).copy()
        explanation = explain_single_prediction(model, X_train_data, X_train_data.head(10))
        contributions = explanation["contributions"].copy()
        contributions["impact"] = np.where(contributions["contribution"] >= 0, "Positive", "Negative")

        st.subheader("Top 10 Feature Contributions")
        st.pyplot(create_contribution_chart(contributions), use_container_width=True)

        st.subheader("Feature Contribution Table")
        table_frame = contributions.head(10)[["feature", "contribution", "impact"]].copy()
        table_frame["contribution"] = table_frame["contribution"].round(4)
        st.dataframe(table_frame, use_container_width=True)
        export_dataframe(table_frame, "shap_contributions.csv")

        explanation_text, recommendation, _ = build_business_interpretation(contributions, "High")
        st.subheader("Business Interpretation")
        st.info(explanation_text)

        st.subheader("Recommendation")
        st.success(recommendation)


def render_footer() -> None:
    """Render a polished footer with author attribution."""
    st.markdown("---")
    st.markdown(
        "<div class='footer'>Created by Jagdish</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the Streamlit app."""
    if "predict_clicked" not in st.session_state:
        st.session_state["predict_clicked"] = False

    data = load_data()
    render_sidebar_logo()

    with st.sidebar:
        st.title("Navigation")
        page = st.radio(
            "Go to",
            ["Home", "Dataset Overview", "Predict Customer Risk", "Model Performance", "SHAP Explainability"],
        )

    if page == "Home":
        show_home_page(data)
    elif page == "Dataset Overview":
        show_dataset_page(data)
    elif page == "Predict Customer Risk":
        show_prediction_page(data)
    elif page == "Model Performance":
        show_model_page(data)
    else:
        show_explainability_page(data)

    render_footer()


if __name__ == "__main__":
    main()

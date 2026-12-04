"""PhonePrice AI — Second-Hand Smartphone Price Prediction Dashboard.

Compares Closed-Form Linear Regression (Normal Equation via least squares)
and Manual Batch Gradient Descent trained on the same smartphone dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ml_engine import (
    RANDOM_SEED,
    ModelTrainingError,
    TrainingPipelineOutput,
    summarize_prediction_agreement,
    train_and_evaluate,
    validate_user_inputs,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PhonePrice AI | Smartphone Valuation",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_FILE = Path(__file__).resolve().parent / "data.csv"

PALETTE: Dict[str, str] = {
    "navy": "#0F172A",
    "navy_mid": "#1E293B",
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "blue": "#2563EB",
    "blue_soft": "#EFF6FF",
    "teal": "#0D9488",
    "teal_soft": "#F0FDFA",
    "amber": "#D97706",
    "amber_soft": "#FFFBEB",
}


def inject_custom_css() -> None:
    """Apply clean fintech/data-science styling with dark navy sidebar and light cards."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}

        /* Main light canvas */
        [data-testid="stAppViewContainer"] {{
            background-color: {PALETTE["bg"]};
            color: {PALETTE["text"]};
        }}

        [data-testid="stHeader"] {{
            background-color: rgba(248, 250, 252, 0.9);
            backdrop-filter: blur(6px);
        }}

        /* Dark navy sidebar */
        [data-testid="stSidebar"] {{
            background-color: {PALETTE["navy"]};
            border-right: 1px solid #1E293B;
        }}

        [data-testid="stSidebar"] * {{
            color: #E2E8F0;
        }}

        [data-testid="stSidebar"] .stRadio > div {{
            gap: 0.35rem;
        }}

        [data-testid="stSidebar"] .stRadio label {{
            background-color: transparent;
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            border: 1px solid transparent;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}

        [data-testid="stSidebar"] .stRadio label:hover {{
            background-color: {PALETTE["navy_mid"]};
            border-color: #334155;
        }}

        /* Reusable card containers */
        .pp-card {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 4px 12px rgba(15, 23, 42, 0.03);
            margin-bottom: 1rem;
        }}

        .pp-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {PALETTE["muted"]};
            margin-bottom: 0.35rem;
        }}

        .pp-kpi-value {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {PALETTE["text"]};
            line-height: 1.2;
        }}

        .pp-kpi-sub {{
            font-size: 0.82rem;
            color: {PALETTE["muted"]};
            margin-top: 0.35rem;
        }}

        .pp-badge {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }}

        .pp-badge-blue {{
            background-color: {PALETTE["blue_soft"]};
            color: {PALETTE["blue"]};
        }}

        .pp-badge-teal {{
            background-color: {PALETTE["teal_soft"]};
            color: {PALETTE["teal"]};
        }}

        .pp-badge-amber {{
            background-color: {PALETTE["amber_soft"]};
            color: {PALETTE["amber"]};
        }}

        .pp-hero {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 5px solid {PALETTE["blue"]};
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 1.25rem;
        }}

        .pp-pred-card-blue {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-top: 4px solid {PALETTE["blue"]};
            border-radius: 14px;
            padding: 1.35rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }}

        .pp-pred-card-teal {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-top: 4px solid {PALETTE["teal"]};
            border-radius: 14px;
            padding: 1.35rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }}

        .pp-final-card {{
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 5px solid {PALETTE["teal"]};
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            margin-top: 0.75rem;
        }}

        .pp-formula {{
            background-color: {PALETTE["navy"]};
            color: #F8FAFC;
            padding: 1rem 1.25rem;
            border-radius: 10px;
            font-family: 'SFMono-Regular', Menlo, Monaco, Consolas, monospace;
            font-size: 0.96rem;
            margin: 0.75rem 0;
        }}

        /* Primary button accent */
        .stButton > button[kind="primary"] {{
            background-color: {PALETTE["blue"]};
            border-color: {PALETTE["blue"]};
            border-radius: 10px;
            font-weight: 600;
            padding: 0.65rem 1.2rem;
        }}

        .stButton > button[kind="primary"]:hover {{
            background-color: #1D4ED8;
            border-color: #1D4ED8;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_inr(value: float) -> str:
    """Format a numeric INR value cleanly with Indian/standard comma grouping."""
    sign = "-" if value < 0 else ""
    return f"{sign}₹{abs(value):,.0f}"


def format_inr_precise(value: float) -> str:
    """Format INR with two decimal places for metric and difference inspection."""
    sign = "-" if value < 0 else ""
    return f"{sign}₹{abs(value):,.2f}"


@st.cache_resource(show_spinner="Training Linear Regression models from dataset...")
def get_trained_pipeline() -> TrainingPipelineOutput:
    """Load dataset and train both models once per app session."""
    return train_and_evaluate(
        csv_path=DATA_FILE,
        test_size=0.2,
        random_state=RANDOM_SEED,
        learning_rate=0.05,
        n_iterations=2000,
    )


def _style_matplotlib_ax(ax: plt.Axes) -> None:
    """Apply consistent clean styling to Matplotlib axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=9.5)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------
def render_dashboard(pipeline: TrainingPipelineOutput) -> None:
    """Render the executive Dashboard overview."""
    st.markdown("## Dashboard")
    st.markdown(
        """
        <div class="pp-hero">
            <span class="pp-badge pp-badge-blue">Linear Regression Valuation Engine</span>
            <h3 style="margin: 0.6rem 0 0.4rem 0; color: #0F172A;">Welcome to PhonePrice AI</h3>
            <p style="margin: 0; color: #475569; line-height: 1.6;">
                <strong>PhonePrice AI</strong> estimates the resale price of second-hand flagship-tier smartphones
                from two key specifications — <strong>device age (months)</strong> and <strong>storage capacity (GB)</strong>.
                To verify optimization correctness, the app trains two independent Linear Regression solvers on the
                exact same dataset and train/test split: the closed-form <strong>Normal Equation</strong> and a manual
                <strong>Batch Gradient Descent</strong> implementation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class="pp-card">
                <div class="pp-kpi-label">Total Dataset Records</div>
                <div class="pp-kpi-value">{len(pipeline.df)}</div>
                <div class="pp-kpi-sub">Synthetic demo records</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="pp-card">
                <div class="pp-kpi-label">Regression Algorithms</div>
                <div class="pp-kpi-value">2</div>
                <div class="pp-kpi-sub">Normal Equation &amp; Gradient Descent</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="pp-card">
                <div class="pp-kpi-label">Best Model Test RMSE</div>
                <div class="pp-kpi-value">{format_inr_precise(pipeline.best_test_rmse)}</div>
                <div class="pp-kpi-sub">Model: {pipeline.best_model_name}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="pp-card">
                <div class="pp-kpi-label">Avg Predicted Price</div>
                <div class="pp-kpi-value">{format_inr(pipeline.avg_predicted_price)}</div>
                <div class="pp-kpi-sub">Mean estimate across dataset</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    with left_col:
        st.markdown("#### Resale Depreciation Pattern in Dataset")
        fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=130)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        storage_colors = {
            64: "#64748B",
            128: PALETTE["blue"],
            256: PALETTE["teal"],
            512: "#0F172A",
        }
        for storage_val in sorted(pipeline.df["storage_gb"].unique()):
            subset = pipeline.df[pipeline.df["storage_gb"] == storage_val]
            ax.scatter(
                subset["age_months"],
                subset["sale_price_inr"],
                label=f"{int(storage_val)} GB",
                color=storage_colors.get(int(storage_val), PALETTE["blue"]),
                s=55,
                alpha=0.88,
                edgecolors="white",
                linewidth=0.7,
            )

        ax.set_title("Observed Resale Price vs. Phone Age by Storage Tier", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
        ax.set_xlabel("Phone Age (Months)", fontsize=10, color="#334155")
        ax.set_ylabel("Sale Price (INR)", fontsize=10, color="#334155")
        ax.legend(title="Storage", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5)
        _style_matplotlib_ax(ax)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with right_col:
        st.markdown("#### Learned Pricing Summary")
        ne = pipeline.normal_eq
        gd = pipeline.gradient_descent
        st.markdown(
            f"""
            <div class="pp-card">
                <span class="pp-badge pp-badge-teal">Fair Comparison Active (seed={RANDOM_SEED})</span>
                <p style="margin-top: 0.75rem; color: #334155; font-size: 0.93rem; line-height: 1.55;">
                    Both models train on <strong>{len(pipeline.X_train)}</strong> records and evaluate on
                    <strong>{len(pipeline.X_test)}</strong> held-out test records using squared-error loss.
                </p>
                <div class="pp-formula">
                    Price = {ne.intercept:,.2f} + ({ne.age_coef:,.2f} × Age) + ({ne.storage_coef:,.2f} × Storage)
                </div>
                <ul style="color: #475569; font-size: 0.89rem; padding-left: 1.15rem; margin-bottom: 0;">
                    <li><strong>Monthly depreciation:</strong> ~{format_inr_precise(abs(ne.age_coef))} lost per month of age</li>
                    <li><strong>Storage premium:</strong> ~{format_inr_precise(ne.storage_coef)} gained per GB</li>
                    <li><strong>Normal Eq. Test R²:</strong> {ne.test_r2:.4f}</li>
                    <li><strong>Gradient Descent Test R²:</strong> {gd.test_r2:.4f}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info(
            "Dataset note: All 45 records in `data.csv` are synthetic demonstration data "
            "representing upper-midrange/flagship-tier 5G smartphones in INR."
        )


def render_price_predictor(pipeline: TrainingPipelineOutput) -> None:
    """Render the interactive Price Predictor page."""
    st.markdown("## Price Predictor")
    st.write(
        "Enter the smartphone's age and storage capacity below to generate independent "
        "price estimates from both Linear Regression algorithms."
    )

    with st.container():
        st.markdown('<div class="pp-card">', unsafe_allow_html=True)
        in_col1, in_col2, in_col3 = st.columns([1.3, 1.0, 0.9], gap="large")

        with in_col1:
            age_months = st.number_input(
                "Phone Age (Months)",
                min_value=0,
                max_value=120,
                value=12,
                step=1,
                help="Enter how many months old the smartphone is (typical dataset range: 2–42 months).",
            )
        with in_col2:
            storage_gb = st.selectbox(
                "Storage Capacity (GB)",
                options=[64, 128, 256, 512],
                index=1,
                help="Select the internal storage tier of the smartphone.",
            )
        with in_col3:
            st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
            predict_clicked = st.button("Predict Price", type="primary", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    if predict_clicked:
        try:
            valid_age, valid_storage = validate_user_inputs(age_months, storage_gb)
            pred_ne = pipeline.normal_eq.predict(valid_age, valid_storage)
            pred_gd = pipeline.gradient_descent.predict(valid_age, valid_storage)
            st.session_state["last_prediction"] = {
                "age": valid_age,
                "storage": int(valid_storage),
                "pred_ne": pred_ne,
                "pred_gd": pred_gd,
            }
        except ValueError as exc:
            st.error(f"Invalid input: {exc}")
            return

    last_pred = st.session_state.get("last_prediction")
    if not last_pred:
        st.info("Choose the phone's age and storage above, then click **Predict Price** to view both model predictions.")
        return

    if last_pred["age"] != float(age_months) or last_pred["storage"] != int(storage_gb):
        st.warning(
            "Input values have changed since your last prediction. "
            "Click **Predict Price** to update the estimates below."
        )

    pred_ne = float(last_pred["pred_ne"])
    pred_gd = float(last_pred["pred_gd"])
    agreement = summarize_prediction_agreement(pred_ne, pred_gd)
    final_estimate = float(agreement["final_estimate"])

    if last_pred["age"] > 42:
        st.warning(
            f"Note: {int(last_pred['age'])} months exceeds the maximum observed age in the training dataset "
            "(42 months). Linear extrapolation at very high ages may underestimate residual floor value."
        )

    card1, card2 = st.columns(2, gap="large")
    with card1:
        st.markdown(
            f"""
            <div class="pp-pred-card-blue">
                <span class="pp-badge pp-badge-blue">Method 1 · Closed-Form</span>
                <div class="pp-kpi-label" style="margin-top: 0.75rem;">Normal Equation Prediction</div>
                <div class="pp-kpi-value" style="color: {PALETTE['blue']};">{format_inr_precise(pred_ne)}</div>
                <div class="pp-kpi-sub">
                    Solved via least squares (<code>numpy.linalg.lstsq</code>)<br>
                    Inputs: {int(last_pred['age'])} months · {last_pred['storage']} GB
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with card2:
        st.markdown(
            f"""
            <div class="pp-pred-card-teal">
                <span class="pp-badge pp-badge-teal">Method 2 · Iterative</span>
                <div class="pp-kpi-label" style="margin-top: 0.75rem;">Gradient Descent Prediction</div>
                <div class="pp-kpi-value" style="color: {PALETTE['teal']};">{format_inr_precise(pred_gd)}</div>
                <div class="pp-kpi-sub">
                    Manual Batch Gradient Descent ({pipeline.gradient_descent.n_iterations} iterations)<br>
                    Inputs: {int(last_pred['age'])} months · {last_pred['storage']} GB
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

    # Agreement & Final Model-Based Estimate
    status_badge = "Sufficiently Close — Converged" if agreement["is_close"] else "Noticeable Difference"
    badge_cls = "pp-badge-teal" if agreement["is_close"] else "pp-badge-amber"
    practical_note = ""
    if final_estimate <= 0:
        practical_note = (
            "<p style='color: #B45309; margin-top: 0.5rem; margin-bottom: 0;'>"
            "<strong>Extrapolation Notice:</strong> At this extreme age, the linear trend line drops below ₹0. "
            "Real-world devices typically retain a minimal parts/trade-in floor value."
            "</p>"
        )

    st.markdown(
        f"""
        <div class="pp-final-card">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
                <div>
                    <div class="pp-kpi-label">Final Model-Based Estimate (Synthetic Demo Model)</div>
                    <div class="pp-kpi-value" style="font-size: 2rem;">{format_inr(max(final_estimate, 0.0))}</div>
                    <div class="pp-kpi-sub">
                        Model-based estimate averaging both Linear Regression solvers
                        (raw formula output: {format_inr_precise(final_estimate)}).
                    </div>
                </div>
                <div style="text-align: right;">
                    <span class="pp-badge {badge_cls}">{status_badge}</span>
                    <div style="margin-top: 0.45rem; font-size: 0.92rem; color: #0F172A; font-weight: 600;">
                        |Normal Eq − Gradient Descent| = {format_inr_precise(float(agreement['diff_inr']))}
                        ({float(agreement['rel_diff_pct']):.4f}%)
                    </div>
                </div>
            </div>
            <p style="margin-top: 0.85rem; margin-bottom: 0; color: #334155; font-size: 0.92rem; line-height: 1.55;">
                {agreement['explanation']}
            </p>
            {practical_note}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_comparison(pipeline: TrainingPipelineOutput) -> None:
    """Render the dedicated Model Comparison page."""
    st.markdown("## Model Comparison")
    st.write(
        "Both algorithms optimize the exact same Mean Squared Error objective over the same "
        f"training split ({len(pipeline.X_train)} rows) and are evaluated on the same held-out "
        f"test split ({len(pipeline.X_test)} rows, `random_state={RANDOM_SEED}`)."
    )

    ne = pipeline.normal_eq
    gd = pipeline.gradient_descent

    # Metric summary row
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f"""
            <div class="pp-card">
                <div class="pp-kpi-label">Test MAE (Mean Absolute Error)</div>
                <div style="font-size: 1.15rem; font-weight: 700; color: {PALETTE['blue']};">Normal Eq: {format_inr_precise(ne.test_mae)}</div>
                <div style="font-size: 1.15rem; font-weight: 700; color: {PALETTE['teal']}; margin-top: 0.25rem;">Gradient Descent: {format_inr_precise(gd.test_mae)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="pp-card">
                <div class="pp-kpi-label">Test RMSE (Root Mean Squared Error)</div>
                <div style="font-size: 1.15rem; font-weight: 700; color: {PALETTE['blue']};">Normal Eq: {format_inr_precise(ne.test_rmse)}</div>
                <div style="font-size: 1.15rem; font-weight: 700; color: {PALETTE['teal']}; margin-top: 0.25rem;">Gradient Descent: {format_inr_precise(gd.test_rmse)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="pp-card">
                <div class="pp-kpi-label">Test R² Score</div>
                <div style="font-size: 1.15rem; font-weight: 700; color: {PALETTE['blue']};">Normal Eq: {ne.test_r2:.6f}</div>
                <div style="font-size: 1.15rem; font-weight: 700; color: {PALETTE['teal']}; margin-top: 0.25rem;">Gradient Descent: {gd.test_r2:.6f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    t1, t2 = st.columns(2, gap="large")
    with t1:
        st.markdown("#### Learned Coefficient Comparison")
        coef_df = pd.DataFrame(
            {
                "Parameter": [
                    "Intercept (w₀, INR)",
                    "Age Coefficient (w₁, INR / month)",
                    "Storage Coefficient (w₂, INR / GB)",
                ],
                "Normal Equation": [
                    f"{ne.intercept:,.4f}",
                    f"{ne.age_coef:,.4f}",
                    f"{ne.storage_coef:,.4f}",
                ],
                "Gradient Descent": [
                    f"{gd.intercept:,.4f}",
                    f"{gd.age_coef:,.4f}",
                    f"{gd.storage_coef:,.4f}",
                ],
                "Absolute Difference": [
                    f"{abs(ne.intercept - gd.intercept):.2e}",
                    f"{abs(ne.age_coef - gd.age_coef):.2e}",
                    f"{abs(ne.storage_coef - gd.storage_coef):.2e}",
                ],
            }
        )
        st.dataframe(coef_df, width="stretch", hide_index=True)

    with t2:
        st.markdown("#### Evaluation Metrics Comparison")
        metrics_df = pd.DataFrame(
            {
                "Metric": [
                    "Training MSE (Objective)",
                    "Test MAE (INR)",
                    "Test RMSE (INR)",
                    "Test R² Score",
                ],
                "Normal Equation": [
                    f"{ne.train_mse:,.2f}",
                    f"{ne.test_mae:,.2f}",
                    f"{ne.test_rmse:,.2f}",
                    f"{ne.test_r2:.6f}",
                ],
                "Gradient Descent": [
                    f"{gd.train_mse:,.2f}",
                    f"{gd.test_mae:,.2f}",
                    f"{gd.test_rmse:,.2f}",
                    f"{gd.test_r2:.6f}",
                ],
            }
        )
        st.dataframe(metrics_df, width="stretch", hide_index=True)

    # Charts
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Actual vs. Predicted Prices (Test Set)")
        fig1, ax1 = plt.subplots(figsize=(6.4, 4.4), dpi=130)
        fig1.patch.set_facecolor("white")
        ax1.set_facecolor("white")

        y_test = pipeline.y_test
        min_val = min(y_test.min(), ne.y_test_pred.min(), gd.y_test_pred.min()) * 0.94
        max_val = max(y_test.max(), ne.y_test_pred.max(), gd.y_test_pred.max()) * 1.04

        ax1.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="#64748B", linewidth=1.3, label="Perfect Prediction (y = x)")
        ax1.scatter(y_test, ne.y_test_pred, color=PALETTE["blue"], s=75, alpha=0.9, label="Normal Equation", zorder=3)
        ax1.scatter(y_test, gd.y_test_pred, color=PALETTE["teal"], s=42, marker="x", linewidths=2.0, label="Gradient Descent", zorder=4)

        ax1.set_title("Test-Set Actual vs. Predicted Sale Price", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
        ax1.set_xlabel("Actual Sale Price (INR)", fontsize=10, color="#334155")
        ax1.set_ylabel("Predicted Sale Price (INR)", fontsize=10, color="#334155")
        ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5)
        _style_matplotlib_ax(ax1)
        fig1.tight_layout()
        st.pyplot(fig1, width="stretch")
        plt.close(fig1)

    with c2:
        st.markdown("#### Gradient Descent Convergence Curve")
        fig2, ax2 = plt.subplots(figsize=(6.4, 4.4), dpi=130)
        fig2.patch.set_facecolor("white")
        ax2.set_facecolor("white")

        assert gd.loss_history is not None
        iterations = np.arange(1, len(gd.loss_history) + 1)
        ax2.plot(iterations, gd.loss_history, color=PALETTE["teal"], linewidth=2.2, label="Gradient Descent Train MSE")
        ax2.axhline(
            y=ne.train_mse,
            color=PALETTE["blue"],
            linestyle="--",
            linewidth=1.5,
            label=f"Normal Equation Min MSE ({ne.train_mse:,.0f})",
        )
        ax2.set_yscale("log")
        ax2.set_title(
            f"MSE Loss vs. Iteration (lr={gd.learning_rate}, iters={gd.n_iterations})",
            fontsize=11.5,
            fontweight="bold",
            color="#0F172A",
            pad=10,
        )
        ax2.set_xlabel("Iteration", fontsize=10, color="#334155")
        ax2.set_ylabel("Mean Squared Error (Log Scale)", fontsize=10, color="#334155")
        ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5)
        _style_matplotlib_ax(ax2)
        fig2.tight_layout()
        st.pyplot(fig2, width="stretch")
        plt.close(fig2)

    st.markdown(
        """
        <div class="pp-card" style="margin-top: 0.75rem;">
            <h4 style="margin-top: 0; color: #0F172A;">Why Both Algorithms Converge Toward Identical Results</h4>
            <p style="color: #475569; line-height: 1.65; margin-bottom: 0;">
                Linear Regression with Mean Squared Error has a <strong>strictly convex</strong> loss surface
                (when features are linearly independent), meaning there is a single global minimum and no local traps.
                The <strong>Normal Equation</strong> jumps directly to that global minimum in one algebraic step.
                <strong>Batch Gradient Descent</strong> starts from zero weights and takes iterative downhill steps;
                because we standardize <code>age_months</code> and <code>storage_gb</code> before stepping, the loss
                contours become well-conditioned rather than elongated. With <code>learning_rate = 0.05</code> over
                <code>2,000</code> iterations, Gradient Descent settles smoothly onto the exact same optimal weights
                once converted back into original INR units.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dataset_explorer(pipeline: TrainingPipelineOutput) -> None:
    """Render the Dataset Explorer page."""
    st.markdown("## Dataset Explorer")

    st.warning(
        "**Synthetic Demonstration Dataset:** The records below are synthetically generated for "
        "demonstration and educational modeling of second-hand flagship-class 5G smartphones (in INR). "
        "They are **not** real marketplace transaction records."
    )

    df = pipeline.df
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="pp-card">
                <div class="pp-kpi-label">Total Records</div>
                <div class="pp-kpi-value">{len(df)}</div>
                <div class="pp-kpi-sub">Clean validated rows</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="pp-card">
                <div class="pp-kpi-label">Average Sale Price</div>
                <div class="pp-kpi-value">{format_inr(df['sale_price_inr'].mean())}</div>
                <div class="pp-kpi-sub">Mean across all tiers</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="pp-card">
                <div class="pp-kpi-label">Minimum Price</div>
                <div class="pp-kpi-value">{format_inr(df['sale_price_inr'].min())}</div>
                <div class="pp-kpi-sub">Lowest recorded value</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="pp-card">
                <div class="pp-kpi-label">Maximum Price</div>
                <div class="pp-kpi-value">{format_inr(df['sale_price_inr'].max())}</div>
                <div class="pp-kpi-sub">Highest recorded value</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Interactive Smartphone Dataset Table")
    display_df = df.copy()
    display_df.columns = ["Age (Months)", "Storage (GB)", "Sale Price (INR)"]
    st.dataframe(
        display_df,
        width="stretch",
        height=340,
        column_config={
            "Age (Months)": st.column_config.NumberColumn(format="%d mo"),
            "Storage (GB)": st.column_config.NumberColumn(format="%d GB"),
            "Sale Price (INR)": st.column_config.NumberColumn(format="₹%d"),
        },
    )

    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        st.markdown("#### Age Distribution")
        fig_age, ax_age = plt.subplots(figsize=(6.2, 4.0), dpi=130)
        fig_age.patch.set_facecolor("white")
        ax_age.set_facecolor("white")
        ax_age.hist(df["age_months"], bins=9, color=PALETTE["blue"], edgecolor="white", alpha=0.9)
        ax_age.set_title("Distribution of Phone Ages (Months)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
        ax_age.set_xlabel("Age (Months)", fontsize=10, color="#334155")
        ax_age.set_ylabel("Number of Devices", fontsize=10, color="#334155")
        _style_matplotlib_ax(ax_age)
        fig_age.tight_layout()
        st.pyplot(fig_age, width="stretch")
        plt.close(fig_age)

    with ch2:
        st.markdown("#### Storage Capacity Distribution")
        fig_sto, ax_sto = plt.subplots(figsize=(6.2, 4.0), dpi=130)
        fig_sto.patch.set_facecolor("white")
        ax_sto.set_facecolor("white")
        storage_counts = df["storage_gb"].value_counts().sort_index()
        bars = ax_sto.bar(
            [f"{int(s)} GB" for s in storage_counts.index],
            storage_counts.values,
            color=PALETTE["teal"],
            width=0.55,
            edgecolor="white",
        )
        for bar in bars:
            height = bar.get_height()
            ax_sto.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.3,
                f"{int(height)}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0F172A",
            )
        ax_sto.set_title("Record Count by Storage Tier", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
        ax_sto.set_xlabel("Storage Capacity", fontsize=10, color="#334155")
        ax_sto.set_ylabel("Number of Devices", fontsize=10, color="#334155")
        ax_sto.set_ylim(0, max(storage_counts.values) + 3)
        _style_matplotlib_ax(ax_sto)
        fig_sto.tight_layout()
        st.pyplot(fig_sto, width="stretch")
        plt.close(fig_sto)


def render_about_project(pipeline: TrainingPipelineOutput) -> None:
    """Render the About Project educational & technical reference page."""
    st.markdown("## About Project")

    ne = pipeline.normal_eq
    st.markdown(
        f"""
        <div class="pp-card">
            <h4 style="margin-top: 0; color: #0F172A;">1. Problem Statement &amp; Why Smartphone Depreciation Matters</h4>
            <p style="color: #475569; line-height: 1.65;">
                Consumer electronics lose value rapidly after purchase. For buyers, sellers, and trade-in platforms,
                pricing a used smartphone transparently requires understanding how two primary specifications —
                <strong>age in months</strong> (depreciation over time) and <strong>storage capacity in GB</strong>
                (hardware tier premium) — drive resale market value.
            </p>
            <h4 style="color: #0F172A;">2. Linear Regression &amp; Pricing Formula</h4>
            <p style="color: #475569; line-height: 1.65;">
                Multiple Linear Regression models the resale price as a weighted linear combination of features plus a base intercept:
            </p>
            <div class="pp-formula">Price = w0 + w1(Age) + w2(Storage)</div>
            <p style="color: #475569; line-height: 1.65;">
                On our current training split, the learned coefficients are:
            </p>
            <ul style="color: #334155; line-height: 1.65;">
                <li><strong>w₀ (Intercept = {format_inr_precise(ne.intercept)}):</strong> Theoretical baseline price when Age = 0 and Storage = 0 (anchor point of the linear plane).</li>
                <li><strong>w₁ (Age Coefficient = {format_inr_precise(ne.age_coef)} / month):</strong> Expected change in resale price for each additional month of age, holding storage constant (negative because phones depreciate).</li>
                <li><strong>w₂ (Storage Coefficient = +{format_inr_precise(ne.storage_coef)} / GB):</strong> Expected price increase for each extra gigabyte of internal storage, holding age constant.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(
            """
            <div class="pp-card">
                <h4 style="margin-top: 0; color: #0F172A;">3. Normal Equation (Closed-Form)</h4>
                <p style="color: #475569; line-height: 1.65;">
                    The Normal Equation finds the exact weight vector that minimizes squared error analytically:
                </p>
                <div class="pp-formula">W = (Xᵀ X)⁻¹ Xᵀ y</div>
                <p style="color: #475569; line-height: 1.65; margin-bottom: 0;">
                    Rather than inverting <code>XᵀX</code> directly (which can amplify floating-point rounding errors),
                    PhonePrice AI uses <code>numpy.linalg.lstsq</code> (SVD/QR decomposition) for numerical stability.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="pp-card">
                <h4 style="margin-top: 0; color: #0F172A;">5. Mean Squared Error (MSE)</h4>
                <p style="color: #475569; line-height: 1.65; margin-bottom: 0;">
                    Both solvers minimize the exact same squared-error objective:
                    <code>MSE = (1 / N) Σ (ŷᵢ − yᵢ)²</code>. Squaring residuals penalizes large valuation misses
                    more heavily and creates a smooth, convex optimization bowl.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown(
            """
            <div class="pp-card">
                <h4 style="margin-top: 0; color: #0F172A;">4. Gradient Descent (Iterative)</h4>
                <p style="color: #475569; line-height: 1.65; margin-bottom: 0;">
                    Instead of solving algebraically, Batch Gradient Descent starts with initial weights (zeros),
                    computes the gradient of MSE with respect to each weight, and repeatedly takes downhill steps:
                    <code>w ← w − α · ∇MSE(w)</code> until reaching the minimum.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="pp-card">
                <h4 style="margin-top: 0; color: #0F172A;">6. Learning Rate &amp; Feature Scaling</h4>
                <p style="color: #475569; line-height: 1.65; margin-bottom: 0;">
                    <strong>Feature Scaling:</strong> Since storage (64–512 GB) is roughly 10× larger in numeric magnitude
                    than age (2–42 months), unscaled gradients oscillate. Standardizing features to zero mean and unit
                    variance makes convergence fast and stable.<br><br>
                    <strong>Learning Rate (α = 0.05):</strong> Controls step size. Too small slows convergence; too large
                    causes divergence. After convergence, standardized weights are algebraically mapped back to original INR units.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 1rem 0; border-bottom: 1px solid #1E293B; margin-bottom: 1rem;">
                <div style="font-size: 1.3rem; font-weight: 700; color: #FFFFFF; letter-spacing: -0.02em;">
                    📱 PhonePrice AI
                </div>
                <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 0.2rem;">
                    Linear Regression Valuation Studio
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "Dashboard",
                "Price Predictor",
                "Model Comparison",
                "Dataset Explorer",
                "About Project",
            ],
            label_visibility="collapsed",
        )

        st.markdown(
            f"""
            <div style="margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #1E293B; font-size: 0.78rem; color: #94A3B8; line-height: 1.55;">
                <div><strong>Dataset:</strong> Synthetic Demo (INR)</div>
                <div><strong>Split:</strong> 80% Train / 20% Test</div>
                <div><strong>Random Seed:</strong> {RANDOM_SEED}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        pipeline = get_trained_pipeline()
    except ModelTrainingError as exc:
        st.error(f"Application initialization failed: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Unexpected error while preparing models: {exc}")
        st.stop()

    if page == "Dashboard":
        render_dashboard(pipeline)
    elif page == "Price Predictor":
        render_price_predictor(pipeline)
    elif page == "Model Comparison":
        render_model_comparison(pipeline)
    elif page == "Dataset Explorer":
        render_dataset_explorer(pipeline)
    elif page == "About Project":
        render_about_project(pipeline)


if __name__ == "__main__":
    main()

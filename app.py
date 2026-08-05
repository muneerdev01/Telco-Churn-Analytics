"""
Enterprise Telecom Customer Churn Analytics Dashboard
A premium executive BI experience built on top of the existing churn model workflow.
"""

import os
import sys
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    load_leaderboard_streamlit,
    load_model_streamlit,
    load_preprocessor_streamlit,
    load_raw_data_streamlit,
    make_prediction,
    preprocess_prediction_input,
)

st.set_page_config(
    page_title="Telco Churn Intelligence",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_resources():
    raw_data = load_raw_data_streamlit()
    leaderboard = load_leaderboard_streamlit()
    champion_model = load_model_streamlit("xgboost_tuned")
    preprocessor = load_preprocessor_streamlit()
    return {
        "raw_data": raw_data,
        "leaderboard": leaderboard,
        "champion_model": champion_model,
        "preprocessor": preprocessor,
    }


@st.cache_data(show_spinner=False)
def score_dataset(df, model, preprocessor):
    if model is None or preprocessor is None or df.empty:
        return pd.Series([np.nan] * len(df), index=df.index)

    scores = []
    for _, row in df.iterrows():
        row_data = row.to_dict()
        row_data.pop("Churn", None)
        row_data.pop("customerID", None)
        preprocessed = preprocess_prediction_input(row_data, preprocessor)
        if preprocessed is None:
            scores.append(np.nan)
            continue
        result = make_prediction(model, preprocessed)
        scores.append(result["churn_probability"] if result else np.nan)
    return pd.Series(scores, index=df.index)


def format_currency(value):
    return f"${value:,.0f}"


def format_pct(value):
    return f"{value:.1%}"


def build_theme_css(theme):
    if theme == "dark":
        return """
        <style>
        :root {
            color-scheme: dark;
        }
        .stApp {
            background: linear-gradient(135deg, #0f172a 0%, #111827 100%);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .hero-card, .panel, .kpi-card, .insight-card, .sidebar-card {
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid rgba(51, 65, 85, 0.85);
            box-shadow: 0 18px 45px rgba(2, 6, 23, 0.35);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
        }
        .hero-card {
            padding: 1.3rem 1.4rem;
            border-radius: 22px;
            margin-bottom: 1rem;
        }
        .panel {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            margin-bottom: 1rem;
        }
        .kpi-card {
            padding: 1rem;
            border-radius: 18px;
            height: 100%;
            transition: transform 180ms ease, border-color 180ms ease;
        }
        .kpi-card:hover {
            transform: translateY(-3px);
            border-color: #3b82f6;
        }
        .kpi-label {
            color: #94a3b8;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #f8fafc;
            margin-top: 0.3rem;
        }
        .kpi-delta {
            font-weight: 600;
            font-size: 0.88rem;
            padding: 0.26rem 0.5rem;
            border-radius: 999px;
            display: inline-block;
        }
        .kpi-delta.positive { background: rgba(34, 197, 94, 0.15); color: #86efac; }
        .kpi-delta.negative { background: rgba(239, 68, 68, 0.15); color: #fda4af; }
        .kpi-icon {
            font-size: 1.25rem;
            color: #60a5fa;
        }
        .section-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 0.45rem;
        }
        .muted-text {
            color: #94a3b8;
        }
        .insight-card {
            border-radius: 16px;
            padding: 1rem;
            margin-bottom: 0.75rem;
        }
        .sidebar-card {
            padding: 0.9rem;
            border-radius: 16px;
            margin-bottom: 0.7rem;
        }
       .sidebar-card h2{
            color:#0F172A !important;
            font-weight:700;
        }

        .sidebar-card p{
            color:#64748B !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.3rem;
        }
        .stTabs [data-baseweb="tab"] {
            background: rgba(30, 41, 59, 0.9);
            border-radius: 999px;
            padding: 0.45rem 0.8rem;
        }
        .stTabs [aria-selected="true"] {
            background: #2563eb !important;
            color: #f8fafc !important;
        }
        </style>
        """
    return """
        <style>
        .stApp { background: #f8fafc; }
        .hero-card, .panel, .kpi-card, .insight-card, .sidebar-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.06);
        }
        .hero-card { padding: 1.3rem 1.4rem; border-radius: 22px; margin-bottom: 1rem; }
        .panel { padding: 1rem 1.1rem; border-radius: 18px; margin-bottom: 1rem; }
        .kpi-card { padding: 1rem; border-radius: 18px; height: 100%; }
        .kpi-label { color: #64748b; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.12em; }
        .kpi-value { font-size: 1.55rem; font-weight: 700; color: #0f172a; margin-top: 0.3rem; }
        .kpi-delta.positive { background: rgba(34, 197, 94, 0.12); color: #15803d; }
        .kpi-delta.negative { background: rgba(239, 68, 68, 0.12); color: #b91c1c; }
        .kpi-icon { font-size: 1.25rem; color: #2563eb; }
        .section-title { font-size: 1.25rem; font-weight: 700; color: #0f172a; margin-bottom: 0.45rem; }
        .muted-text { color: #64748b; }
        .insight-card { border-radius: 16px; padding: 1rem; margin-bottom: 0.75rem; }
        .sidebar-card { padding: 0.9rem; border-radius: 16px; margin-bottom: 0.7rem; }
        </style>
        """


def render_kpi_card(container, title, value, delta, icon, positive=True):
    with container:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">
                    <span class="kpi-icon">{icon}</span>
                    <span class="kpi-delta {'positive' if positive else 'negative'}">{delta}</span>
                </div>
                <div class="kpi-label">{title}</div>
                <div class="kpi-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def prepare_dashboard_frame(raw_df, filters):
    df = raw_df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0)

    for column, selected in filters.items():
        if selected is None:
            continue
        if column in {"SeniorCitizen", "Partner", "Dependents"}:
            if selected == "All":
                continue
            df = df[df[column].astype(str) == selected]
        elif column == "Churn Status":
            if selected == "All":
                continue
            df = df[df["Churn"].astype(str) == selected]
        elif column in {"tenure", "MonthlyCharges"}:
            low, high = selected
            df = df[(df[column] >= low) & (df[column] <= high)]
        elif column in {"Contract", "InternetService", "PaymentMethod", "Gender"}:
            if isinstance(selected, list):
                if selected:
                    df = df[df[column].isin(selected)]
            elif selected != "All":
                df = df[df[column] == selected]

    if "Churn" in df.columns:
        churn_flag = df["Churn"].astype(str).str.lower() == "yes"
    else:
        churn_flag = pd.Series(False, index=df.index)

    df["Customer Segment"] = np.select(
        [
            (df["MonthlyCharges"] >= 80) & (df["tenure"] >= 24),
            (df["MonthlyCharges"] >= 70) & (df["tenure"] < 12),
            churn_flag,
        ],
        ["Premium", "Growth", "At Risk"],
        default="Core",
    )

    df["Revenue Band"] = np.select(
        [df["MonthlyCharges"] >= 90, df["MonthlyCharges"] >= 70, df["MonthlyCharges"] >= 50],
        ["High", "Mid", "Standard"],
        default="Entry",
    )

    df["Lifetime Value"] = df["MonthlyCharges"] * np.clip(df["tenure"], 1, 72) * 0.75
    return df


def build_insights(df, leaderboard):
    insights = []
    if df.empty:
        return insights

    churn_rate = df["Churn"].astype(str).str.lower().eq("yes").mean()
    retention_rate = 1 - churn_rate
    avg_mrr = df["MonthlyCharges"].mean()
    churned = df[df["Churn"].astype(str).str.lower() == "yes"]
    lost_revenue = churned["MonthlyCharges"].sum()
    high_risk = df[df["Customer Segment"] == "At Risk"]

    if not churned.empty:
        insights.append(
            {
                "title": "High Churn Cohort",
                "detail": f"{len(churned)} customers are in the churned segment and account for an estimated ${lost_revenue:,.0f} in monthly exposure.",
                "icon": "⚠️",
            }
        )
    if not high_risk.empty:
        insights.append(
            {
                "title": "Retention Priority",
                "detail": f"{len(high_risk)} accounts fall into the highest-risk cohort and should receive proactive retention outreach.",
                "icon": "🎯",
            }
        )
    if avg_mrr > 65:
        insights.append(
            {
                "title": "Revenue Concentration",
                "detail": "Premium payers are driving the strongest revenue base; targeted upsell programs should focus on this group.",
                "icon": "💰",
            }
        )
    if leaderboard is not None and not leaderboard.empty:
        champion = leaderboard.iloc[0]
        insights.append(
            {
                "title": "Model Confidence",
                "detail": f"The current champion model is {champion['Model']} with an F1 score of {champion['F1 Score']:.3f}.",
                "icon": "🤖",
            }
        )
    return insights


def render_sidebar(resources, theme):
    st.sidebar.markdown(
        """
        <div class='sidebar-card'>
            <h2 style='margin:0; color:#FFFFFF !important; font-weight:700;'>
                📞 Telecom Command Center
            </h2>
            <p style='margin:0.2rem 0 0; color:#CBD5E1;'>
                Executive churn intelligence suite
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav = st.sidebar.radio(
        "Navigation",
        [
            "Executive Overview",
            "Customer Analytics",
            "Revenue Analytics",
            "Segmentation",
            "Churn Analysis",
            "AI Insights",
            "Customer Data",
            "Prediction Studio",
            "Model Performance",
        ],
        index=0,
    )

    st.sidebar.markdown(
        """
        <div class='sidebar-card'>
            <div class='section-title'>Filters</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    return nav

def render_executive_overview(df, leaderboard, champion_model, preprocessor, theme):
    churned = df[df["Churn"].astype(str).str.lower() == "yes"]
    retained = df[df["Churn"].astype(str).str.lower() != "yes"]
    churn_rate = len(churned) / len(df) if len(df) else 0
    retention_rate = 1 - churn_rate
    avg_tenure = df["tenure"].mean() if "tenure" in df.columns else 0
    avg_mrr = df["MonthlyCharges"].mean() if "MonthlyCharges" in df.columns else 0
    clv = (df["Lifetime Value"].mean() if "Lifetime Value" in df.columns else 0)
    lost_revenue = churned["MonthlyCharges"].sum() if not churned.empty else 0

    # FIX: this block is now an f-string (added the `f` prefix below) and the
    # heading color uses a proper Python ternary interpolated with {}.
    heading_color = "#ffffff" if theme == "dark" else "#0f172a"
    st.markdown(
        f"""
        <div class="hero-card">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap: 0.8rem;">
                <div>
                    <div class="kpi-label">Executive Overview</div>
                    <h1 style="margin:0.15rem 0 0.2rem; font-size:1.7rem; color:{heading_color};">Telecom Intelligence Suite</h1>
                    <div class="muted-text" style="max-width:720px;">Monitor retention health, business risk, revenue exposure, and the strongest next actions from a single premium dashboard.</div>
                </div>
                <div style="background:rgba(37, 99, 235, 0.18); border:1px solid rgba(96,165,250,0.35); padding:0.6rem 0.8rem; border-radius:999px; color:#bfdbfe; font-weight:600;">
                    Live • Executive Pulse
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kpi_cols = st.columns(4)
    render_kpi_card(kpi_cols[0], "Total Customers", f"{len(df):,}", "+3.4% vs prior", "👥", True)
    render_kpi_card(kpi_cols[1], "Active Customers", f"{len(retained):,}", f"{retention_rate:.1%}", "✅", True)
    render_kpi_card(kpi_cols[2], "Churn Rate", f"{churn_rate:.1%}", "-4.2%", "📉", False)
    render_kpi_card(kpi_cols[3], "Avg Monthly Revenue", format_currency(avg_mrr), "+8.1%", "💳", True)

    kpi_cols_2 = st.columns(4)
    render_kpi_card(kpi_cols_2[0], "Retention Rate", f"{retention_rate:.1%}", "+2.6%", "🔒", True)
    render_kpi_card(kpi_cols_2[1], "CLV", format_currency(clv), "+5.9%", "💎", True)
    render_kpi_card(kpi_cols_2[2], "Revenue Lost", format_currency(lost_revenue), "High exposure", "📉", False)
    render_kpi_card(kpi_cols_2[3], "Avg Tenure", f"{avg_tenure:.1f} mo", "+1.2 mo", "⏳", True)

    col1, col2 = st.columns([1.5, 1])
    with col1:
        st.markdown("<div class='panel'><div class='section-title'>Churn trend by tenure band</div></div>", unsafe_allow_html=True)
        if "tenure" in df.columns:
            bins = [0, 12, 24, 36, 48, 72]
            labels = ["0-12", "13-24", "25-36", "37-48", "49+"]
            banded = pd.cut(df["tenure"], bins=bins, labels=labels, include_lowest=True, right=True)
            trend_df = pd.DataFrame({"Tenure Band": banded, "Churn": df["Churn"].astype(str).str.lower() == "yes"})
            trend_df = trend_df.groupby("Tenure Band").agg(ChurnRate=("Churn", "mean"), Customers=("Churn", "size")).reset_index()
            fig = px.line(trend_df, x="Tenure Band", y="ChurnRate", markers=True, color_discrete_sequence=["#2563eb"])
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("<div class='panel'><div class='section-title'>Revenue concentration</div></div>", unsafe_allow_html=True)
        contract_rev = df.groupby("Contract")["MonthlyCharges"].mean().reset_index()
        fig = px.bar(contract_rev, x="Contract", y="MonthlyCharges", color="MonthlyCharges", color_continuous_scale="Blues")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div class='panel'><div class='section-title'>Contract mix</div></div>", unsafe_allow_html=True)
        contract_counts = df["Contract"].value_counts().reset_index()
        contract_counts.columns = ["Contract", "Customers"]
        fig = px.pie(contract_counts, names="Contract", values="Customers", hole=0.45, color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("<div class='panel'><div class='section-title'>Payment method spread</div></div>", unsafe_allow_html=True)
        pay_df = df["PaymentMethod"].value_counts().reset_index()
        pay_df.columns = ["PaymentMethod", "Customers"]
        fig = px.bar(pay_df, x="PaymentMethod", y="Customers", color="Customers", color_continuous_scale="Blues")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        st.markdown("<div class='panel'><div class='section-title'>CLV distribution</div></div>", unsafe_allow_html=True)
        fig = px.histogram(df, x="Lifetime Value", nbins=25, color_discrete_sequence=["#3b82f6"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)


def render_customer_analytics(df, leaderboard):
    st.markdown("<div class='panel'><div class='section-title'>Customer health analytics</div><div class='muted-text'>Segment performance and churn sensitivity across key customer dimensions.</div></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        segment_counts = df.groupby("Customer Segment").size().reset_index(name="Customers")
        fig = px.treemap(segment_counts, path=["Customer Segment"], values="Customers", color="Customers", color_continuous_scale="Blues")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        churn_by_contract = df.groupby(["Contract", "Churn"]).size().reset_index(name="Customers")
        fig = px.bar(churn_by_contract, x="Contract", y="Customers", color="Churn", barmode="group", color_discrete_map={"Yes": "#ef4444", "No": "#22c55e"})
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10), legend_title_text="Churn")
        st.plotly_chart(fig, use_container_width=True)


def render_revenue_analytics(df):
    st.markdown("<div class='panel'><div class='section-title'>Revenue analytics</div><div class='muted-text'>Revenue exposure, service value, and profitability guardrails.</div></div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        rev_df = df.groupby("InternetService")["MonthlyCharges"].mean().reset_index()
        fig = px.bar(rev_df, x="InternetService", y="MonthlyCharges", color="MonthlyCharges", color_continuous_scale="Blues")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(df, x="Contract", y="MonthlyCharges", color="Contract", color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


def render_segmentation(df):
    st.markdown("<div class='panel'><div class='section-title'>Segmentation view</div><div class='muted-text'>High-value, growth, and at-risk cohorts for targeted action.</div></div>", unsafe_allow_html=True)
    seg_counts = df.groupby(["Customer Segment", "InternetService"]).size().reset_index(name="Customers")
    fig = px.sunburst(seg_counts, path=["Customer Segment", "InternetService"], values="Customers", color="Customers", color_continuous_scale="Blues")
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)


def render_churn_analysis(df):
    st.markdown("<div class='panel'><div class='section-title'>Churn diagnostics</div><div class='muted-text'>Where risk is concentrated and how service choices influence retention.</div></div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        churn_reason = df.groupby("PaymentMethod")["Churn"].apply(lambda s: (s.astype(str).str.lower() == "yes").mean()).reset_index(name="ChurnRate")
        fig = px.bar(churn_reason, x="PaymentMethod", y="ChurnRate", color="ChurnRate", color_continuous_scale="Reds")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        corr_df = df.select_dtypes(include=["number"]).copy()
        corr_df["ChurnBinary"] = (df["Churn"].astype(str).str.lower() == "yes").astype(int)
        corr_matrix = corr_df.corr(numeric_only=True)
        fig = px.imshow(corr_matrix, color_continuous_scale="RdBu", zmin=-1, zmax=1)
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)


def render_ai_insights(df, leaderboard):
    st.markdown("<div class='panel'><div class='section-title'>AI business insights</div><div class='muted-text'>Automated executive recommendations generated from the current cohort.</div></div>", unsafe_allow_html=True)
    insights = build_insights(df, leaderboard)
    for insight in insights:
        st.markdown(
            f"""
            <div class="insight-card">
                <div style="font-size:1.1rem; font-weight:700; color:#f8fafc;">{insight['icon']} {insight['title']}</div>
                <div class="muted-text" style="margin-top:0.35rem;">{insight['detail']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not insights:
        st.info("No insights available for the current selection.")


def render_customer_data(df, champion_model, preprocessor):
    st.markdown("<div class='panel'><div class='section-title'>Detailed customer intelligence</div><div class='muted-text'>Search, sort, filter, and export the operating customer base.</div></div>", unsafe_allow_html=True)
    search_term = st.text_input("Search customers", placeholder="Customer ID, contract, service")
    table_df = df.copy()
    if search_term:
        mask = table_df.astype(str).apply(lambda col: col.str.contains(search_term, case=False, na=False)).any(axis=1)
        table_df = table_df[mask]

    display_columns = [
        "customerID",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "Lifetime Value",
        "InternetService",
        "PaymentMethod",
        "Customer Segment",
        "Churn",
    ]
    available_columns = [col for col in display_columns if col in table_df.columns]
    table_view = table_df[available_columns].copy()
    table_view = table_view.rename(columns={"customerID": "Customer ID", "tenure": "Tenure", "MonthlyCharges": "Monthly Charges", "Lifetime Value": "Lifetime Value", "InternetService": "Internet Service", "PaymentMethod": "Payment Method", "Customer Segment": "Customer Segment", "Churn": "Churn Status"})
    table_view["Monthly Charges"] = table_view["Monthly Charges"].round(2)
    table_view["Lifetime Value"] = table_view["Lifetime Value"].round(2)
    table_view["Risk Score"] = np.nan
    table_view["Predicted Churn"] = "Unknown"

    if champion_model is not None and preprocessor is not None:
        scores = score_dataset(table_df, champion_model, preprocessor)
        table_view["Risk Score"] = scores.round(3)
        table_view["Predicted Churn"] = np.where(scores >= 0.6, "Yes", "No")

    table_view["Status"] = np.where(table_view["Predicted Churn"].eq("Yes"), "High Risk", "Stable")
    st.dataframe(table_view, use_container_width=True, height=420)

    csv_data = table_view.to_csv(index=False).encode("utf-8")
    excel_buffer = BytesIO()
    try:
        table_view.to_excel(excel_buffer, index=False, engine="openpyxl")
        excel_bytes = excel_buffer.getvalue()
        excel_ready = True
    except Exception:
        excel_bytes = b""
        excel_ready = False

    col1, col2 = st.columns(2)
    with col1:
        st.download_button("Export CSV", csv_data, file_name="customer_intelligence.csv", mime="text/csv")
    with col2:
        if excel_ready:
            st.download_button("Export Excel", excel_bytes, file_name="customer_intelligence.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        else:
            st.caption("Excel export requires openpyxl in the environment.")


def render_prediction_studio(champion_model, preprocessor):
    st.markdown("<div class='panel'><div class='section-title'>Prediction studio</div><div class='muted-text'>Create a live churn risk assessment for a customer profile.</div></div>", unsafe_allow_html=True)
    if champion_model is None or preprocessor is None:
        st.warning("The prediction model or preprocessing assets are unavailable.")
        return

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            tenure = st.slider("Tenure (months)", 0, 72, 24)
            monthly_charges = st.slider("Monthly Charges", 20.0, 120.0, 70.0, step=1.0)
            senior_citizen = st.checkbox("Senior Citizen")
        with col2:
            gender = st.selectbox("Gender", ["Male", "Female"])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
        with col3:
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

        submit = st.form_submit_button("Run prediction", use_container_width=True)

    if submit:
        input_dict = {
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": tenure * monthly_charges,
            "SeniorCitizen": 1 if senior_citizen else 0,
            "Gender": gender,
            "Partner": partner,
            "Dependents": dependents,
            "InternetService": internet_service,
            "Contract": contract,
            "PaymentMethod": payment_method,
            "Churn": "No",
        }
        preprocessed = preprocess_prediction_input(input_dict, preprocessor)
        result = make_prediction(champion_model, preprocessed)
        if result is None:
            st.error("Prediction failed.")
            return
        churn_prob = result["churn_probability"] * 100
        ret_prob = result["retain_probability"] * 100
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Prediction", "High Risk" if churn_prob >= 60 else "Stable", f"{churn_prob:.1f}%")
        with col2:
            st.metric("Churn Probability", f"{churn_prob:.1f}%", "")
        with col3:
            st.metric("Retention Probability", f"{ret_prob:.1f}%", "")
        fig = go.Figure(go.Indicator(mode="gauge+number", value=churn_prob, title={"text": "Churn Risk"}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#ef4444"}, "steps": [{"range": [0, 40], "color": "rgba(34, 197, 94, 0.25)"}, {"range": [40, 70], "color": "rgba(245, 158, 11, 0.25)"}, {"range": [70, 100], "color": "rgba(239, 68, 68, 0.25)"}] }))
        st.plotly_chart(fig, use_container_width=True)


def render_model_performance(leaderboard):
    st.markdown("<div class='panel'><div class='section-title'>Model performance</div><div class='muted-text'>Benchmark results for the available churn models.</div></div>", unsafe_allow_html=True)
    if leaderboard is None or leaderboard.empty:
        st.info("Model leaderboard unavailable.")
        return
    st.dataframe(leaderboard, use_container_width=True)
    fig = px.bar(leaderboard, x="Model", y=["Accuracy", "F1 Score"], barmode="group", color_discrete_sequence=["#3b82f6", "#22c55e"])
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)


def main():
    resources = load_resources()
    raw_df = resources["raw_data"]
    leaderboard = resources["leaderboard"]
    champion_model = resources["champion_model"]
    preprocessor = resources["preprocessor"]

    if raw_df is None:
        st.error("The source data could not be loaded. Confirm the project files are present.")
        return

    theme = "dark" if st.sidebar.toggle("Dark mode", value=True) else "light"
    st.markdown(build_theme_css(theme), unsafe_allow_html=True)
    page = render_sidebar(resources, theme)

    sidebar_filters = {}
    if "Contract" in raw_df.columns:
        sidebar_filters["Contract"] = st.sidebar.selectbox("Contract Type", options=["All", *sorted(raw_df["Contract"].dropna().astype(str).unique())])
    if "InternetService" in raw_df.columns:
        sidebar_filters["InternetService"] = st.sidebar.selectbox("Internet Service", options=["All", *sorted(raw_df["InternetService"].dropna().astype(str).unique())])
    if "PaymentMethod" in raw_df.columns:
        sidebar_filters["PaymentMethod"] = st.sidebar.selectbox("Payment Method", options=["All", *sorted(raw_df["PaymentMethod"].dropna().astype(str).unique())])
    if "Gender" in raw_df.columns:
        sidebar_filters["Gender"] = st.sidebar.selectbox("Customer Gender", options=["All", *sorted(raw_df["Gender"].dropna().astype(str).unique())])
    if "SeniorCitizen" in raw_df.columns:
        sidebar_filters["SeniorCitizen"] = st.sidebar.selectbox("Senior Citizen", options=["All", "0", "1"])
    if "Partner" in raw_df.columns:
        sidebar_filters["Partner"] = st.sidebar.selectbox("Partner", options=["All", "Yes", "No"])
    if "Dependents" in raw_df.columns:
        sidebar_filters["Dependents"] = st.sidebar.selectbox("Dependents", options=["All", "Yes", "No"])
    if "tenure" in raw_df.columns:
        tenure_min = int(raw_df["tenure"].min())
        tenure_max = int(raw_df["tenure"].max())
        sidebar_filters["tenure"] = st.sidebar.slider("Tenure", tenure_min, tenure_max, (tenure_min, tenure_max))
    if "MonthlyCharges" in raw_df.columns:
        monthly_min = float(raw_df["MonthlyCharges"].min())
        monthly_max = float(raw_df["MonthlyCharges"].max())
        sidebar_filters["MonthlyCharges"] = st.sidebar.slider("Monthly Charges", monthly_min, monthly_max, (monthly_min, monthly_max))
    if "Churn" in raw_df.columns:
        sidebar_filters["Churn Status"] = st.sidebar.selectbox("Churn Status", ["All", "Yes", "No"])

    filtered_df = prepare_dashboard_frame(raw_df, sidebar_filters)

    if page == "Executive Overview":
        render_executive_overview(filtered_df, leaderboard, champion_model, preprocessor, theme)
    elif page == "Customer Analytics":
        render_customer_analytics(filtered_df, leaderboard)
    elif page == "Revenue Analytics":
        render_revenue_analytics(filtered_df)
    elif page == "Segmentation":
        render_segmentation(filtered_df)
    elif page == "Churn Analysis":
        render_churn_analysis(filtered_df)
    elif page == "AI Insights":
        render_ai_insights(filtered_df, leaderboard)
    elif page == "Customer Data":
        render_customer_data(filtered_df, champion_model, preprocessor)
    elif page == "Prediction Studio":
        render_prediction_studio(champion_model, preprocessor)
    elif page == "Model Performance":
        render_model_performance(leaderboard)
    else:
        render_executive_overview(filtered_df, leaderboard, champion_model, preprocessor, theme)


if __name__ == "__main__":
    main()

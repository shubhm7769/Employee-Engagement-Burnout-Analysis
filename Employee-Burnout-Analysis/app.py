"""Simplified HR Analytics Dashboard — 4 Tabs, 4 KPIs, 3 Filters, Logistic Regression.

Uses a clean navy/blue/teal/rose executive palette with 100% synthetic demo data
(NOT real Palo Alto Networks employee records).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import utils

st.set_page_config(page_title="HR Analytics | Burnout & Engagement", page_icon="📊", layout="wide")

INK = "#0F172A"
BLUE = "#2563EB"
NAVY = "#1E3A5F"
TEAL = "#0D9488"
INDIGO = "#4F46E5"
AMBER = "#D97706"
ROSE = "#E11D48"
SLATE = "#64748B"
LIGHT = "#94A3B8"
BORDER = "#E2E8F0"

st.markdown("""<style>
  .stApp { background-color: #F4F7FB; }
  .block-container { padding-top: 1.2rem; max-width: 1320px; }
  section[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E2E8F0; }
  .header {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
  }
  .header h1 { font-size: 1.42rem; font-weight: 700; color: #FFFFFF; margin: 0.15rem 0 0.25rem 0; }
  .header p { font-size: 0.86rem; color: #CBD5E1; margin: 0; }
  .kicker { font-size: 0.70rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #93C5FD; }
  .banner {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #D97706;
    padding: 0.52rem 0.9rem;
    font-size: 0.81rem;
    color: #92400E;
    border-radius: 6px;
    margin-bottom: 0.95rem;
  }
  .kpi {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid var(--accent, #2563EB);
    border-radius: 10px;
    padding: 0.88rem 1rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
  }
  .kpi small { font-size: 0.70rem; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; font-weight: 600; }
  .kpi div { font-size: 1.52rem; font-weight: 700; color: #0F172A; margin-top: 0.18rem; }
  .card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #2563EB;
    border-radius: 8px;
    padding: 0.78rem 1rem;
    margin-bottom: 0.55rem;
    font-size: 0.85rem;
    color: #334155;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
  }
  .card-rec { border-left-color: #0D9488; }
  .risk-low { background:#ECFDF5; border:1px solid #A7F3D0; color:#065F46; border-radius:8px; padding:.65rem .9rem; font-size:.86rem; margin-top:.4rem; }
  .risk-mod { background:#FFFBEB; border:1px solid #FDE68A; color:#92400E; border-radius:8px; padding:.65rem .9rem; font-size:.86rem; margin-top:.4rem; }
  .risk-high { background:#FFF1F2; border:1px solid #FECDD3; color:#9F1239; border-radius:8px; padding:.65rem .9rem; font-size:.86rem; margin-top:.4rem; }
  .footer { text-align: center; font-size: 0.75rem; color: #64748B; border-top: 1px solid #E2E8F0; padding-top: 0.75rem; margin-top: 1.4rem; }
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_dataset():
    return utils.clean_data(utils.load_data())


@st.cache_resource(show_spinner="Training Logistic Regression model...")
def get_model(row_count: int, records: list[dict]):
    _ = row_count
    return utils.train_logistic_regression(pd.DataFrame(records), random_state=42)


def style_fig(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=INK), x=0),
        height=height,
        margin=dict(l=12, r=12, t=42, b=20),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(size=11, color=INK),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom", title=dict(text="")),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER)
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", linecolor=BORDER)
    return fig


def add_trendline(fig: go.Figure, x: pd.Series, y: pd.Series) -> None:
    if len(x) >= 3 and x.nunique() >= 2:
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 40)
        fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name="Trend", line=dict(color=NAVY, dash="dash", width=2.0), hoverinfo="skip"))


def main() -> None:
    try:
        df_all, quality = get_dataset()
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        st.stop()

    all_depts = sorted(df_all["Department"].unique())
    all_genders = sorted(df_all["Gender"].unique())

    # Sidebar: 3 simple filters (Department, Gender, Job Role)
    with st.sidebar:
        st.markdown("### Filters")
        if st.button("Reset Filters", width="stretch"):
            for k in ("f_dept", "f_gender", "f_role", "_prev_dept"):
                st.session_state.pop(k, None)
            st.rerun()

        sel_depts = st.multiselect("Department", all_depts, default=all_depts, key="f_dept")
        sel_genders = st.multiselect("Gender", all_genders, default=all_genders, key="f_gender")

        role_pool = df_all[df_all["Department"].isin(sel_depts)] if sel_depts else df_all
        avail_roles = sorted(role_pool["Job_Role"].unique())
        sig = tuple(sorted(sel_depts))
        if "f_role" not in st.session_state or st.session_state.get("_prev_dept") != sig:
            st.session_state["_prev_dept"], st.session_state["f_role"] = sig, avail_roles
        else:
            st.session_state["f_role"] = [r for r in st.session_state["f_role"] if r in avail_roles]
        sel_roles = st.multiselect("Job Role", avail_roles, key="f_role")

        st.markdown("---")
        st.caption("Dataset: 1,000 synthetic records (`seed=42`). Not real Palo Alto Networks data.")

    df = utils.filter_data(df_all, sel_depts, sel_genders, sel_roles)

    st.markdown(
        f'<div class="header"><div class="kicker">People Analytics Portfolio Project</div>'
        f'<h1>{utils.PROJECT_TITLE}</h1>'
        f'<p>Simple, interactive diagnostics of engagement, satisfaction, workload, burnout score, and attrition.</p></div>'
        f'<div class="banner">{utils.SYNTHETIC_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

    if df.empty:
        st.warning("No records match your filters. Adjust them or click **Reset Filters**.")
        return

    # 4 Main KPI Cards with clean semantic accent colors
    k = utils.compute_kpis(df)
    for col, (label, value, color) in zip(st.columns(4), [
        ("Total Employees", f"{k['total']:,}", BLUE),
        ("Average Satisfaction", f"{k['sat']:.2f} / 5", TEAL),
        ("Average Engagement", f"{k['eng']:.1f} / 100", INDIGO),
        ("Attrition Rate", f"{k['attr_pct']:.1f}%", ROSE),
    ]):
        col.markdown(
            f'<div class="kpi" style="--accent:{color}"><small>{label}</small>'
            f'<div style="color:{color}">{value}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    ds = utils.dept_summary(df)
    insights = utils.generate_insights(df)
    recs = utils.generate_recommendations(df)

    # 4 Clean Tabs
    tab_overview, tab_emp, tab_ml, tab_reports = st.tabs([
        "Overview",
        "Employee Analysis",
        "ML Prediction",
        "Insights & Reports",
    ])

    # Tab 1: Overview (Department headcount, satisfaction & attrition)
    with tab_overview:
        c1, c2 = st.columns(2)
        with c1:
            fig_cnt = px.bar(ds.sort_values("Employees"), x="Employees", y="Department", orientation="h", text="Employees", color_discrete_sequence=[BLUE])
            fig_cnt.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(style_fig(fig_cnt, "Employees by Department"), width="stretch")
        with c2:
            sat_ds = ds.sort_values("Avg_Satisfaction")
            fig_sat = px.bar(sat_ds, x="Avg_Satisfaction", y="Department", orientation="h", text=sat_ds["Avg_Satisfaction"].map(lambda v: f"{v:.2f}"), color_discrete_sequence=[TEAL])
            fig_sat.add_vline(x=k["sat"], line_dash="dash", line_color=NAVY)
            fig_sat.update_traces(textposition="outside", cliponaxis=False)
            fig_sat.update_xaxes(range=[0, 5.2])
            st.plotly_chart(style_fig(fig_sat, "Department-Wise Satisfaction (1–5)"), width="stretch")

        att_ds = ds.sort_values("Attrition_Rate")
        fig_att = px.bar(
            att_ds, x="Attrition_Rate", y="Department", orientation="h",
            text=att_ds["Attrition_Rate"].map(lambda v: f"{v:.1f}%"),
            color="Attrition_Rate", color_continuous_scale=["#FECDD3", "#FB7185", "#E11D48", "#9F1239"],
        )
        fig_att.add_vline(x=k["attr_pct"], line_dash="dash", line_color=NAVY)
        fig_att.update_traces(textposition="outside", cliponaxis=False)
        fig_att.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig_att, "Attrition Rate by Department (%)", height=320), width="stretch")

        st.markdown("#### Department Summary")
        st.dataframe(ds, width="stretch", hide_index=True)

    # Tab 2: Employee Analysis (Engagement, Burnout, Overtime & Correlations)
    with tab_emp:
        st.caption(utils.CLINICAL_DISCLAIMER)
        c1, c2 = st.columns(2)
        with c1:
            fig_eng = px.histogram(df, x="Engagement_Score", nbins=22, color_discrete_sequence=[INDIGO])
            fig_eng.add_vline(x=k["eng"], line_dash="dash", line_color=NAVY)
            st.plotly_chart(style_fig(fig_eng, "Engagement Score Distribution (0–100)"), width="stretch")
        with c2:
            burn_df = df.copy()
            burn_df["Tier"] = np.where(burn_df["Burnout_Score"] >= utils.HIGH_BURNOUT, "High (65+)", "Low / Moderate (<65)")
            fig_burn = px.histogram(burn_df, x="Burnout_Score", nbins=22, color="Tier", color_discrete_map={"Low / Moderate (<65)": "#60A5FA", "High (65+)": ROSE})
            fig_burn.add_vline(x=utils.HIGH_BURNOUT, line_dash="dash", line_color="#9F1239")
            st.plotly_chart(style_fig(fig_burn, "Burnout Score Distribution (Synthetic, 0–100)"), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            fig_ot = px.scatter(df, x="Overtime_Hours", y="Burnout_Score", color="Attrition", color_discrete_map={"No": "#60A5FA", "Yes": ROSE}, opacity=0.75, hover_data=["Employee_ID", "Department", "Work_Hours"])
            add_trendline(fig_ot, df["Overtime_Hours"], df["Burnout_Score"])
            st.plotly_chart(style_fig(fig_ot, "Overtime Hours vs Burnout Score"), width="stretch")
        with c4:
            corr_cols = ["Work_Hours", "Overtime_Hours", "Job_Satisfaction", "Work_Life_Balance", "Engagement_Score", "Stress_Level", "Burnout_Score", "Absenteeism_Days", "Manager_Support"]
            corr = df[corr_cols].corr().round(2)
            lbls = [c.replace("_", " ") for c in corr_cols]
            fig_hm = go.Figure(go.Heatmap(z=corr.values, x=lbls, y=lbls, zmin=-1, zmax=1, text=corr.values, texttemplate="%{text:.2f}", textfont=dict(size=9), colorscale=[[0, BLUE], [0.5, "#FFFFFF"], [1, ROSE]]))
            fig_hm.update_yaxes(autorange="reversed")
            st.plotly_chart(style_fig(fig_hm, "Key Correlations (Non-Causal)"), width="stretch")

    # Tab 3: ML Prediction (Single model: Logistic Regression)
    with tab_ml:
        ml = get_model(len(df_all), df_all.to_dict("records"))
        st.caption(
            f"Single model: **Logistic Regression** trained on stratified 80/20 split "
            f"({ml['train_size']} train / {ml['test_size']} test). `Employee_ID` excluded; scaling & encoding inside `Pipeline`."
        )

        # Model evaluation metrics & confusion matrix
        m_cols = st.columns(5)
        for col, (m_name, m_val) in zip(m_cols, ml["metrics"].items()):
            col.metric(m_name, f"{m_val:.3f}")

        cm = np.array(ml["confusion_matrix"])
        fig_cm = go.Figure(go.Heatmap(
            z=cm, x=["Predicted No", "Predicted Yes"], y=["Actual No", "Actual Yes"],
            text=cm, texttemplate="%{text}", textfont=dict(size=18),
            colorscale=[[0, "#EFF6FF"], [1, "#1D4ED8"]], showscale=False,
        ))
        fig_cm.update_yaxes(autorange="reversed")
        st.plotly_chart(style_fig(fig_cm, "Confusion Matrix — Logistic Regression (Test Set)", height=280), width="stretch")

        # Employee Input Form
        st.markdown("#### Employee Attrition Predictor")
        p_dept = st.selectbox("Department", all_depts, key="pred_dept")
        role_opts = sorted(df_all[df_all["Department"] == p_dept]["Job_Role"].unique())

        with st.form("attrition_form"):
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                p_role = st.selectbox("Job Role", role_opts)
                p_gen = st.selectbox("Gender", all_genders)
                p_age = st.slider("Age", 22, 62, 34)
                p_tenure = st.slider("Years at Company", 0.2, 20.0, 2.5, step=0.1)
                p_salary = st.number_input("Salary (USD)", 68000, 310000, 140000, step=2000)
            with fc2:
                p_wh = st.slider("Work Hours / Week", 32.0, 65.0, 48.0, step=0.5)
                p_ot = st.slider("Overtime Hours / Week", 0.0, 25.0, 8.0, step=0.5)
                p_abs = st.slider("Absenteeism Days / Yr", 0, 28, 6)
                p_train = st.slider("Training Hours / Yr", 0, 120, 36)
                p_stress = st.slider("Stress Level (1–10)", 1.0, 10.0, 6.8, step=0.1)
            with fc3:
                p_sat = st.slider("Job Satisfaction (1–5)", 1.0, 5.0, 2.8, step=0.1)
                p_wlb = st.slider("Work-Life Balance (1–5)", 1.0, 5.0, 2.4, step=0.1)
                p_eng = st.slider("Engagement Score (0–100)", 0.0, 100.0, 58.0, step=1.0)
                p_burn = st.slider("Burnout Score (0–100)", 0.0, 100.0, 68.0, step=1.0)
                p_mgr = st.slider("Manager Support (1–5)", 1.0, 5.0, 2.9, step=0.1)
                p_growth = st.slider("Career Growth (1–5)", 1.0, 5.0, 2.7, step=0.1)
            submitted = st.form_submit_button("Predict Attrition Risk", type="primary")

        if submitted:
            label, prob, risk = utils.predict_attrition(ml["pipeline"], {
                "Age": p_age, "Gender": p_gen, "Department": p_dept, "Job_Role": p_role, "Salary": p_salary,
                "Years_At_Company": p_tenure, "Work_Hours": p_wh, "Overtime_Hours": p_ot, "Job_Satisfaction": p_sat,
                "Work_Life_Balance": p_wlb, "Engagement_Score": p_eng, "Stress_Level": p_stress, "Burnout_Score": p_burn,
                "Absenteeism_Days": p_abs, "Training_Hours": p_train, "Manager_Support": p_mgr, "Career_Growth": p_growth,
            })
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Predicted Attrition", label)
            rc2.metric("Attrition Probability", f"{prob * 100:.1f}%")
            rc3.metric("Risk Category", risk)
            st.progress(min(max(prob, 0.0), 1.0))
            risk_cls = "risk-low" if risk == "Low" else "risk-mod" if risk == "Moderate" else "risk-high"
            st.markdown(
                f'<div class="{risk_cls}"><b>{risk} Risk ({prob * 100:.1f}%)</b> — '
                f'Demo estimate based on synthetic patterns only; not for real HR decisions.</div>',
                unsafe_allow_html=True,
            )

    # Tab 4: Insights, Recommendations, Data Quality & 2 Downloads
    with tab_reports:
        ci, cr = st.columns(2)
        with ci:
            st.markdown("#### Dynamic HR Insights (Filtered Data)")
            for title, detail in insights:
                st.markdown(f'<div class="card"><b>{title}</b><br>{detail}</div>', unsafe_allow_html=True)
        with cr:
            st.markdown("#### Practical HR Recommendations")
            for prio, area, focus, action in recs:
                st.markdown(f'<div class="card card-rec"><b>[{prio}] {area}</b> — <i>{focus}</i><br>{action}</div>', unsafe_allow_html=True)

        st.markdown("#### Data Quality Summary (Full Dataset)")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Rows (Raw → Clean)", f"{quality['raw_rows']} → {quality['cleaned_rows']}")
        q2.metric("Missing (Before → After)", f"{quality['missing_before']} → {quality['missing_after']}")
        q3.metric("Duplicate IDs Removed", quality["dup_ids"])
        q4.metric("Out-of-Range Clipped", quality["clipped"])

        st.markdown("#### Downloads")
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Cleaned CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_employee_data.csv",
            mime="text/csv",
            width="stretch",
        )
        d2.download_button(
            "Download HR Insights Report",
            data=utils.build_insights_report_md(df, insights, recs).encode("utf-8"),
            file_name="hr_insights_report.md",
            mime="text/markdown",
            width="stretch",
        )

        st.dataframe(df[utils.REQUIRED_COLS], width="stretch", hide_index=True, height=300)

    st.markdown(
        '<div class="footer">'
        'Synthetic portfolio data only — NOT real Palo Alto Networks employee records. '
        'Correlations show associations, not causation. Burnout Score is not a medical diagnosis.'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

"""StudentSignals AI — AI-Powered Student Performance Analytics Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from analytics import (
    RiskThresholds,
    build_cohort_snapshot,
    compute_attendance_correlation,
    compute_descriptive_stats,
    compute_linear_trend,
    compute_student_analytics,
    compute_subject_summary,
    normalize_uploaded_dataframe,
)
from data.generate_dataset import generate_synthetic_dataset
from gemini_advisor import (
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    generate_cohort_summary,
    generate_student_report,
    resolve_api_key,
    stream_analytics_copilot,
)

load_dotenv()

DATA_PATH = Path(__file__).resolve().parent / "data" / "student_performance.csv"

RISK_COLORS = {
    "High Risk": "#E11D48",
    "Moderate Risk": "#D97706",
    "On Track": "#059669",
}

st.set_page_config(
    page_title="StudentSignals AI — Student Performance Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .risk-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.8rem;
        color: white;
    }
    .kpi-note {
        font-size: 0.82rem;
        color: #64748b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_default_dataset() -> pd.DataFrame:
    """Load or generate the default synthetic student dataset."""
    if not DATA_PATH.exists():
        return generate_synthetic_dataset(output_path=DATA_PATH)
    return normalize_uploaded_dataframe(pd.read_csv(DATA_PATH))


def build_student_profile_payload(
    raw_df: pd.DataFrame,
    student_row: pd.Series,
) -> Dict[str, Any]:
    """Build a JSON-serializable profile for a single student for Gemini."""
    sid = str(student_row["student_id"])
    s_raw = raw_df[raw_df["student_id"] == sid]

    subject_breakdown = (
        s_raw.groupby("subject", as_index=False)
        .agg(mean_marks=("marks", "mean"), attendance_pct=("attendance_pct", "mean"))
        .round(2)
        .to_dict(orient="records")
    )
    assessment_trend = (
        s_raw.groupby(["assessment_no", "assessment_name"], as_index=False)["marks"]
        .mean()
        .sort_values("assessment_no")
        .round(2)
        .to_dict(orient="records")
    )
    return {
        "student_id": sid,
        "student_name": str(student_row["student_name"]),
        "department": str(student_row["department"]),
        "semester": str(student_row["semester"]),
        "mean_marks": float(student_row["mean_marks"]),
        "marks_variance": float(student_row["marks_variance"]),
        "marks_std": float(student_row["marks_std"]),
        "attendance_pct": float(student_row["attendance_pct"]),
        "z_score": float(student_row["z_score"]),
        "trend_slope": float(student_row["trend_slope"]),
        "trend_r2": float(student_row["trend_r2"]),
        "trend_status": str(student_row["trend_status"]),
        "risk_score": float(student_row["risk_score"]),
        "risk_tier": str(student_row["risk_tier"]),
        "risk_reasons": str(student_row["risk_reasons"]),
        "subject_breakdown": subject_breakdown,
        "assessment_trajectory": assessment_trend,
    }


def render_matplotlib_subject_variance(subject_df: pd.DataFrame) -> plt.Figure:
    """Create a Matplotlib figure comparing subject mean, std dev, and variance."""
    ordered = subject_df.sort_values("mean_marks", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=130)
    fig.patch.set_alpha(0.0)

    y_pos = np.arange(len(ordered))
    ax1.barh(
        y_pos,
        ordered["mean_marks"],
        xerr=ordered["std_dev"],
        color="#2563EB",
        alpha=0.88,
        ecolor="#0F172A",
        capsize=4,
    )
    ax1.axvline(40, color="#E11D48", linestyle="--", linewidth=1.1, label="Pass Mark (40)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ordered["subject"])
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("Mean Marks (± 1 SD)")
    ax1.set_title("Subject Mean & Standard Deviation")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    ax2.barh(y_pos, ordered["variance"], color="#7C3AED", alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Sample Variance (s²)")
    ax2.set_title("Subject Score Variance")
    for idx, val in enumerate(ordered["variance"]):
        ax2.text(val + 1.5, idx, f"{val:.1f}", va="center", fontsize=8.5)
    ax2.set_xlim(0, max(ordered["variance"].max() * 1.2, 10))
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    return fig


def render_sidebar() -> tuple[pd.DataFrame, RiskThresholds, str, str]:
    """Render sidebar controls and return filtered data, thresholds, key, model."""
    st.sidebar.title("StudentSignals AI")
    st.sidebar.caption("PS2 — AI-Powered Student Performance Analytics")

    st.sidebar.subheader("1. Dataset")
    uploaded_file = st.sidebar.file_uploader(
        "Upload custom CSV (optional)",
        type=["csv"],
        help="Supports tidy format (student_id, subject, marks, attendance_pct) or wide subject columns.",
    )

    if uploaded_file is not None:
        try:
            df = normalize_uploaded_dataframe(pd.read_csv(uploaded_file))
            st.sidebar.success(f"Loaded {df['student_id'].nunique()} students from CSV.")
        except Exception as exc:
            st.sidebar.error(f"CSV error: {exc}")
            df = load_default_dataset()
    else:
        df = load_default_dataset()
        if st.sidebar.button("Regenerate Synthetic CSV", use_container_width=True):
            df = generate_synthetic_dataset(seed=int(np.random.randint(1, 9999)), output_path=DATA_PATH)
            st.cache_data.clear()
            st.rerun()

    st.sidebar.subheader("2. Cohort Filters")
    departments = sorted(df["department"].dropna().unique().tolist())
    selected_depts = st.sidebar.multiselect("Department", departments, default=departments)

    semesters = sorted(df["semester"].dropna().unique().tolist())
    selected_sems = st.sidebar.multiselect("Semester", semesters, default=semesters)

    filtered = df[
        df["department"].isin(selected_depts) & df["semester"].isin(selected_sems)
    ].copy()
    if filtered.empty:
        st.sidebar.warning("Filters matched 0 rows; showing full dataset.")
        filtered = df.copy()

    st.sidebar.subheader("3. At-Risk Thresholds")
    min_att = st.sidebar.slider("Min Attendance (%)", 50, 90, 75, 1)
    min_marks = st.sidebar.slider("Min Overall Marks", 30, 75, 50, 1)
    min_subj = st.sidebar.slider("Subject Pass Mark", 25, 60, 40, 1)
    slope_cut = st.sidebar.slider("Declining Slope Cutoff", -5.0, -0.2, -1.5, 0.1)

    thresholds = RiskThresholds(
        min_attendance_pct=float(min_att),
        min_mean_marks=float(min_marks),
        min_subject_marks=float(min_subj),
        declining_slope_cutoff=float(slope_cut),
    )

    st.sidebar.subheader("4. Gemini API")
    api_input = st.sidebar.text_input(
        "GEMINI_API_KEY",
        value="",
        type="password",
        placeholder="Uses env GEMINI_API_KEY if blank",
    )
    resolved_key = resolve_api_key(api_input) or ""
    model_name = st.sidebar.selectbox("Gemini Model", SUPPORTED_MODELS, index=0)

    if resolved_key:
        st.sidebar.success("Gemini API key configured")
    else:
        st.sidebar.info("Add GEMINI_API_KEY to enable live Gemini 4 AI summaries.")

    return filtered, thresholds, resolved_key, model_name


def main() -> None:
    df, thresholds, api_key, model_name = render_sidebar()

    student_df = compute_student_analytics(df, thresholds)
    subject_df = compute_subject_summary(df, pass_mark=thresholds.min_subject_marks)
    corr = compute_attendance_correlation(student_df["attendance_pct"], student_df["mean_marks"])
    overall_stats = compute_descriptive_stats(student_df["mean_marks"])
    att_stats = compute_descriptive_stats(student_df["attendance_pct"])
    cohort_snapshot = build_cohort_snapshot(df, student_df, subject_df, corr, thresholds)

    st.title("StudentSignals AI — Student Performance Analytics")
    st.caption(
        "Descriptive statistics (mean, variance), attendance-performance correlation, "
        "linear trend analysis, early at-risk detection, and Gemini API intelligence."
    )

    # Top KPI strip
    high_risk_count = int((student_df["risk_tier"] == "High Risk").sum())
    mod_risk_count = int((student_df["risk_tier"] == "Moderate Risk").sum())
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Students Analyzed", f"{len(student_df)}")
    k2.metric(
        "Mean Marks ± SD",
        f"{overall_stats['mean']:.1f}",
        f"Var s² = {overall_stats['sample_variance']:.1f}",
    )
    k3.metric(
        "Mean Attendance",
        f"{att_stats['mean']:.1f}%",
        f"SD = {att_stats['std_dev']:.1f}%",
    )
    k4.metric(
        "Attendance–Marks r",
        f"{corr.pearson_r:+.3f}",
        f"p = {corr.pearson_p:.4g}",
    )
    k5.metric(
        "At-Risk Students",
        f"{high_risk_count + mod_risk_count}",
        f"{high_risk_count} High / {mod_risk_count} Mod",
        delta_color="inverse",
    )

    tabs = st.tabs(
        [
            "Overview & At-Risk",
            "Subject-Wise Dashboard",
            "Correlation & Linear Trends",
            "Student Deep Dive & AI Plan",
            "Gemini AI Cohort Copilot",
            "Math & Methodology",
        ]
    )

    # TAB 1: Overview & At-Risk
    with tabs[0]:
        c_left, c_right = st.columns([1.1, 1.4])
        with c_left:
            tier_counts = (
                student_df["risk_tier"]
                .value_counts()
                .reindex(["High Risk", "Moderate Risk", "On Track"], fill_value=0)
                .reset_index()
            )
            tier_counts.columns = ["Risk Tier", "Students"]
            fig_tier = px.bar(
                tier_counts,
                x="Risk Tier",
                y="Students",
                color="Risk Tier",
                color_discrete_map=RISK_COLORS,
                text="Students",
                title="Cohort Risk Tier Distribution",
            )
            fig_tier.update_layout(showlegend=False, height=340)
            st.plotly_chart(fig_tier, use_container_width=True)

        with c_right:
            fig_hist = px.histogram(
                student_df,
                x="mean_marks",
                color="risk_tier",
                nbins=18,
                color_discrete_map=RISK_COLORS,
                title="Overall Student Marks Distribution by Risk Tier",
                labels={"mean_marks": "Mean Marks", "risk_tier": "Risk Tier"},
            )
            fig_hist.add_vline(
                x=thresholds.min_mean_marks,
                line_dash="dash",
                line_color="#E11D48",
                annotation_text=f"Threshold ({thresholds.min_mean_marks:.0f})",
            )
            fig_hist.update_layout(height=340)
            st.plotly_chart(fig_hist, use_container_width=True)

        st.subheader("Student Risk Roster")
        tier_filter = st.multiselect(
            "Filter by Risk Tier",
            ["High Risk", "Moderate Risk", "On Track"],
            default=["High Risk", "Moderate Risk", "On Track"],
        )
        roster = student_df[student_df["risk_tier"].isin(tier_filter)]
        st.dataframe(
            roster[
                [
                    "student_id",
                    "student_name",
                    "department",
                    "semester",
                    "mean_marks",
                    "marks_variance",
                    "attendance_pct",
                    "trend_slope",
                    "trend_status",
                    "z_score",
                    "risk_score",
                    "risk_tier",
                    "risk_reasons",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Analyzed Cohort CSV",
            data=student_df.to_csv(index=False).encode("utf-8"),
            file_name="student_risk_analytics.csv",
            mime="text/csv",
        )

    # TAB 2: Subject-Wise Dashboard
    with tabs[1]:
        st.subheader("Subject-Wise Descriptive Statistics")
        st.dataframe(subject_df, use_container_width=True, hide_index=True)

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            subj_student = (
                df.groupby(["subject", "student_id"], as_index=False)["marks"].mean()
            )
            fig_box = px.box(
                subj_student,
                x="subject",
                y="marks",
                color="subject",
                points="outliers",
                title="Subject-Wise Score Spread (Median, IQR & Outliers)",
                labels={"marks": "Student Mean Marks", "subject": "Subject"},
            )
            fig_box.add_hline(y=thresholds.min_subject_marks, line_dash="dot", line_color="#E11D48")
            fig_box.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig_box, use_container_width=True)

        with col_s2:
            pivot = df.pivot_table(
                index="student_id",
                columns="subject",
                values="marks",
                aggfunc="mean",
            ).loc[student_df["student_id"].head(20)]
            fig_heat = px.imshow(
                pivot.round(1),
                color_continuous_scale="RdYlGn",
                zmin=20,
                zmax=100,
                aspect="auto",
                title="Subject Marks Heatmap (Top 20 Prioritized Students)",
            )
            fig_heat.update_layout(height=380)
            st.plotly_chart(fig_heat, use_container_width=True)

        st.subheader("Matplotlib Statistical Comparison (Mean ± SD & Sample Variance)")
        mpl_fig = render_matplotlib_subject_variance(subject_df)
        st.pyplot(mpl_fig, use_container_width=True)
        plt.close(mpl_fig)

    # TAB 3: Correlation & Linear Trends
    with tabs[2]:
        c_corr1, c_corr2 = st.columns([1.45, 1.0])
        with c_corr1:
            fig_scatter = px.scatter(
                student_df,
                x="attendance_pct",
                y="mean_marks",
                color="risk_tier",
                color_discrete_map=RISK_COLORS,
                hover_data=["student_id", "student_name", "trend_slope", "risk_score"],
                title="Attendance (%) vs. Mean Academic Marks with OLS Regression",
                labels={"attendance_pct": "Attendance (%)", "mean_marks": "Mean Marks"},
            )
            x_line = np.linspace(
                float(student_df["attendance_pct"].min()),
                float(student_df["attendance_pct"].max()),
                50,
            )
            y_line = corr.slope * x_line + corr.intercept
            fig_scatter.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    name=f"OLS Fit (y = {corr.slope:.2f}x + {corr.intercept:.1f})",
                    line=dict(color="#0F172A", width=2.5, dash="dash"),
                )
            )
            fig_scatter.update_layout(height=420)
            st.plotly_chart(fig_scatter, use_container_width=True)

        with c_corr2:
            st.subheader("Correlation Metrics")
            st.metric("Pearson Correlation (r)", f"{corr.pearson_r:+.4f}", f"p-value: {corr.pearson_p:.4e}")
            st.metric("Spearman Rank (ρ)", f"{corr.spearman_rho:+.4f}", f"p-value: {corr.spearman_p:.4e}")
            st.metric("Explained Variance (R²)", f"{corr.r_squared:.4f}", f"Sample n = {corr.n}")
            strength = (
                "Strong" if abs(corr.pearson_r) >= 0.7
                else "Moderate" if abs(corr.pearson_r) >= 0.4
                else "Weak"
            )
            st.info(
                f"**Interpretation:** {strength} {'positive' if corr.pearson_r >= 0 else 'negative'} "
                f"relationship. Each +10% attendance gain corresponds to approximately "
                f"**{corr.slope * 10:+.2f} marks** on average."
            )

        st.subheader("Simple Linear Trends Across Assessments")
        assess_subj = (
            df.groupby(["subject", "assessment_no", "assessment_name"], as_index=False)["marks"]
            .mean()
            .sort_values("assessment_no")
        )
        fig_trends = px.line(
            assess_subj,
            x="assessment_name",
            y="marks",
            color="subject",
            markers=True,
            title="Subject Mean Score Trajectory Across Sequential Assessments",
            labels={"assessment_name": "Assessment", "marks": "Cohort Mean Marks"},
        )
        fig_trends.update_layout(height=360)
        st.plotly_chart(fig_trends, use_container_width=True)

    # TAB 4: Student Deep Dive & AI Plan
    with tabs[3]:
        st.subheader("Individual Student Diagnostics & Gemini AI Intervention Plan")
        student_options = [
            f"{r.student_id} — {r.student_name} ({r.risk_tier}, Score: {r.risk_score})"
            for r in student_df.itertuples(index=False)
        ]
        chosen_label = st.selectbox("Select Student", student_options)
        chosen_id = chosen_label.split(" — ")[0]
        row = student_df[student_df["student_id"] == chosen_id].iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mean Marks", f"{row['mean_marks']:.1f}", f"z = {row['z_score']:+.2f}")
        m2.metric("Attendance", f"{row['attendance_pct']:.1f}%")
        m3.metric("Linear Trend Slope", f"{row['trend_slope']:+.2f} pts", row["trend_status"])
        m4.metric("Risk Tier", row["risk_tier"], f"Risk Score: {row['risk_score']:.1f}/100")
        st.caption(f"**Identified Risk Drivers:** {row['risk_reasons']}")

        s_raw = df[df["student_id"] == chosen_id]
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            subj_avg = s_raw.groupby("subject", as_index=False)["marks"].mean()
            fig_sbar = px.bar(
                subj_avg,
                x="subject",
                y="marks",
                color="marks",
                color_continuous_scale="RdYlGn",
                range_color=[20, 100],
                title=f"{row['student_name']} — Subject Marks",
            )
            fig_sbar.add_hline(y=thresholds.min_subject_marks, line_dash="dash", line_color="#E11D48")
            fig_sbar.update_layout(height=330)
            st.plotly_chart(fig_sbar, use_container_width=True)

        with col_d2:
            traj = (
                s_raw.groupby(["assessment_no", "assessment_name"], as_index=False)["marks"]
                .mean()
                .sort_values("assessment_no")
            )
            slope, intercept, _, _ = compute_linear_trend(traj["assessment_no"], traj["marks"])
            traj["ols_fit"] = slope * traj["assessment_no"] + intercept
            fig_traj = go.Figure()
            fig_traj.add_trace(
                go.Scatter(
                    x=traj["assessment_name"],
                    y=traj["marks"],
                    mode="lines+markers",
                    name="Actual Mean",
                    line=dict(color="#2563EB", width=2.5),
                )
            )
            fig_traj.add_trace(
                go.Scatter(
                    x=traj["assessment_name"],
                    y=traj["ols_fit"],
                    mode="lines",
                    name=f"OLS Trend ({slope:+.2f}/assessment)",
                    line=dict(color="#E11D48", dash="dash"),
                )
            )
            fig_traj.update_layout(
                title=f"{row['student_name']} — Assessment Trend",
                yaxis_title="Marks",
                height=330,
            )
            st.plotly_chart(fig_traj, use_container_width=True)

        if "student_ai_reports" not in st.session_state:
            st.session_state["student_ai_reports"] = {}

        if st.button("Generate Gemini AI Student Summary & Action Plan", type="primary"):
            if not api_key:
                st.warning("Enter your GEMINI_API_KEY in the sidebar to call the Gemini API.")
            else:
                profile = build_student_profile_payload(df, row)
                with st.spinner(f"Calling {model_name} via Google GenAI Interactions API..."):
                    try:
                        report, tokens = generate_student_report(profile, api_key=api_key, model=model_name)
                        st.session_state["student_ai_reports"][chosen_id] = {
                            "report": report,
                            "tokens": tokens,
                            "model": model_name,
                        }
                    except Exception as exc:
                        st.error(f"Gemini API error: {exc}")

        if chosen_id in st.session_state["student_ai_reports"]:
            saved = st.session_state["student_ai_reports"][chosen_id]
            rep = saved["report"]
            st.success(f"Generated with `{saved['model']}` (tokens: {saved['tokens'] or 'N/A'})")
            st.markdown(f"**Summary:** {rep['summary']}")
            st.markdown(f"**Trajectory Assessment:** {rep['performance_trajectory']}")
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                st.markdown("**Key Strengths**")
                for item in rep["key_strengths"]:
                    st.markdown(f"- {item}")
            with r_col2:
                st.markdown("**Primary Risk Drivers**")
                for item in rep["primary_risk_drivers"]:
                    st.markdown(f"- {item}")
            st.markdown("**2-Week Intervention Plan**")
            for idx, step in enumerate(rep["two_week_intervention_plan"], start=1):
                st.markdown(f"{idx}. {step}")
            st.text_area(
                "Draft Advisor Outreach Email",
                value=rep["advisor_outreach_message"],
                height=130,
            )
            st.download_button(
                "Download Student Report (JSON)",
                data=json.dumps(rep, indent=2).encode("utf-8"),
                file_name=f"{chosen_id}_gemini_report.json",
                mime="application/json",
            )

    # TAB 5: Gemini AI Cohort Copilot
    with tabs[4]:
        st.subheader("Gemini AI Cohort Executive Briefing")
        if "cohort_ai_summary" not in st.session_state:
            st.session_state["cohort_ai_summary"] = None

        if st.button("Generate Structured Cohort Briefing", type="primary"):
            if not api_key:
                st.warning("Enter your GEMINI_API_KEY in the sidebar to call the Gemini API.")
            else:
                with st.spinner(f"Synthesizing cohort intelligence with {model_name}..."):
                    try:
                        summary, tokens = generate_cohort_summary(
                            cohort_snapshot, api_key=api_key, model=model_name
                        )
                        st.session_state["cohort_ai_summary"] = {
                            "summary": summary,
                            "tokens": tokens,
                            "model": model_name,
                        }
                    except Exception as exc:
                        st.error(f"Gemini API error: {exc}")

        if st.session_state["cohort_ai_summary"]:
            cs = st.session_state["cohort_ai_summary"]["summary"]
            st.markdown(f"### {cs['executive_headline']}")
            st.write(cs["overall_assessment"])
            st.info(f"**Attendance Impact:** {cs['attendance_impact_insight']}")
            b_col1, b_col2 = st.columns(2)
            with b_col1:
                st.markdown("**Subject Bottlenecks**")
                for b in cs["subject_bottlenecks"]:
                    st.markdown(f"- {b}")
            with b_col2:
                st.markdown("**Recommended Faculty Actions**")
                for a in cs["recommended_faculty_actions"]:
                    st.markdown(f"- {a}")
            st.markdown("**Early Warning Priority Notes**")
            for note in cs["early_warning_priority_notes"]:
                st.markdown(f"- {note}")

        st.divider()
        st.subheader("Streaming Multi-Turn Faculty Copilot")
        st.caption(
            "Ask follow-up questions about your cohort. Uses `client.interactions.create(..., "
            "stream=True, previous_interaction_id=...)` to preserve conversational context."
        )

        if "copilot_messages" not in st.session_state:
            st.session_state["copilot_messages"] = []
        if "copilot_interaction_id" not in st.session_state:
            st.session_state["copilot_interaction_id"] = None

        if st.button("Reset Copilot Conversation"):
            st.session_state["copilot_messages"] = []
            st.session_state["copilot_interaction_id"] = None
            st.rerun()

        for msg in st.session_state["copilot_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_q = st.chat_input(
            "Ask e.g. 'Which 3 students need urgent intervention and why?' or 'Which subject has the highest variance?'"
        )
        if user_q:
            if not api_key:
                st.warning("Enter your GEMINI_API_KEY in the sidebar to chat with the Copilot.")
            else:
                st.session_state["copilot_messages"].append({"role": "user", "content": user_q})
                with st.chat_message("user"):
                    st.markdown(user_q)

                with st.chat_message("assistant"):
                    placeholder = st.empty()
                    full_reply = ""
                    try:
                        for chunk, completed_id, _ in stream_analytics_copilot(
                            user_question=user_q,
                            cohort_snapshot=cohort_snapshot,
                            api_key=api_key,
                            model=model_name,
                            previous_interaction_id=st.session_state["copilot_interaction_id"],
                        ):
                            if chunk:
                                full_reply += chunk
                                placeholder.markdown(full_reply + "▌")
                            if completed_id:
                                st.session_state["copilot_interaction_id"] = completed_id
                        placeholder.markdown(full_reply)
                        st.session_state["copilot_messages"].append(
                            {"role": "assistant", "content": full_reply}
                        )
                    except Exception as exc:
                        st.error(f"Streaming error: {exc}")

    # TAB 6: Math & Methodology
    with tabs[5]:
        st.subheader("Mathematical Formulation")
        st.markdown("#### 1. Mean and Sample Variance")
        st.latex(r"\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i, \qquad s^2 = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2")
        st.markdown("#### 2. Pearson Correlation (Attendance vs. Marks)")
        st.latex(r"r = \frac{\sum_{i=1}^{n}(a_i - \bar{a})(m_i - \bar{m})}{\sqrt{\sum_{i=1}^{n}(a_i - \bar{a})^2 \sum_{i=1}^{n}(m_i - \bar{m})^2}}")
        st.markdown("#### 3. Simple Linear Trend (OLS Across Sequential Assessments)")
        st.latex(r"\hat{y}_t = \beta_0 + \beta_1 t, \qquad \beta_1 = \frac{\sum_{t=1}^{T}(t - \bar{t})(y_t - \bar{y})}{\sum_{t=1}^{T}(t - \bar{t})^2}")
        st.markdown("#### 4. Cohort Standardization & Composite Risk Score")
        st.latex(r"z_i = \frac{\bar{m}_i - \mu_{\text{cohort}}}{\sigma_{\text{cohort}}}")
        st.markdown(
            "Students are flagged as **High Risk**, **Moderate Risk**, or **On Track** based on "
            "attendance deficit, overall mean deficit, negative linear trend slope, failing subjects, and cohort $z$-score."
        )


if __name__ == "__main__":
    main()

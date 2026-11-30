"""Core statistical analysis, trend detection, and at-risk scoring engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class RiskThresholds:
    """Configurable thresholds for classifying at-risk students."""

    min_attendance_pct: float = 75.0
    min_mean_marks: float = 50.0
    min_subject_marks: float = 40.0
    declining_slope_cutoff: float = -1.5


@dataclass(frozen=True)
class CorrelationResult:
    """Pearson and Spearman correlation plus OLS regression parameters."""

    pearson_r: float
    pearson_p: float
    spearman_rho: float
    spearman_p: float
    slope: float
    intercept: float
    r_squared: float
    n: int


def normalize_uploaded_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize either tidy or wide student CSVs into the canonical schema.

    Canonical columns:
        student_id, student_name, department, semester, subject,
        assessment_no, assessment_name, marks, attendance_pct, study_hours_per_week
    """
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower_map = {c.lower(): c for c in df.columns}

    required_tidy = {"student_id", "subject", "marks", "attendance_pct"}
    if required_tidy.issubset(set(lower_map)):
        rename_map = {lower_map[k]: k for k in lower_map}
        df = df.rename(columns=rename_map)
        if "student_name" not in df.columns:
            df["student_name"] = df["student_id"]
        if "department" not in df.columns:
            df["department"] = "General"
        if "semester" not in df.columns:
            df["semester"] = "Current"
        if "assessment_no" not in df.columns:
            df["assessment_no"] = df.groupby(["student_id", "subject"]).cumcount() + 1
        if "assessment_name" not in df.columns:
            df["assessment_name"] = df["assessment_no"].apply(lambda x: f"Assessment {x}")
        if "study_hours_per_week" not in df.columns:
            df["study_hours_per_week"] = np.nan
        df["marks"] = pd.to_numeric(df["marks"], errors="coerce")
        df["attendance_pct"] = pd.to_numeric(df["attendance_pct"], errors="coerce")
        df["assessment_no"] = pd.to_numeric(df["assessment_no"], errors="coerce").fillna(1).astype(int)
        return df.dropna(subset=["marks", "attendance_pct"]).reset_index(drop=True)

    # Wide-format fallback: infer student_id, attendance column, and numeric subject columns
    id_col = lower_map.get("student_id") or lower_map.get("id") or df.columns[0]
    name_col = lower_map.get("student_name") or lower_map.get("name")
    att_col = (
        lower_map.get("attendance_pct")
        or lower_map.get("attendance")
        or lower_map.get("attendance_percentage")
    )
    if att_col is None:
        raise ValueError(
            "CSV must include 'attendance_pct' (or 'attendance') and either tidy "
            "('student_id', 'subject', 'marks') or wide subject mark columns."
        )

    dept_col = lower_map.get("department")
    sem_col = lower_map.get("semester")
    excluded = {id_col, name_col, att_col, dept_col, sem_col}
    subject_cols = [
        c for c in df.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not subject_cols:
        raise ValueError("No numeric subject mark columns found in uploaded CSV.")

    melted = df.melt(
        id_vars=[c for c in [id_col, name_col, att_col, dept_col, sem_col] if c is not None],
        value_vars=subject_cols,
        var_name="subject",
        value_name="marks",
    )
    melted["student_id"] = melted[id_col].astype(str)
    melted["student_name"] = melted[name_col].astype(str) if name_col else melted["student_id"]
    melted["attendance_pct"] = pd.to_numeric(melted[att_col], errors="coerce")
    melted["department"] = melted[dept_col].astype(str) if dept_col else "General"
    melted["semester"] = melted[sem_col].astype(str) if sem_col else "Current"
    melted["assessment_no"] = 1
    melted["assessment_name"] = "Overall"
    melted["study_hours_per_week"] = np.nan
    melted["marks"] = pd.to_numeric(melted["marks"], errors="coerce")
    return melted[
        [
            "student_id", "student_name", "department", "semester", "subject",
            "assessment_no", "assessment_name", "marks", "attendance_pct",
            "study_hours_per_week",
        ]
    ].dropna(subset=["marks", "attendance_pct"]).reset_index(drop=True)


def compute_descriptive_stats(values: pd.Series) -> Dict[str, float]:
    """Compute sample mean, sample/population variance, std dev, median, and IQR."""
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "sample_variance": 0.0,
            "pop_variance": 0.0,
            "std_dev": 0.0,
            "median": 0.0,
            "q1": 0.0,
            "q3": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    ddof = 1 if len(clean) > 1 else 0
    q1, median, q3 = np.percentile(clean, [25, 50, 75])
    return {
        "count": int(len(clean)),
        "mean": float(np.mean(clean)),
        "sample_variance": float(np.var(clean, ddof=ddof)),
        "pop_variance": float(np.var(clean, ddof=0)),
        "std_dev": float(np.std(clean, ddof=ddof)),
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "min": float(np.min(clean)),
        "max": float(np.max(clean)),
    }


def compute_subject_summary(df: pd.DataFrame, pass_mark: float = 40.0) -> pd.DataFrame:
    """Compute subject-wise mean, variance, std dev, pass rate, and linear trend."""
    student_subject = (
        df.groupby(["subject", "student_id"], as_index=False)
        .agg(
            mean_marks=("marks", "mean"),
            mean_attendance=("attendance_pct", "mean"),
        )
    )

    records: list[dict] = []
    for subject, grp in student_subject.groupby("subject"):
        desc = compute_descriptive_stats(grp["mean_marks"])
        att_desc = compute_descriptive_stats(grp["mean_attendance"])

        # Trend across assessments for this subject
        subj_raw = df[df["subject"] == subject]
        assess_means = (
            subj_raw.groupby("assessment_no", as_index=False)["marks"]
            .mean()
            .sort_values("assessment_no")
        )
        slope, _, r_val, p_val = compute_linear_trend(
            assess_means["assessment_no"], assess_means["marks"]
        )
        pass_rate = float((grp["mean_marks"] >= pass_mark).mean() * 100.0)
        records.append(
            {
                "subject": subject,
                "students": desc["count"],
                "mean_marks": round(desc["mean"], 2),
                "variance": round(desc["sample_variance"], 2),
                "std_dev": round(desc["std_dev"], 2),
                "median_marks": round(desc["median"], 2),
                "min_marks": round(desc["min"], 2),
                "max_marks": round(desc["max"], 2),
                "mean_attendance_pct": round(att_desc["mean"], 2),
                "pass_rate_pct": round(pass_rate, 1),
                "trend_slope": round(slope, 3),
                "trend_r2": round(r_val ** 2, 3),
                "trend_p_value": round(p_val, 4),
            }
        )

    return pd.DataFrame(records).sort_values("mean_marks", ascending=False).reset_index(drop=True)


def compute_linear_trend(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
) -> Tuple[float, float, float, float]:
    """Fit simple OLS linear regression y = slope * x + intercept via SciPy.

    Returns (slope, intercept, r_value, p_value). Returns zeros if fewer than 2
    distinct x points exist.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x_arr) | np.isnan(y_arr))
    x_arr, y_arr = x_arr[mask], y_arr[mask]

    if len(x_arr) < 2 or np.ptp(x_arr) == 0:
        intercept = float(np.mean(y_arr)) if len(y_arr) else 0.0
        return 0.0, intercept, 0.0, 1.0

    res = stats.linregress(x_arr, y_arr)
    p_val = 1.0 if np.isnan(res.pvalue) else float(res.pvalue)
    r_val = 0.0 if np.isnan(res.rvalue) else float(res.rvalue)
    return float(res.slope), float(res.intercept), r_val, p_val


def compute_attendance_correlation(
    x_attendance: pd.Series | np.ndarray,
    y_marks: pd.Series | np.ndarray,
) -> CorrelationResult:
    """Calculate Pearson r, Spearman rho, and linear regression fit."""
    x_arr = np.asarray(x_attendance, dtype=float)
    y_arr = np.asarray(y_marks, dtype=float)
    mask = ~(np.isnan(x_arr) | np.isnan(y_arr))
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    n = int(len(x_arr))

    if n < 3 or np.ptp(x_arr) == 0 or np.ptp(y_arr) == 0:
        return CorrelationResult(0.0, 1.0, 0.0, 1.0, 0.0, float(np.mean(y_arr)) if n else 0.0, 0.0, n)

    pearson_r, pearson_p = stats.pearsonr(x_arr, y_arr)
    spearman_rho, spearman_p = stats.spearmanr(x_arr, y_arr)
    slope, intercept, r_val, _ = compute_linear_trend(x_arr, y_arr)
    return CorrelationResult(
        pearson_r=float(pearson_r),
        pearson_p=float(pearson_p),
        spearman_rho=float(spearman_rho),
        spearman_p=float(spearman_p),
        slope=slope,
        intercept=intercept,
        r_squared=float(r_val ** 2),
        n=n,
    )


def classify_trend_label(slope: float, cutoff: float = 1.0) -> str:
    """Map an assessment-over-assessment OLS slope to a readable trend label."""
    if slope >= cutoff:
        return "Improving"
    if slope <= -cutoff:
        return "Declining"
    return "Stable"


def compute_student_analytics(
    df: pd.DataFrame,
    thresholds: Optional[RiskThresholds] = None,
) -> pd.DataFrame:
    """Aggregate per-student metrics, linear trend, z-score, and at-risk flags."""
    cfg = thresholds or RiskThresholds()

    # Per-student, per-subject averages to detect failing subjects
    subj_means = (
        df.groupby(["student_id", "subject"], as_index=False)["marks"]
        .mean()
    )
    failing_counts = (
        subj_means.assign(is_fail=subj_means["marks"] < cfg.min_subject_marks)
        .groupby("student_id", as_index=False)
        .agg(
            failing_subjects=("is_fail", "sum"),
            min_subject_marks=("marks", "min"),
            weakest_subject=("subject", lambda s: subj_means.loc[s.index].sort_values("marks").iloc[0]["subject"]),
            strongest_subject=("subject", lambda s: subj_means.loc[s.index].sort_values("marks").iloc[-1]["subject"]),
        )
    )

    # Assessment-level average per student for temporal linear trend
    assess_series = (
        df.groupby(["student_id", "assessment_no"], as_index=False)["marks"]
        .mean()
        .sort_values(["student_id", "assessment_no"])
    )

    trend_rows: list[dict] = []
    for student_id, grp in assess_series.groupby("student_id"):
        slope, intercept, r_val, p_val = compute_linear_trend(grp["assessment_no"], grp["marks"])
        trend_rows.append(
            {
                "student_id": student_id,
                "trend_slope": round(slope, 3),
                "trend_intercept": round(intercept, 2),
                "trend_r2": round(r_val ** 2, 3),
                "trend_p_value": round(p_val, 4),
                "trend_status": classify_trend_label(slope, abs(cfg.declining_slope_cutoff)),
            }
        )
    trend_df = pd.DataFrame(trend_rows)

    base = (
        df.groupby("student_id", as_index=False)
        .agg(
            student_name=("student_name", "first"),
            department=("department", "first"),
            semester=("semester", "first"),
            mean_marks=("marks", "mean"),
            marks_variance=("marks", lambda s: compute_descriptive_stats(s)["sample_variance"]),
            marks_std=("marks", lambda s: compute_descriptive_stats(s)["std_dev"]),
            attendance_pct=("attendance_pct", "mean"),
            study_hours_per_week=("study_hours_per_week", "mean"),
        )
    )

    merged = (
        base.merge(failing_counts, on="student_id", how="left")
        .merge(trend_df, on="student_id", how="left")
    )

    cohort_mean = float(merged["mean_marks"].mean())
    cohort_std = float(merged["mean_marks"].std(ddof=1)) if len(merged) > 1 else 1.0
    cohort_std = cohort_std if cohort_std > 1e-6 else 1.0
    merged["z_score"] = ((merged["mean_marks"] - cohort_mean) / cohort_std).round(2)

    # Compute interpretable composite risk score (0-100) and explicit risk triggers
    risk_scores: list[float] = []
    risk_tiers: list[str] = []
    risk_reasons: list[str] = []

    for row in merged.itertuples(index=False):
        reasons: list[str] = []
        score = 0.0

        if row.attendance_pct < cfg.min_attendance_pct:
            deficit = cfg.min_attendance_pct - row.attendance_pct
            score += min(35.0, 15.0 + deficit * 0.9)
            reasons.append(f"Low attendance ({row.attendance_pct:.1f}% < {cfg.min_attendance_pct:.0f}%)")

        if row.mean_marks < cfg.min_mean_marks:
            deficit = cfg.min_mean_marks - row.mean_marks
            score += min(35.0, 15.0 + deficit * 1.1)
            reasons.append(f"Low overall marks ({row.mean_marks:.1f} < {cfg.min_mean_marks:.0f})")

        if row.trend_slope <= cfg.declining_slope_cutoff:
            score += min(25.0, 10.0 + abs(row.trend_slope) * 2.8)
            reasons.append(f"Declining trend ({row.trend_slope:+.2f} pts/assessment)")

        if row.failing_subjects > 0:
            score += min(25.0, 10.0 + row.failing_subjects * 6.0)
            reasons.append(
                f"{int(row.failing_subjects)} subject(s) below {cfg.min_subject_marks:.0f} "
                f"(weakest: {row.weakest_subject})"
            )

        if row.z_score <= -1.25 and row.mean_marks >= cfg.min_mean_marks:
            score += 10.0
            reasons.append(f"Cohort outlier (z = {row.z_score:+.2f})")

        clamped_score = round(min(100.0, score), 1)
        if clamped_score >= 45.0 or len(reasons) >= 2:
            tier = "High Risk"
        elif clamped_score >= 15.0 or len(reasons) == 1:
            tier = "Moderate Risk"
        else:
            tier = "On Track"

        risk_scores.append(clamped_score)
        risk_tiers.append(tier)
        risk_reasons.append("; ".join(reasons) if reasons else "Meeting all benchmarks")

    merged["mean_marks"] = merged["mean_marks"].round(2)
    merged["marks_variance"] = merged["marks_variance"].round(2)
    merged["marks_std"] = merged["marks_std"].round(2)
    merged["attendance_pct"] = merged["attendance_pct"].round(1)
    merged["min_subject_marks"] = merged["min_subject_marks"].round(1)
    merged["risk_score"] = risk_scores
    merged["risk_tier"] = risk_tiers
    merged["risk_reasons"] = risk_reasons

    return merged.sort_values(["risk_score", "mean_marks"], ascending=[False, True]).reset_index(drop=True)


def build_cohort_snapshot(
    df: pd.DataFrame,
    student_df: pd.DataFrame,
    subject_df: pd.DataFrame,
    corr: CorrelationResult,
    thresholds: RiskThresholds,
) -> Dict[str, object]:
    """Assemble a compact, JSON-serializable statistical digest for Gemini prompts."""
    overall_desc = compute_descriptive_stats(student_df["mean_marks"])
    att_desc = compute_descriptive_stats(student_df["attendance_pct"])
    tier_counts = student_df["risk_tier"].value_counts().to_dict()

    top_risk = student_df[student_df["risk_tier"] != "On Track"].head(10)[
        [
            "student_id",
            "student_name",
            "department",
            "mean_marks",
            "attendance_pct",
            "trend_slope",
            "failing_subjects",
            "weakest_subject",
            "risk_score",
            "risk_tier",
            "risk_reasons",
        ]
    ].to_dict(orient="records")

    return {
        "total_students": int(len(student_df)),
        "total_records": int(len(df)),
        "thresholds": {
            "min_attendance_pct": thresholds.min_attendance_pct,
            "min_mean_marks": thresholds.min_mean_marks,
            "min_subject_marks": thresholds.min_subject_marks,
            "declining_slope_cutoff": thresholds.declining_slope_cutoff,
        },
        "overall_marks_stats": {k: round(v, 3) if isinstance(v, float) else v for k, v in overall_desc.items()},
        "overall_attendance_stats": {k: round(v, 3) if isinstance(v, float) else v for k, v in att_desc.items()},
        "attendance_marks_correlation": {
            "pearson_r": round(corr.pearson_r, 4),
            "pearson_p": round(corr.pearson_p, 6),
            "spearman_rho": round(corr.spearman_rho, 4),
            "r_squared": round(corr.r_squared, 4),
            "ols_slope": round(corr.slope, 4),
            "ols_intercept": round(corr.intercept, 4),
        },
        "risk_tier_counts": {str(k): int(v) for k, v in tier_counts.items()},
        "subject_summary": subject_df.to_dict(orient="records"),
        "top_at_risk_students": top_risk,
    }

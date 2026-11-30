"""Unit tests for StudentSignals AI analytics and Gemini helper utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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
    COHORT_SUMMARY_SCHEMA,
    STUDENT_REPORT_SCHEMA,
    _parse_json_response,
)


def test_descriptive_stats_exact() -> None:
    s = pd.Series([10.0, 20.0, 30.0, 40.0])
    stats = compute_descriptive_stats(s)
    assert stats["count"] == 4
    assert stats["mean"] == pytest.approx(25.0)
    assert stats["sample_variance"] == pytest.approx(166.6666667, rel=1e-5)
    assert stats["pop_variance"] == pytest.approx(125.0)
    assert stats["std_dev"] == pytest.approx(np.sqrt(166.6666667), rel=1e-5)


def test_linear_trend_exact_line() -> None:
    x = np.array([1, 2, 3, 4, 5])
    y = 40.0 + 3.5 * x
    slope, intercept, r_val, p_val = compute_linear_trend(x, y)
    assert slope == pytest.approx(3.5)
    assert intercept == pytest.approx(40.0)
    assert r_val == pytest.approx(1.0)
    assert p_val < 1e-6


def test_attendance_correlation_positive() -> None:
    att = pd.Series([50, 60, 70, 80, 90, 95], dtype=float)
    marks = pd.Series([42, 51, 63, 72, 84, 91], dtype=float)
    corr = compute_attendance_correlation(att, marks)
    assert corr.pearson_r > 0.98
    assert corr.spearman_rho > 0.98
    assert corr.pearson_p < 0.001
    assert corr.slope > 0.9


def test_synthetic_dataset_and_risk_detection() -> None:
    df = generate_synthetic_dataset(num_students=40, seed=123)
    assert len(df) == 40 * 5 * 5
    student_df = compute_student_analytics(df, RiskThresholds())
    subject_df = compute_subject_summary(df)
    corr = compute_attendance_correlation(student_df["attendance_pct"], student_df["mean_marks"])

    assert len(student_df) == 40
    assert len(subject_df) == 5
    assert corr.pearson_r > 0.3
    assert set(student_df["risk_tier"]).issubset({"High Risk", "Moderate Risk", "On Track"})
    assert (student_df["risk_tier"] == "High Risk").sum() >= 1

    snapshot = build_cohort_snapshot(df, student_df, subject_df, corr, RiskThresholds())
    assert snapshot["total_students"] == 40
    assert len(snapshot["subject_summary"]) == 5


def test_wide_csv_normalization() -> None:
    wide = pd.DataFrame(
        {
            "student_id": ["S1", "S2"],
            "student_name": ["Alice", "Bob"],
            "attendance_pct": [92.0, 58.0],
            "Math": [88.0, 41.0],
            "Science": [85.0, 39.0],
        }
    )
    normalized = normalize_uploaded_dataframe(wide)
    assert len(normalized) == 4
    assert set(normalized["subject"]) == {"Math", "Science"}


def test_gemini_json_parsing_and_schemas() -> None:
    fenced = '```json\n{"executive_headline": "Test"}\n```'
    assert _parse_json_response(fenced) == {"executive_headline": "Test"}
    assert "executive_headline" in COHORT_SUMMARY_SCHEMA["required"]
    assert "two_week_intervention_plan" in STUDENT_REPORT_SCHEMA["required"]

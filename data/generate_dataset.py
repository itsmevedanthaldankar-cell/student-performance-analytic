"""Synthetic student marks and attendance dataset generator for StudentSignals AI."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

SUBJECTS = [
    ("Mathematics", -3.5, 9.5),
    ("Physics", -2.0, 8.5),
    ("Computer Science", 2.5, 7.5),
    ("Data Structures", -1.5, 10.0),
    ("English", 5.5, 6.0),
]

ASSESSMENTS = [
    (1, "Quiz 1"),
    (2, "Assignment 1"),
    (3, "Midterm"),
    (4, "Lab Exam"),
    (5, "Pre-Final"),
]

FIRST_NAMES = [
    "Aarav", "Ananya", "Rohan", "Priya", "Vikram", "Ishita", "Kabir", "Meera",
    "Aditya", "Diya", "Siddharth", "Neha", "Arjun", "Kavya", "Dev", "Riya",
    "Karan", "Sneha", "Nikhil", "Pooja", "Rahul", "Tanvi", "Varun", "Shruti",
    "Harsh", "Nandini", "Pranav", "Aditi", "Yash", "Sanya", "Manav", "Tanya",
    "Kunal", "Ritika", "Samar", "Anjali", "Gaurav", "Nisha", "Om", "Palak",
    "Sahil", "Kritika", "Dhruv", "Mansi", "Tarun", "Simran", "Lakshay", "Aishwarya",
    "Rishabh", "Bhavna", "Chirag", "Swati", "Mayank", "Garima", "Vivek", "Payal",
    "Akash", "Divya", "Tushar", "Sakshi",
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Iyer", "Nair", "Reddy", "Gupta", "Mehta",
    "Kulkarni", "Joshi", "Singh", "Rao", "Chopra", "Bansal", "Desai", "Malhotra",
    "Kapoor", "Agarwal", "Menon", "Bhat", "Saxena", "Tiwari", "Pandey", "Mishra",
]

DEPARTMENTS = ["CSE", "ECE", "AI & DS"]
SEMESTERS = ["Sem 3", "Sem 4"]


def generate_synthetic_dataset(
    num_students: int = 60,
    seed: int = 42,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Generate a reproducible synthetic dataset of student marks and attendance.

    Returns a tidy DataFrame with one row per (student, subject, assessment) and
    optionally writes it to ``output_path``.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    # Assign student archetypes so the cohort includes clear on-track, borderline,
    # and at-risk trajectories (both chronically low and mid-semester declining).
    archetypes = rng.choice(
        ["on_track", "borderline", "at_risk_low", "at_risk_declining"],
        size=num_students,
        p=[0.62, 0.20, 0.10, 0.08],
    )

    for idx in range(num_students):
        student_id = f"STU{idx + 1:03d}"
        first = FIRST_NAMES[idx % len(FIRST_NAMES)]
        last = LAST_NAMES[(idx * 7 + 3) % len(LAST_NAMES)]
        student_name = f"{first} {last}"
        department = DEPARTMENTS[idx % len(DEPARTMENTS)]
        semester = SEMESTERS[idx % len(SEMESTERS)]
        profile = archetypes[idx]

        if profile == "on_track":
            base_attendance = rng.uniform(79.0, 98.0)
            base_ability = rng.uniform(67.0, 91.0)
            base_slope = rng.uniform(-0.3, 2.6)
            study_hours = rng.uniform(11.0, 24.0)
        elif profile == "borderline":
            base_attendance = rng.uniform(66.0, 79.5)
            base_ability = rng.uniform(51.0, 67.0)
            base_slope = rng.uniform(-1.5, 1.2)
            study_hours = rng.uniform(6.5, 13.0)
        elif profile == "at_risk_low":
            base_attendance = rng.uniform(42.0, 67.0)
            base_ability = rng.uniform(30.0, 52.0)
            base_slope = rng.uniform(-2.2, 0.8)
            study_hours = rng.uniform(2.5, 7.5)
        else:  # at_risk_declining: starts decent, drops sharply over time
            base_attendance = rng.uniform(52.0, 73.0)
            base_ability = rng.uniform(58.0, 72.0)
            base_slope = rng.uniform(-6.2, -3.2)
            study_hours = rng.uniform(4.0, 9.0)

        for subject, subj_offset, subj_spread in SUBJECTS:
            # Subject-level attendance fluctuates slightly around student's baseline
            subj_attendance = float(
                np.clip(base_attendance + rng.normal(0.0, 4.5), 35.0, 100.0)
            )
            # Attendance contributes positively to subject performance
            attendance_effect = 0.25 * (subj_attendance - 75.0)
            subj_baseline = (
                base_ability
                + subj_offset
                + attendance_effect
                + rng.normal(0.0, subj_spread * 0.45)
            )
            subj_slope = base_slope + rng.normal(0.0, 0.7)

            for assess_no, assess_name in ASSESSMENTS:
                # Center assessment index around 3 so slope tilts trajectory smoothly
                raw_score = (
                    subj_baseline
                    + subj_slope * (assess_no - 3)
                    + rng.normal(0.0, subj_spread * 0.4)
                )
                marks = float(np.round(np.clip(raw_score, 10.0, 100.0), 1))
                rows.append(
                    {
                        "student_id": student_id,
                        "student_name": student_name,
                        "department": department,
                        "semester": semester,
                        "subject": subject,
                        "assessment_no": assess_no,
                        "assessment_name": assess_name,
                        "marks": marks,
                        "attendance_pct": round(subj_attendance, 1),
                        "study_hours_per_week": round(float(study_hours), 1),
                    }
                )

    df = pd.DataFrame(rows)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent / "student_performance.csv"
    generated = generate_synthetic_dataset(output_path=default_out)
    print(
        f"Generated {len(generated)} rows for "
        f"{generated['student_id'].nunique()} students at {default_out}"
    )

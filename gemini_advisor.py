"""Gemini API integration using the google-genai Interactions API.

Provides:
1. Structured Cohort Executive Summaries (JSON Schema via response_format).
2. Structured Individual Student Performance & Intervention Reports.
3. Streaming Multi-Turn Faculty Copilot using previous_interaction_id.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Generator, Optional, Tuple

from google import genai

DEFAULT_MODEL = "gemini-4-hydrogen"
SUPPORTED_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-3.5-flash-lite",
]

COHORT_SUMMARY_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "executive_headline": {"type": "string"},
        "overall_assessment": {"type": "string"},
        "attendance_impact_insight": {"type": "string"},
        "subject_bottlenecks": {
            "type": "array",
            "items": {"type": "string"},
        },
        "recommended_faculty_actions": {
            "type": "array",
            "items": {"type": "string"},
        },
        "early_warning_priority_notes": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": [
        "executive_headline",
        "overall_assessment",
        "attendance_impact_insight",
        "subject_bottlenecks",
        "recommended_faculty_actions",
        "early_warning_priority_notes",
    ],
}

STUDENT_REPORT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "performance_trajectory": {"type": "string"},
        "key_strengths": {
            "type": "array",
            "items": {"type": "string"},
        },
        "primary_risk_drivers": {
            "type": "array",
            "items": {"type": "string"},
        },
        "two_week_intervention_plan": {
            "type": "array",
            "items": {"type": "string"},
        },
        "advisor_outreach_message": {"type": "string"},
    },
    "required": [
        "summary",
        "performance_trajectory",
        "key_strengths",
        "primary_risk_drivers",
        "two_week_intervention_plan",
        "advisor_outreach_message",
    ],
}

ACADEMIC_SYSTEM_INSTRUCTION = (
    "You are StudentSignals AI, an expert academic data analyst and student-success "
    "advisor. Base every claim strictly on the supplied statistical metrics (mean, "
    "variance, Pearson/Spearman correlation, linear regression slope, z-score, and "
    "subject scores). Be concise, constructive, and actionable for faculty and advisors. "
    "Never invent scores or student facts not present in the context."
)


def resolve_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """Return a non-empty Gemini API key from explicit input or environment."""
    candidate = (explicit_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    return candidate or None


def create_client(api_key: Optional[str] = None) -> genai.Client:
    """Create a Google GenAI client using an explicit key or GEMINI_API_KEY."""
    key = resolve_api_key(api_key)
    if not key:
        raise ValueError(
            "Missing GEMINI_API_KEY. Set it in your environment or paste it in the sidebar."
        )
    return genai.Client(api_key=key)


def _parse_json_response(raw_text: Optional[str]) -> Dict[str, Any]:
    """Parse JSON returned by structured output, stripping accidental code fences."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    return json.loads(text)


def generate_cohort_summary(
    cohort_snapshot: Dict[str, Any],
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
) -> Tuple[Dict[str, Any], Optional[int]]:
    """Generate a structured AI executive briefing for the full student cohort."""
    client = create_client(api_key)
    prompt = (
        "Analyze this student cohort statistical digest and produce an executive "
        "performance summary with concrete faculty interventions.\n\n"
        f"COHORT_DATA_JSON:\n{json.dumps(cohort_snapshot, indent=2)}"
    )
    interaction = client.interactions.create(
        model=model,
        system_instruction=ACADEMIC_SYSTEM_INSTRUCTION,
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": COHORT_SUMMARY_SCHEMA,
        },
        generation_config={"max_output_tokens": 1200},
    )
    parsed = _parse_json_response(interaction.output_text)
    usage = getattr(interaction, "usage", None)
    total_tokens = getattr(usage, "total_tokens", None) if usage else None
    return parsed, total_tokens


def generate_student_report(
    student_profile: Dict[str, Any],
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
) -> Tuple[Dict[str, Any], Optional[int]]:
    """Generate a structured AI performance summary and 2-week intervention plan."""
    client = create_client(api_key)
    prompt = (
        "Analyze this individual student's marks, attendance, subject breakdown, "
        "z-score, and assessment linear trend. Return a structured performance "
        "summary, risk drivers, a 2-week intervention plan, and an empathetic "
        "advisor outreach message addressed to the student.\n\n"
        f"STUDENT_DATA_JSON:\n{json.dumps(student_profile, indent=2)}"
    )
    interaction = client.interactions.create(
        model=model,
        system_instruction=ACADEMIC_SYSTEM_INSTRUCTION,
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": STUDENT_REPORT_SCHEMA,
        },
        generation_config={"max_output_tokens": 1100},
    )
    parsed = _parse_json_response(interaction.output_text)
    usage = getattr(interaction, "usage", None)
    total_tokens = getattr(usage, "total_tokens", None) if usage else None
    return parsed, total_tokens


def stream_analytics_copilot(
    user_question: str,
    cohort_snapshot: Dict[str, Any],
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    previous_interaction_id: Optional[str] = None,
) -> Generator[Tuple[str, Optional[str], Optional[int]], None, None]:
    """Stream a multi-turn copilot answer using stateful previous_interaction_id.

    Yields tuples of (delta_text, completed_interaction_id, total_tokens).
    """
    client = create_client(api_key)
    if previous_interaction_id:
        prompt = user_question
    else:
        prompt = (
            "Here is the active student cohort statistical snapshot for our session. "
            "Use these exact numbers when answering my questions.\n\n"
            f"COHORT_DATA_JSON:\n{json.dumps(cohort_snapshot, indent=2)}\n\n"
            f"Question: {user_question}"
        )

    kwargs: Dict[str, Any] = {
        "model": model,
        "system_instruction": ACADEMIC_SYSTEM_INSTRUCTION,
        "input": prompt,
        "stream": True,
        "generation_config": {"max_output_tokens": 1000},
    }
    if previous_interaction_id:
        kwargs["previous_interaction_id"] = previous_interaction_id

    stream = client.interactions.create(**kwargs)
    final_id: Optional[str] = None
    total_tokens: Optional[int] = None

    for event in stream:
        event_type = getattr(event, "event_type", None)
        if event_type == "step.delta":
            delta = getattr(event, "delta", None)
            if delta and getattr(delta, "type", None) == "text":
                text_chunk = getattr(delta, "text", "") or ""
                if text_chunk:
                    yield text_chunk, None, None
        elif event_type == "interaction.completed":
            completed = getattr(event, "interaction", None)
            if completed:
                final_id = getattr(completed, "id", None)
                usage = getattr(completed, "usage", None)
                total_tokens = getattr(usage, "total_tokens", None) if usage else None

    yield "", final_id, total_tokens

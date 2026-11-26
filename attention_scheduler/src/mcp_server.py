"""Official FastMCP stdio server exposing the CityU Attention-NN scheduler tools.

Run directly via:
    python -m src.mcp_server
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from src import agent_tools

mcp = FastMCP("cityu-timetable-attention")


@mcp.tool()
def list_student_profiles() -> dict[str, Any]:
    """List all anonymized CityU Sem B 2026/27 student degree-audit profiles."""
    return agent_tools.list_student_profiles()


@mcp.tool()
def get_student_progress(profile_id: str) -> dict[str, Any]:
    """Inspect a student's completed/in-progress courses, credit status, and
    eligible requirement slots with candidate section times and CRNs."""
    return agent_tools.get_student_progress(profile_id=profile_id)


@mcp.tool()
def search_courses(
    subject: str | None = None,
    query: str | None = None,
    major: str = "CSC",
    completed_courses: list[str] | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Search the CityU Sem B 2026/27 catalog by subject code, title keyword,
    major restrictions, and prerequisite/exclusive-course eligibility."""
    return agent_tools.search_courses(
        subject=subject,
        query=query,
        major=major,
        completed_courses=completed_courses,
        limit=limit,
    )


@mcp.tool()
def schedule_with_attention(
    profile_id: str | None = None,
    course_codes: list[str] | None = None,
    custom_slots: list[dict[str, Any]] | None = None,
    time_rules: list[dict[str, Any]] | None = None,
    w_time_grid: float = 1.0,
    w_dense_gaps: float = 0.5,
    w_fewer_days: float = 0.5,
    w_course_pref: float = 0.5,
    min_days_off: int = 0,
    course_prefs: dict[str, float] | None = None,
    mode: str = "beam",
    beam_width: int = 3,
    major: str = "CSC",
) -> dict[str, Any]:
    """Generate a conflict-free CityU timetable using the standalone trained
    CRN-agnostic Conflict-Aware Attention Neural Network checkpoint.

    Returns selected section combos, exact evaluation metrics, a 3-round CityU
    AIMS CRN registration checklist, and a formatted markdown summary.
    """
    return agent_tools.schedule_with_attention(
        profile_id=profile_id,
        course_codes=course_codes,
        custom_slots=custom_slots,
        time_rules=time_rules,
        w_time_grid=w_time_grid,
        w_dense_gaps=w_dense_gaps,
        w_fewer_days=w_fewer_days,
        w_course_pref=w_course_pref,
        min_days_off=min_days_off,
        course_prefs=course_prefs,
        mode=mode,
        beam_width=beam_width,
        major=major,
    )


@mcp.tool()
def evaluate_crns(
    crns: list[str],
    time_rules: list[dict[str, Any]] | None = None,
    w_time_grid: float = 1.0,
    w_dense_gaps: float = 0.5,
    w_fewer_days: float = 0.5,
    w_course_pref: float = 0.5,
    min_days_off: int = 0,
    course_prefs: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Validate and score any list of CityU CRNs for time overlaps, duplicate
    courses, same-day gaps, free weekdays, and preference satisfaction."""
    return agent_tools.evaluate_crns(
        crns=crns,
        time_rules=time_rules,
        w_time_grid=w_time_grid,
        w_dense_gaps=w_dense_gaps,
        w_fewer_days=w_fewer_days,
        w_course_pref=w_course_pref,
        min_days_off=min_days_off,
        course_prefs=course_prefs,
    )


@mcp.tool()
def render_timetable_heatmap(
    crns: list[str],
    time_rules: list[dict[str, Any]] | None = None,
    title: str = "",
    output_path: str | None = None,
) -> dict[str, Any]:
    """Render a side-by-side 6×28 user time-preference mask and scheduled
    occupancy grid PNG heatmap for the given CityU CRNs."""
    return agent_tools.render_timetable_heatmap(
        crns=crns,
        time_rules=time_rules,
        title=title,
        output_path=output_path,
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()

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
    major: str | None = None,
    college: str | None = None,
    completed_courses: list[str] | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Search the CityU catalog by subject code, title keyword, major/college
    restrictions, and prerequisite/exclusive-course eligibility."""
    return agent_tools.search_courses(
        subject=subject,
        query=query,
        major=major,
        college=college,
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
    major: str | None = None,
    college: str | None = None,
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
        college=college,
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


@mcp.tool()
def check_data_status(
    catalog_path: str | None = None,
    profiles_path: str | None = None,
) -> dict[str, Any]:
    """Check whether CityU CRN catalog and student profile files exist and pass
    schema validation, returning term/course stats and scaffold commands if missing."""
    return agent_tools.check_data_status(
        catalog_path=catalog_path,
        profiles_path=profiles_path,
    )


@mcp.tool()
def refresh_crn_catalog(
    term: str = "202702",
    subjects: list[str] | None = None,
    output_path: str | None = None,
    source: str = "bwckschd",
    skip_details: bool = False,
) -> dict[str, Any]:
    """Live-scrape the public zero-login CityU Banner Dynamic Schedule (`bwckschd`)
    for any term and subject list, save the canonical catalog JSON, and refresh cache."""
    return agent_tools.refresh_crn_catalog(
        term=term,
        subjects=subjects,
        output_path=output_path,
        source=source,
        skip_details=skip_details,
    )


@mcp.tool()
def ingest_degreeworks_audit(
    content: str,
    content_type: str = "auto",
    major: str | None = None,
    college: str | None = None,
    target_credits: float = 15.0,
    profile_id: str = "live_student_anon",
    save_profile: bool = False,
) -> dict[str, Any]:
    """Parse pasted CityU DegreeWorks text, saved HTML, or JSON for any major/college
    into a strictly anonymized profile and catalog-filtered `custom_slots`."""
    return agent_tools.ingest_degreeworks_audit(
        content=content,
        content_type=content_type,
        major=major,
        college=college,
        target_credits=target_credits,
        profile_id=profile_id,
        save_profile=save_profile,
    )


@mcp.tool()
def parse_banweb_html_to_catalog(
    overview_html: str | None = None,
    detail_html_by_code: dict[str, str] | None = None,
    term: str = "202702",
    semester: str | None = None,
    merge_with_existing: bool = False,
    save_to_path: str | None = None,
) -> dict[str, Any]:
    """Parse CityU Banweb overview and/or section-detail HTML (public `bwckschd`
    or legacy `hwscrssh`) into the canonical `courses_with_crn.json` schema."""
    return agent_tools.parse_banweb_html_to_catalog(
        overview_html=overview_html,
        detail_html_by_code=detail_html_by_code,
        term=term,
        semester=semester,
        merge_with_existing=merge_with_existing,
        save_to_path=save_to_path,
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()

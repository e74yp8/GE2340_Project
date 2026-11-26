"""Tests for catalog loading, prerequisite parsing, preferences, CWD independence, and zero-PII."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.catalog import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_PROFILES_PATH,
    NUM_DAYS,
    NUM_SLOTS,
    SLOT_START_MIN,
    SLOT_STEP_MIN,
    SectionCombo,
    build_course_combos,
    build_problem_slots,
    check_exclusive,
    check_prerequisites,
    check_restrictions,
    load_catalog,
    load_profiles,
    meetings_to_grid,
)
from src.preferences import (
    UserPreference,
    compute_day_gaps,
    evaluate_schedule,
    make_time_grid,
)

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent


@pytest.fixture(scope="module")
def catalog() -> dict[str, dict]:
    return load_catalog()


def test_core_dependencies_and_no_google_genai_in_pyproject() -> None:
    import matplotlib  # noqa: F401
    import pydantic  # noqa: F401
    import torch
    from mcp.server.fastmcp import FastMCP  # noqa: F401

    assert torch.__version__
    pyproject_text = (PKG_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "google-genai" not in pyproject_text
    assert "mcp" in pyproject_text


def test_cwd_independent_default_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    """load_catalog() and load_profiles() resolve repo data cleanly even from /tmp."""
    assert DEFAULT_CATALOG_PATH.exists()
    assert DEFAULT_PROFILES_PATH.exists()

    monkeypatch.chdir("/tmp")
    cat = load_catalog()
    profs = load_profiles()
    assert len(cat) == 900
    assert len(profs) == 4


def test_privacy_audit_zero_pii_across_repo() -> None:
    """Verify ZERO personal identifiers anywhere in repo data, source, skill, docs, or results."""
    scan_paths: list[Path] = [
        REPO_ROOT / "data" / "student_profiles.json",
        PKG_ROOT / "pyproject.toml",
        PKG_ROOT / "README.md",
        PKG_ROOT / "mcp_config.example.json",
        PKG_ROOT / "checkpoints" / "train_metrics.json",
    ]
    scan_paths.extend(sorted((PKG_ROOT / "src").glob("*.py")))
    scan_paths.extend(sorted((PKG_ROOT / "skill").rglob("*.md")))
    results_dir = PKG_ROOT / "results"
    if results_dir.exists():
        scan_paths.extend(sorted(results_dir.glob("*.json")))
        scan_paths.extend(sorted(results_dir.glob("*.md")))

    pii_patterns = [
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        re.compile(r"\b(?:cgpa|sgpa|gpa)\b", re.IGNORECASE),
        re.compile(r'"grade"\s*:', re.IGNORECASE),
        re.compile(r'"student_id"\s*:', re.IGNORECASE),
        re.compile(r'"student_name"\s*:', re.IGNORECASE),
        # Any 8-digit CityU student ID number
        re.compile(r"(?<!\d)\d{8}(?!\d)"),
    ]

    for path in scan_paths:
        assert path.exists(), f"Missing expected repo file: {path}"
        content = path.read_text(encoding="utf-8")
        for pat in pii_patterns:
            match = pat.search(content)
            assert match is None, (
                f"Potential PII matched {pat.pattern!r} in {path}: {match.group(0)!r}"
            )


def test_load_catalog_all_900_courses(catalog: dict[str, dict]) -> None:
    """All 900 courses load cleanly and build_course_combos handles mixed avail/credit types."""
    assert len(catalog) == 900
    scheduled_courses = 0
    for code, course in catalog.items():
        assert isinstance(code, str) and code == code.upper()
        combos = build_course_combos(course, major=None, max_combos=16)
        if combos:
            scheduled_courses += 1
        for cb in combos:
            assert cb.grid.shape == (NUM_DAYS, NUM_SLOTS)
            assert cb.grid.dtype == np.float32
            assert float(cb.grid.max()) <= 1.0
            assert float(cb.grid.min()) >= 0.0
            assert isinstance(cb.credit, float) and cb.credit >= 0.0
            assert len(cb.sections) == len(cb.crns) >= 1

    assert scheduled_courses >= 700


def test_check_prerequisites_and_exclusive_real_courses(catalog: dict[str, dict]) -> None:
    """Prerequisite parser strips &nbsp and evaluates boolean and/or/parentheses accurately."""
    cs3103_pre = catalog["CS3103"]["prerequisites"]
    assert check_prerequisites(cs3103_pre, {"CS2115", "CS2310"}) is True
    assert check_prerequisites(cs3103_pre, {"EE2004", "CS2360"}) is True
    assert check_prerequisites(cs3103_pre, {"CS2115"}) is False
    assert check_prerequisites(cs3103_pre, set()) is False

    cs4491_pre = catalog["CS4491"]["prerequisites"]
    assert "&nbsp" in cs4491_pre
    assert check_prerequisites(cs4491_pre, {"CS3334", "MA2185"}) is True
    assert check_prerequisites(cs4491_pre, {"CS3334"}) is False

    cs4493_pre = catalog["CS4493"]["prerequisites"]
    assert "&nbsp" in cs4493_pre
    assert check_prerequisites(cs4493_pre, {"CS4487"}) is True
    assert check_prerequisites(cs4493_pre, {"CS4486"}) is False

    ac3202_pre = catalog["AC3202"]["prerequisites"]
    assert "&nbsp" in ac3202_pre
    assert check_prerequisites(ac3202_pre, {"CB2100"}) is True
    assert check_prerequisites(ac3202_pre, {"FB2100"}) is True
    assert check_prerequisites(ac3202_pre, {"CS2115"}) is False

    assert check_prerequisites("&nbspNil", set()) is True
    assert check_exclusive(catalog["AC3202"]["exclusive_courses"], {"AC3204"}) is False
    assert check_exclusive(catalog["AC3202"]["exclusive_courses"], {"CB2100"}) is True


def test_linked_section_pairing_and_dual_room_or(catalog: dict[str, dict]) -> None:
    """Verify CityU linked-section pairing (CS3103, CS4386) and dual-room OR (CS4491 T61)."""
    cs3103_combos = build_course_combos(catalog["CS3103"], major="CSC", max_combos=16)
    assert {tuple(cb.sections) for cb in cs3103_combos} == {
        ("CA1", "TA1"),
        ("CA1", "TA2"),
        ("CA1", "TA3"),
        ("CA1", "TA4"),
    }
    for cb in cs3103_combos:
        assert all("Minor: COMP" not in r for r in cb.restrictions)

    cs4386_combos = build_course_combos(catalog["CS4386"], major="CSC", max_combos=16)
    assert {tuple(cb.sections) for cb in cs4386_combos} == {("C61", "T61"), ("C61", "T62")}

    # Dual-room same-time meeting in CS4491 T61 -> max cell must be 1.0, never 2.0
    t61 = next(s for s in catalog["CS4491"]["sections"] if s["section"] == "T61")
    assert len(t61["meetings"]) == 2
    t61_grid = meetings_to_grid(t61["meetings"])
    assert float(t61_grid.max()) == 1.0
    assert float(t61_grid.sum()) == 2.0

    assert check_restrictions(["only for Major: CSC, CSC1"], major="CSC") is True
    assert check_restrictions(["only for Minor: COMP"], major="CSC", minor=None) is False


def test_make_time_grid_after_1230_and_evaluate_schedule() -> None:
    """Exact slot-7 boundary for 'after 12:30' and schedule overlap/duplicate/checklist checks."""
    expected_cut = (12 * 60 + 30 - SLOT_START_MIN) // SLOT_STEP_MIN
    assert expected_cut == 7

    grid = make_time_grid(
        [
            {
                "type": "after_time",
                "time": "12:30",
                "days": [0, 1, 2, 3, 4],
                "penalty": -1.0,
                "bonus": 0.5,
            }
        ]
    )
    for d in range(5):
        assert np.allclose(grid[d, :expected_cut], -1.0)
        assert np.allclose(grid[d, expected_cut:], 0.5)
    assert np.allclose(grid[5, :], 0.0)

    def _mk(cid: str, code: str, day: int, s: int, e: int, rnd: int, crn: str) -> SectionCombo:
        g = np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)
        g[day, s:e] = 1.0
        return SectionCombo(cid, code, f"Title {code}", 3.0, ["C01"], [crn], g, ["YEUNG"], [], [], rnd)

    c1 = _mk("CS1_C01", "CS1001", 0, 2, 4, 1, "11111")
    c2 = _mk("CS2_C01", "CS1002", 0, 6, 8, 2, "22222")
    c3 = _mk("GE1_C01", "GE1001", 1, 8, 10, 3, "33333")
    pref = UserPreference(time_grid=grid, min_days_off=3, course_prefs={"CS1001": 0.8})

    res = evaluate_schedule([c1, c2, c3], pref)
    assert res["feasible"] is True
    assert res["overlap_cells"] == 0
    assert res["duplicate_courses"] == 0
    assert res["total_gap_hours"] == pytest.approx(1.0)
    assert res["free_weekdays"] == 3
    assert res["min_days_off_met"] is True
    assert set(res["crn_checklist"].keys()) == {1, 2, 3}
    assert res["crn_checklist"][1][0]["crns"] == ["11111"]

    # Overlap & duplicate checks
    c_ov = _mk("CS3_C01", "CS1003", 0, 3, 5, 1, "44444")
    assert evaluate_schedule([c1, c_ov], pref)["feasible"] is False
    c_dup = _mk("CS1_C02", "CS1001", 2, 10, 12, 1, "55555")
    assert evaluate_schedule([c1, c_dup], pref)["duplicate_courses"] == 1

    # Serialization round-trip + empty gap check
    restored = UserPreference.from_dict(json.loads(json.dumps(pref.to_dict())))
    assert np.allclose(restored.time_grid, pref.time_grid, atol=1e-4)
    assert compute_day_gaps(np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)) == (0.0, 0, 5)


def test_all_four_student_profiles_build_valid_slots(catalog: dict[str, dict]) -> None:
    profiles = load_profiles()
    assert {p.profile_id for p in profiles} == {
        "cs_year4_real_anon",
        "cs_year1_semB_syn",
        "cs_year2_semB_syn",
        "cs_year3_semB_syn",
    }
    for prof in profiles:
        slots = build_problem_slots(prof, catalog, max_combos_per_course=8)
        assert len(slots) == len(prof.requirement_slots)
        taken = set(prof.completed_courses) | set(prof.in_progress_courses)
        for slot in slots:
            assert len(slot.candidates) >= 1
            for cb in slot.candidates:
                assert cb.course_code not in taken

"""Tests for the runtime CSP layer.

Run from the repository root:

    .venv\\Scripts\\python.exe -m pytest csp_solver\\tests -q
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
ATTENTION_DIR = REPO_ROOT / "attention_scheduler"
if str(ATTENTION_DIR) not in sys.path:
    sys.path.insert(0, str(ATTENTION_DIR))

from src.preferences import UserPreference, evaluate_schedule  # noqa: E402

from csp_solver.src import CSPSolver, build_problem, solve_crns  # noqa: E402

NUM_DAYS, NUM_SLOTS = 6, 28


def grid(*blocks: tuple[int, int, int]) -> np.ndarray:
    """Build a (6, 28) occupancy grid from (day, start_slot, end_slot_exclusive) blocks."""
    g = np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)
    for day, start, end in blocks:
        g[day, start:end] = 1.0
    return g


def combo(code: str, *blocks: tuple[int, int, int], crn: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        combo_id=f"{code}-combo",
        course_code=code,
        course_title=code,
        sections=[code],
        crns=[crn or f"{code}-1"],
        grid=grid(*blocks),
        buildings=[],
        meetings=[],
        restrictions=[],
        registration_round=1,
        credit=3.0,
    )


def slot(slot_id: str, candidates: list, required: bool = True) -> SimpleNamespace:
    return SimpleNamespace(slot_id=slot_id, name=slot_id, candidates=candidates, required=required)


def brute_force_best(slots, pref) -> float:
    best = float("-inf")
    for picks in itertools.product(*[s.candidates for s in slots]):
        score = float(evaluate_schedule(list(picks), pref)["total_score"])
        best = max(best, score)
    return best


def test_solve_matches_brute_force_optimum() -> None:
    slots = [
        slot("a", [combo("A1", (0, 0, 4)), combo("A2", (2, 10, 14))]),
        slot("b", [combo("B1", (0, 2, 6)), combo("B2", (1, 8, 12))]),
        slot("c", [combo("C1", (0, 20, 24)), combo("C2", (3, 10, 14))]),
    ]
    pref = UserPreference()

    result = CSPSolver().solve(slots, pref)

    assert result["eval"]["feasible"] is True
    assert result["optimal"] is True
    assert float(result["eval"]["total_score"]) == pytest.approx(brute_force_best(slots, pref), abs=1e-6)


def test_all_overlapping_slots_are_infeasible() -> None:
    slots = [
        slot("a", [combo("A1", (0, 0, 4))]),
        slot("b", [combo("B1", (0, 2, 6))]),
    ]
    result = CSPSolver().solve(slots, UserPreference())

    assert result["selected"] == []
    assert result["eval"]["feasible"] is False


def test_optional_slot_is_skipped_when_it_cannot_fit() -> None:
    slots = [
        slot("required", [combo("R1", (0, 0, 4))], required=True),
        slot("optional", [combo("O1", (0, 2, 6))], required=False),
    ]
    result = CSPSolver().solve(slots, UserPreference())

    assert [c.course_code for c in result["selected"]] == ["R1"]
    assert result["eval"]["feasible"] is True


def test_duplicate_course_codes_are_rejected() -> None:
    slots = [
        slot("a", [combo("SAME", (0, 0, 4))]),
        slot("b", [combo("SAME", (2, 10, 14))]),
    ]
    result = CSPSolver().solve(slots, UserPreference())

    assert result["selected"] == []
    assert result["eval"]["feasible"] is False


def test_repair_fixes_a_conflicting_selection() -> None:
    a = combo("A1", (0, 0, 4))
    b_bad = combo("B1", (0, 2, 6))
    b_good = combo("B2", (3, 10, 14))
    slots = [slot("a", [a]), slot("b", [b_good, b_bad])]

    before = evaluate_schedule([a, b_bad], UserPreference())
    assert before["feasible"] is False

    result = CSPSolver().repair(slots, UserPreference(), [a, b_bad])

    assert result["eval"]["feasible"] is True
    assert result["conflicts_before"] > 0
    assert "b" in result["repaired_slots"]


def test_repair_is_a_no_op_for_a_feasible_selection() -> None:
    a = combo("A1", (0, 0, 4))
    b = combo("B1", (3, 10, 14))
    slots = [slot("a", [a]), slot("b", [b])]

    result = CSPSolver().repair(slots, UserPreference(), [a, b])

    assert result["eval"]["feasible"] is True
    assert result["repaired_slots"] == []


def test_external_solver_contract() -> None:
    from src.dataset import load_external_csp_solver

    solver = load_external_csp_solver("csp_solver.src")
    slots = [
        slot("a", [combo("A1", (0, 0, 4))]),
        slot("b", [combo("B1", (2, 10, 14))]),
    ]
    result = solver.solve(slots, UserPreference())

    assert set(result) >= {"selected", "eval", "time_ms", "optimal", "nodes_visited"}
    assert result["eval"]["feasible"] is True
    assert solve_crns(result["selected"]) == ["A1-1", "B1-1"]


def test_problem_description_reports_empty_domains() -> None:
    problem = build_problem([slot("a", []), slot("b", [combo("B1", (0, 0, 2))])], UserPreference())
    assert problem.num_slots == 2
    assert problem.domains[0] == []
    assert problem.required == [True, True]

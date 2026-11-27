"""CSP model for CityU course timetabling.

The model is deliberately small and explicit so that the report can describe it
in one paragraph:

    Variables   one per requirement slot
    Domains     the slot's candidate section combos (a combo already bundles the
                lecture/tutorial/lab sections that must be taken together)
    Constraints H1 no two chosen combos occupy the same 30-minute cell
                H2 exactly one combo per required slot (optional slots may be left empty)
                H3 no course code appears twice
                H4 only slots present in the student's requirement list are used

Soft preferences are not constraints: they live in ``evaluate_schedule`` and are
optimised by the search's objective, which keeps the constraint layer verifiable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

NUM_DAYS = 6
NUM_SLOTS = 28


def combo_mask(grid: Any) -> int:
    """Pack a (6, 28) occupancy grid into one integer bitmask."""
    mask = 0
    for day in range(NUM_DAYS):
        row = grid[day]
        base = day * NUM_SLOTS
        for slot in range(NUM_SLOTS):
            if float(row[slot]) > 0.5:
                mask |= 1 << (base + slot)
    return mask


@dataclass(frozen=True)
class Candidate:
    """One selectable combo plus the data the search needs."""

    combo: Any
    index: int
    mask: int
    code: str
    heuristic: float


@dataclass
class Problem:
    """A CSP instance derived from ``(slots, pref)``."""

    slots: list[Any]
    domains: list[list[Candidate]]
    required: list[bool]
    slot_ids: list[str] = field(default_factory=list)

    @property
    def num_slots(self) -> int:
        return len(self.slots)

    def candidate_by_index(self, slot_idx: int, cand_idx: int) -> Candidate:
        return self.domains[slot_idx][cand_idx]


def _candidate_heuristic(combo: Any, pref: Any, mask: int) -> float:
    """Cheap static value ordering: prefer combos aligned with the time grid.

    This only orders the domain; correctness never depends on it. A good order
    means a time-limited search still returns a strong solution early.
    """
    cells = mask.bit_count()
    if cells == 0:
        return 0.0
    time_grid = pref.time_grid
    total = 0.0
    for day in range(NUM_DAYS):
        base = day * NUM_SLOTS
        row = time_grid[day]
        for slot in range(NUM_SLOTS):
            if mask & (1 << (base + slot)):
                total += float(row[slot])
    mean = total / cells
    course_pref = float(getattr(pref, "course_prefs", {}).get(combo.course_code, 0.0))
    day_count = len({day for day in range(NUM_DAYS) if mask & (((1 << NUM_SLOTS) - 1) << (day * NUM_SLOTS))})
    return (
        float(getattr(pref, "w_time_grid", 1.0)) * mean
        + float(getattr(pref, "w_course_pref", 0.0)) * course_pref
        - 0.2 * float(getattr(pref, "w_fewer_days", 0.0)) * day_count
    )


def build_problem(slots: list[Any], pref: Any) -> Problem:
    """Turn ``(slots, pref)`` into a CSP problem with masked candidates."""
    domains: list[list[Candidate]] = []
    required: list[bool] = []
    slot_ids: list[str] = []

    for slot_idx, slot in enumerate(slots):
        cands: list[Candidate] = []
        for idx, combo in enumerate(getattr(slot, "candidates", []) or []):
            mask = combo_mask(combo.grid)
            cands.append(
                Candidate(
                    combo=combo,
                    index=idx,
                    mask=mask,
                    code=str(combo.course_code),
                    heuristic=_candidate_heuristic(combo, pref, mask),
                )
            )
        cands.sort(key=lambda c: c.heuristic, reverse=True)
        domains.append(cands)
        required.append(bool(getattr(slot, "required", True)))
        slot_ids.append(str(getattr(slot, "slot_id", f"slot_{slot_idx}")))

    return Problem(slots=list(slots), domains=domains, required=required, slot_ids=slot_ids)


def describe(problem: Problem) -> dict[str, Any]:
    """Small JSON-friendly summary used by the CLI and the report tables."""
    return {
        "slots": problem.num_slots,
        "required_slots": sum(1 for r in problem.required if r),
        "domain_sizes": [len(d) for d in problem.domains],
        "candidates_total": sum(len(d) for d in problem.domains),
        "empty_domains": [i for i, d in enumerate(problem.domains) if not d],
        "slot_ids": problem.slot_ids,
    }

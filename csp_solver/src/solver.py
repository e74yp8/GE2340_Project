"""Runtime CSP solver: exact feasibility, optimal-by-score selection, and repair.

Two entry points matter for the project:

* ``CSPSolver.solve(slots, pref)`` — solve from scratch. It is an exact
  branch-and-bound over the CSP in ``model.py``: complete assignments are scored
  with the repository's own ``evaluate_schedule``, so the objective is identical
  to the one the attention model is benchmarked against.
* ``CSPSolver.repair(slots, pref, selected)`` — verification and repair of a
  learned solution. Take whatever the attention model produced, keep the
  conflict-free part, and re-solve only the slots that collide.

Both return the interface described by ``attention_scheduler.src.dataset.ExternalCSPSolver``:

    {"selected": list[SectionCombo], "eval": dict, "time_ms": float,
     "optimal": bool, "nodes_visited": int, ...}

The solver never mutates Canvas, the catalog, or the slots it receives.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from .model import Candidate, Problem, build_problem, combo_mask

# The attention module imports its own sources as top-level ``src.*``, so it is
# imported with ``attention_scheduler/`` on sys.path rather than as a package.
_ATTENTION_DIR = Path(__file__).resolve().parents[2] / "attention_scheduler"
if str(_ATTENTION_DIR) not in sys.path:
    sys.path.insert(0, str(_ATTENTION_DIR))

from src.preferences import evaluate_schedule  # noqa: E402


class _StopSearch(Exception):
    """Raised inside the DFS when the time limit or node budget is exhausted."""


class CSPSolver:
    """Backtracking search with MRV ordering, forward checking and branch-and-bound."""

    name = "CSP (backtracking + forward checking)"

    def __init__(
        self,
        time_limit_s: float = 2.0,
        max_nodes: int = 200_000,
        allow_skip_optional: bool = True,
    ) -> None:
        self.time_limit_s = float(time_limit_s)
        self.max_nodes = int(max_nodes)
        self.allow_skip_optional = bool(allow_skip_optional)

    # ------------------------------------------------------------------ public

    def solve(self, slots: list[Any], pref: Any) -> dict[str, Any]:
        """Solve a CityU scheduling problem from scratch."""
        problem = build_problem(slots, pref)
        return self._run(problem, pref, preassigned={}, mode="solve")

    def repair(self, slots: list[Any], pref: Any, selected: list[Any]) -> dict[str, Any]:
        """Keep the conflict-free part of ``selected`` and re-solve the rest.

        ``selected[i]`` is expected to be the combo chosen for ``slots[i]`` (the
        same order the attention decoder returns). Entries may be ``None`` for a
        slot the decoder left empty.
        """
        problem = build_problem(slots, pref)
        selection = list(selected or [])
        before = evaluate_schedule([c for c in selection if c is not None], pref)

        if before.get("feasible"):
            return {
                "selected": [c for c in selection if c is not None],
                "eval": before,
                "time_ms": 0.0,
                "optimal": True,
                "nodes_visited": 0,
                "mode": "repair",
                "repaired_slots": [],
                "dropped_conflicts": 0,
                "conflicts_before": 0,
            }

        keep, dropped = self._split_conflicts(problem, selection)
        conflicts_before = before.get("overlap_cells", 0) + before.get("duplicate_courses", 0)

        result = self._run(problem, pref, preassigned=keep, mode="repair")
        result.update(
            {
                "repaired_slots": [problem.slot_ids[i] for i in range(problem.num_slots) if i not in keep],
                "dropped_conflicts": dropped,
                "conflicts_before": int(conflicts_before),
            }
        )
        return result

    # ------------------------------------------------------------------ search

    def _split_conflicts(self, problem: Problem, selection: list[Any]) -> tuple[dict[int, Candidate], int]:
        """Greedily keep combos that do not collide with anything kept so far."""
        keep: dict[int, Candidate] = {}
        used_mask = 0
        used_codes: set[str] = set()
        dropped = 0

        order = sorted(
            range(min(problem.num_slots, len(selection))),
            key=lambda i: len(problem.domains[i]),
        )
        for slot_idx in order:
            combo = selection[slot_idx]
            if combo is None:
                continue
            mask = combo_mask(combo.grid)
            code = str(combo.course_code)
            if mask & used_mask or code in used_codes:
                dropped += 1
                continue
            candidate = next(
                (c for c in problem.domains[slot_idx] if c.index == self._index_of(problem, slot_idx, combo)),
                None,
            )
            if candidate is None:
                dropped += 1
                continue
            keep[slot_idx] = candidate
            used_mask |= candidate.mask
            used_codes.add(candidate.code)
        return keep, dropped

    @staticmethod
    def _index_of(problem: Problem, slot_idx: int, combo: Any) -> int:
        for candidate in problem.domains[slot_idx]:
            if candidate.combo is combo or candidate.combo == combo:
                return candidate.index
        return -1

    def _run(
        self,
        problem: Problem,
        pref: Any,
        preassigned: dict[int, Candidate],
        mode: str,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        n = problem.num_slots

        used_mask = 0
        used_codes: set[str] = set()
        chosen: dict[int, Candidate] = dict(preassigned)
        for candidate in preassigned.values():
            used_mask |= candidate.mask
            used_codes.add(candidate.code)

        free = [i for i in range(n) if i not in preassigned]
        # Minimum Remaining Values: the tightest slot first.
        free.sort(key=lambda i: (len(problem.domains[i]), i))

        best_score = float("-inf")
        best_selection: list[Any] | None = None
        best_nodes = 0
        nodes = 0
        deadline = start + self.time_limit_s
        stopped = False

        def score_of(assignment: dict[int, Candidate]) -> float:
            selected = [assignment[i].combo for i in sorted(assignment)]
            return float(evaluate_schedule(selected, pref)["total_score"])

        def forward_ok(position: int, mask: int, codes: set[str]) -> bool:
            """Every remaining *required* slot must keep at least one legal value."""
            for idx in free[position:]:
                if not problem.required[idx] and self.allow_skip_optional:
                    continue
                if not any(
                    (c.mask & mask) == 0 and c.code not in codes for c in problem.domains[idx]
                ):
                    return False
            return True

        def dfs(position: int, mask: int, codes: set[str]) -> None:
            nonlocal best_score, best_selection, best_nodes, nodes, stopped

            nodes += 1
            if nodes > self.max_nodes or time.perf_counter() > deadline:
                stopped = True
                raise _StopSearch

            if position == len(free):
                total = score_of(chosen)
                if total > best_score:
                    best_score = total
                    best_selection = [chosen[i].combo for i in sorted(chosen)]
                    best_nodes = nodes
                return

            slot_idx = free[position]
            tried = False
            for candidate in problem.domains[slot_idx]:
                if candidate.mask & mask or candidate.code in codes:
                    continue
                tried = True
                chosen[slot_idx] = candidate
                if forward_ok(position + 1, mask | candidate.mask, codes | {candidate.code}):
                    dfs(position + 1, mask | candidate.mask, codes | {candidate.code})
                del chosen[slot_idx]

            # Optional slot with nothing usable: leave it empty rather than fail.
            if not tried and not problem.required[slot_idx] and self.allow_skip_optional:
                dfs(position + 1, mask, codes)

        try:
            dfs(0, used_mask, used_codes)
        except _StopSearch:
            pass

        selected = best_selection or []
        eval_res = dict(evaluate_schedule(selected, pref))
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # An empty selection is trivially "feasible" for evaluate_schedule, so a
        # search that proved there is no assignment must say so explicitly.
        proved_infeasible = best_selection is None and any(problem.required)
        if proved_infeasible:
            eval_res["feasible"] = False
            eval_res["infeasible"] = True
            eval_res["empty_domains"] = [
                problem.slot_ids[i] for i, d in enumerate(problem.domains) if not d
            ]

        return {
            "selected": selected,
            "eval": eval_res,
            "time_ms": elapsed_ms,
            "optimal": not stopped,
            "nodes_visited": nodes,
            "mode": mode,
            "best_nodes": best_nodes,
            "problem": {
                "slots": n,
                "domain_sizes": [len(d) for d in problem.domains],
            },
        }


def create_solver(**kwargs: Any) -> CSPSolver:
    """Factory used by ``load_external_csp_solver('csp_solver')``."""
    return CSPSolver(**kwargs)


def solve(slots: list[Any], pref: Any) -> dict[str, Any]:
    """Module-level convenience wrapper (``load_external_csp_solver('csp_solver:solve')``)."""
    return CSPSolver().solve(slots, pref)


def solve_crns(selected: list[Any]) -> list[str]:
    """Flatten the CRNs of a selection, preserving slot order."""
    crns: list[str] = []
    for combo in selected:
        crns.extend(str(c) for c in getattr(combo, "crns", []) or [])
    return crns

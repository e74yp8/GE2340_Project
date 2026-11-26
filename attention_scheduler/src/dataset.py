"""Synthetic CityU scheduling problem generator, offline training-label oracle, and CSP adapter.

OWNERSHIP & RUNTIME BOUNDARY:
- `solve_exact` in this module is strictly an **offline training-label oracle** used to
  generate optimal supervision targets for `src/train_attention.py` and an offline
  reference upper bound in benchmarks.
- Runtime inference (`src/attention_model.py`), MCP tools (`src/agent_tools.py`,
  `src/mcp_server.py`), and the Antigravity agent skill MUST NEVER import or call
  `solve_exact` — runtime scheduling is performed exclusively by the trained
  `AttentionScheduler` neural network.
- `ExternalCSPSolver` defines the pluggable adapter protocol so a teammate's independent
  CSP / Lagrangian solver can be plugged directly into benchmarks without modifying any
  Attention-NN code.

Provides:
- `ExternalCSPSolver` / `CallableCSPSolverAdapter` / `load_external_csp_solver`:
  Teammate CSP/Lagrangian solver integration interface.
- `solve_exact`: Offline bitmask branch-and-bound training-label oracle.
- `split_course_pool`: Deterministic disjoint train / unseen course split.
- `shuffle_problem_crns`: Randomizes CRNs and combo IDs for zero-shot invariance testing.
- `generate_synthetic_problems`: Generates diverse 3-6 slot CityU scheduling problems
  mixing single-course core slots and multi-course elective slots with varied preferences.
- `get_standard_splits`: Reproducible train / val / in-dist test / unseen+shuffled test splits.
"""

from __future__ import annotations

import copy
import importlib
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from src.catalog import (
    DEFAULT_CATALOG_PATH,
    NUM_DAYS,
    NUM_SLOTS,
    RequirementSlot,
    SectionCombo,
    build_course_combos,
    load_catalog,
)
from src.preferences import (
    UserPreference,
    compute_day_gaps,
    evaluate_schedule,
    make_time_grid,
)


@runtime_checkable
class ExternalCSPSolver(Protocol):
    """Pluggable protocol for a teammate's CSP / Lagrangian timetable solver.

    Implementations receive the exact same `(slots, pref)` inputs as `AttentionScheduler`
    and return a result dict containing at least:
    - `selected`: `list[SectionCombo]`
    - `eval`: `evaluate_schedule(selected, pref)` dict (auto-computed by adapter if omitted)
    - `time_ms`: `float` elapsed milliseconds (auto-measured by adapter if omitted)
    """

    name: str

    def solve(
        self,
        slots: list[RequirementSlot],
        pref: UserPreference,
    ) -> dict[str, Any]:
        """Solve a CityU scheduling problem and return selected combos + evaluation dict."""
        ...


class CallableCSPSolverAdapter:
    """Wrap any callable `(slots, pref) -> dict | list[SectionCombo]` as an `ExternalCSPSolver`."""

    def __init__(
        self,
        fn: Callable[[list[RequirementSlot], UserPreference], Any],
        name: str = "External CSP",
    ) -> None:
        self._fn = fn
        self.name = name

    def solve(
        self,
        slots: list[RequirementSlot],
        pref: UserPreference,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw = self._fn(slots, pref)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if isinstance(raw, dict):
            selected = list(raw.get("selected", []))
            eval_res = raw.get("eval") or evaluate_schedule(selected, pref)
            return {
                "selected": selected,
                "eval": eval_res,
                "time_ms": float(raw.get("time_ms", elapsed_ms)),
                "optimal": bool(raw.get("optimal", False)),
                "nodes_visited": int(raw.get("nodes_visited", 0)),
            }

        selected = list(raw) if raw is not None else []
        return {
            "selected": selected,
            "eval": evaluate_schedule(selected, pref),
            "time_ms": elapsed_ms,
            "optimal": False,
            "nodes_visited": 0,
        }


def load_external_csp_solver(module_spec: str) -> ExternalCSPSolver:
    """Dynamically load a teammate's CSP/Lagrangian solver from a module spec.

    Supported formats:
    - `"package.module:SolverClass"` (instantiated with no args; must expose `.solve(slots, pref)`)
    - `"package.module:solve_fn"` (callable wrapped via `CallableCSPSolverAdapter`)
    - `"package.module"` (looks for `create_solver()`, `CSPSolver`, or `solve()` on the module)
    """
    if ":" in module_spec:
        mod_name, attr_name = module_spec.split(":", 1)
    else:
        mod_name, attr_name = module_spec, ""

    mod = importlib.import_module(mod_name)
    if attr_name:
        target = getattr(mod, attr_name)
    elif hasattr(mod, "create_solver"):
        target = mod.create_solver()
    elif hasattr(mod, "CSPSolver"):
        target = getattr(mod, "CSPSolver")
    elif hasattr(mod, "solve"):
        target = getattr(mod, "solve")
    else:
        raise AttributeError(
            f"Module {mod_name!r} has no 'create_solver', 'CSPSolver', or 'solve' attribute"
        )

    if isinstance(target, type):
        instance = target()
        if isinstance(instance, ExternalCSPSolver):
            if not getattr(instance, "name", None):
                instance.name = target.__name__
            return instance
        if hasattr(instance, "solve") and callable(instance.solve):
            return CallableCSPSolverAdapter(instance.solve, name=target.__name__)
        raise TypeError(f"Class {target!r} does not implement solve(slots, pref)")

    if isinstance(target, ExternalCSPSolver):
        return target
    if hasattr(target, "solve") and callable(target.solve):
        return CallableCSPSolverAdapter(target.solve, name=getattr(target, "name", mod_name))
    if callable(target):
        return CallableCSPSolverAdapter(target, name=attr_name or mod_name)
    raise TypeError(f"Unsupported external CSP solver target: {target!r}")


@dataclass
class SchedulingProblem:
    """A self-contained CityU timetable scheduling problem instance."""

    problem_id: str
    slots: list[RequirementSlot]
    pref: UserPreference
    metadata: dict[str, Any] = field(default_factory=dict)


def grid_to_bitmask(grid: np.ndarray) -> int:
    """Encode a (6, 28) binary occupancy grid as a 168-bit Python integer bitmask."""
    flat = np.asarray(grid).ravel()
    mask = 0
    for idx in np.flatnonzero(flat > 0.5):
        mask |= 1 << int(idx)
    return mask


def grid_to_weekday_mask(grid: np.ndarray) -> int:
    """Encode Mon-Fri occupancy (days 0..4) as a 5-bit integer mask."""
    arr = np.asarray(grid)
    mask = 0
    for d in range(5):
        if np.any(arr[d] > 0.5):
            mask |= 1 << d
    return mask


def _bitmask_gap_and_free_days(day_masks: list[int]) -> tuple[float, int]:
    """Compute (total_gap_hours, free_weekdays_mon_fri) from 6 per-day 28-bit masks."""
    total_gap_slots = 0
    active_weekdays = 0
    for d in range(NUM_DAYS):
        m = day_masks[d]
        if m:
            if d < 5:
                active_weekdays += 1
            first = (m & -m).bit_length() - 1
            last = m.bit_length() - 1
            span = last - first + 1
            occupied = m.bit_count()
            total_gap_slots += span - occupied
    return total_gap_slots * 0.5, 5 - active_weekdays


def _grid_to_day_masks(grid: np.ndarray) -> tuple[int, ...]:
    """Encode a (6, 28) binary occupancy grid as 6 per-day 28-bit masks."""
    arr = np.asarray(grid)
    masks = []
    for d in range(NUM_DAYS):
        m = 0
        for s in np.flatnonzero(arr[d] > 0.5):
            m |= 1 << int(s)
        masks.append(m)
    return tuple(masks)


def solve_exact(
    slots: list[RequirementSlot],
    pref: UserPreference,
    time_limit_s: float = 2.0,
) -> dict[str, Any]:
    """Offline training-label oracle (exact Branch-and-Bound solver) for CityU scheduling.

    NOTE (Runtime Ownership Boundary):
    This function is strictly an offline supervision oracle for `train_attention.py`
    and an offline reference upper bound in `benchmark.py`. Runtime scheduling in the
    MCP server / Antigravity agent MUST use `AttentionScheduler` (`predict_schedule`),
    never `solve_exact`. To benchmark an external CSP/Lagrangian solver, implement
    `ExternalCSPSolver` instead.

    Finds the feasible assignment (selecting one `SectionCombo` per slot with zero
    time overlap and zero duplicate `course_code`) maximizing `evaluate_schedule(selected, pref)["total_score"]`.

    Returns:
        dict with keys:
        - `selected`: list[SectionCombo] in original `slots` order (empty if infeasible)
        - `eval`: evaluate_schedule(selected, pref) dict
        - `time_ms`: elapsed runtime in milliseconds
        - `nodes_visited`: number of search tree nodes explored
        - `optimal`: True if search completed without hitting `time_limit_s`
    """
    t0 = time.perf_counter()
    num_slots = len(slots)

    if num_slots == 0:
        eval_res = evaluate_schedule([], pref)
        return {
            "selected": [],
            "eval": eval_res,
            "time_ms": (time.perf_counter() - t0) * 1000.0,
            "nodes_visited": 1,
            "optimal": True,
        }

    if any(len(s.candidates) == 0 for s in slots):
        eval_res = evaluate_schedule([], pref)
        eval_res["feasible"] = False
        return {
            "selected": [],
            "eval": eval_res,
            "time_ms": (time.perf_counter() - t0) * 1000.0,
            "nodes_visited": 1,
            "optimal": True,
        }

    # Order slots by fewest candidates first (Minimum Remaining Values heuristic)
    order = sorted(range(num_slots), key=lambda i: (len(slots[i].candidates), i))

    time_grid = np.asarray(pref.time_grid, dtype=np.float32)

    # Precompute fast per-candidate metadata in search order
    # Each entry: (c_idx, combo, bmask, dmasks, wmask, ccode, cells, tg_sum, cp_val, heur)
    has_course_prefs = bool(pref.course_prefs)
    ordered_cands: list[list[tuple[Any, ...]]] = []
    for orig_slot_idx in order:
        cands = slots[orig_slot_idx].candidates
        prepped = []
        for c_idx, combo in enumerate(cands):
            g = np.asarray(combo.grid, dtype=np.float32)
            occ = g > 0.5
            bmask = grid_to_bitmask(g)
            dmasks = _grid_to_day_masks(g)
            wmask = grid_to_weekday_mask(g)
            cells = float(np.sum(occ))
            tg_sum = float(np.sum(time_grid[occ])) if cells > 0.0 else 0.0
            tg_mean = tg_sum / max(cells, 1.0)
            cp = float(pref.course_prefs.get(combo.course_code, 0.0)) if has_course_prefs else 0.0
            gap_h, _ = _bitmask_gap_and_free_days(list(dmasks))
            heur = (
                pref.w_time_grid * tg_mean
                + pref.w_course_pref * cp
                - 0.1 * pref.w_dense_gaps * gap_h
                - 0.2 * pref.w_fewer_days * wmask.bit_count()
            )
            prepped.append((c_idx, combo, bmask, dmasks, wmask, combo.course_code, cells, tg_sum, cp, heur))
        prepped.sort(key=lambda x: x[9], reverse=True)
        ordered_cands.append(prepped)

    # Precompute mathematically airtight suffix bounds for Branch-and-Bound pruning
    suffix_max_tg_sum = [0.0] * (num_slots + 1)
    suffix_min_cells = [0.0] * (num_slots + 1)
    suffix_max_cells = [0.0] * (num_slots + 1)
    suffix_max_hours = [0.0] * (num_slots + 1)
    suffix_max_cp = [0.0] * (num_slots + 1)
    for d in range(num_slots - 1, -1, -1):
        c_list = ordered_cands[d]
        suffix_max_tg_sum[d] = suffix_max_tg_sum[d + 1] + max(x[7] for x in c_list)
        suffix_min_cells[d] = suffix_min_cells[d + 1] + min(x[6] for x in c_list)
        suffix_max_cells[d] = suffix_max_cells[d + 1] + max(x[6] for x in c_list)
        suffix_max_hours[d] = suffix_max_hours[d + 1] + max(x[6] for x in c_list) * 0.5
        suffix_max_cp[d] = suffix_max_cp[d + 1] + max(x[8] for x in c_list)

    w_tg = float(pref.w_time_grid)
    w_dg = float(pref.w_dense_gaps)
    w_fd = float(pref.w_fewer_days)
    w_cp = float(pref.w_course_pref)
    min_off = int(pref.min_days_off)
    inv_n = 1.0 / float(num_slots)

    best_score = -1e18
    best_assignment: list[SectionCombo] | None = None
    nodes_visited = 0
    timed_out = False

    chosen: list[SectionCombo | None] = [None] * num_slots
    used_courses: set[str] = set()
    deadline = t0 + time_limit_s

    def dfs(
        depth: int,
        cur_bitmask: int,
        d0: int,
        d1: int,
        d2: int,
        d3: int,
        d4: int,
        d5: int,
        cur_wmask: int,
        cur_cells: float,
        cur_tg_sum: float,
        cur_cp_sum: float,
    ) -> None:
        nonlocal best_score, best_assignment, nodes_visited, timed_out
        if timed_out:
            return
        nodes_visited += 1
        if (nodes_visited & 2047) == 0 and time.perf_counter() > deadline:
            timed_out = True
            return

        # Compute current gaps and free weekdays in O(1) via bitops
        gap_slots = 0
        for m in (d0, d1, d2, d3, d4, d5):
            if m:
                first = (m & -m).bit_length() - 1
                last = m.bit_length() - 1
                gap_slots += (last - first + 1) - m.bit_count()
        cur_gap_h = gap_slots * 0.5
        cur_free_wd = 5 - cur_wmask.bit_count()

        if depth == num_slots:
            tg_score = cur_tg_sum / cur_cells if cur_cells > 0.0 else 0.0
            cp_score = (cur_cp_sum * inv_n) if has_course_prefs else 0.0
            deficit = min_off - cur_free_wd
            if deficit < 0:
                deficit = 0
            score = (
                w_tg * tg_score
                + w_dg * (1.0 - cur_gap_h * 0.1)
                + w_fd * (cur_free_wd * 0.2)
                + w_cp * cp_score
                - 2.0 * deficit
            )
            if score > best_score:
                best_score = score
                best_assignment = [chosen[i] for i in range(num_slots)]  # type: ignore[misc]
            return

        # Admissible upper bound on final total_score from this node
        if best_assignment is not None:
            ub_tg_num = cur_tg_sum + suffix_max_tg_sum[depth]
            if ub_tg_num >= 0.0:
                denom = cur_cells + suffix_min_cells[depth]
                ub_tg = ub_tg_num / denom if denom > 0.0 else 0.0
            else:
                denom = cur_cells + suffix_max_cells[depth]
                ub_tg = ub_tg_num / denom if denom > 0.0 else 0.0

            lb_gap_h = cur_gap_h - suffix_max_hours[depth]
            if lb_gap_h < 0.0:
                lb_gap_h = 0.0

            ub_cp = ((cur_cp_sum + suffix_max_cp[depth]) * inv_n) if has_course_prefs else 0.0
            lb_deficit = min_off - cur_free_wd
            if lb_deficit < 0:
                lb_deficit = 0

            ub_score = (
                w_tg * ub_tg
                + w_dg * (1.0 - lb_gap_h * 0.1)
                + w_fd * (cur_free_wd * 0.2)
                + w_cp * ub_cp
                - 2.0 * lb_deficit
            )
            if ub_score <= best_score + 1e-9:
                return

        orig_slot_idx = order[depth]
        for _, combo, bmask, dmasks, wmask, ccode, cells, tg_sum, cp_val, _heur in ordered_cands[depth]:
            if (cur_bitmask & bmask) != 0:
                continue
            if ccode in used_courses:
                continue

            next_mask = cur_bitmask | bmask
            used_courses.add(ccode)

            # Forward check: verify every remaining slot still has >= 1 non-conflicting candidate
            feasible_ahead = True
            for fut_depth in range(depth + 1, num_slots):
                has_valid = False
                for fut_entry in ordered_cands[fut_depth]:
                    if (next_mask & fut_entry[2]) == 0 and fut_entry[5] not in used_courses:
                        has_valid = True
                        break
                if not has_valid:
                    feasible_ahead = False
                    break

            if feasible_ahead:
                chosen[orig_slot_idx] = combo
                dfs(
                    depth + 1,
                    next_mask,
                    d0 | dmasks[0],
                    d1 | dmasks[1],
                    d2 | dmasks[2],
                    d3 | dmasks[3],
                    d4 | dmasks[4],
                    d5 | dmasks[5],
                    cur_wmask | wmask,
                    cur_cells + cells,
                    cur_tg_sum + tg_sum,
                    cur_cp_sum + cp_val,
                )

            used_courses.remove(ccode)
            if timed_out:
                return

    dfs(0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if best_assignment is None:
        eval_res = evaluate_schedule([], pref)
        eval_res["feasible"] = False
        return {
            "selected": [],
            "eval": eval_res,
            "time_ms": elapsed_ms,
            "nodes_visited": nodes_visited,
            "optimal": not timed_out,
        }

    final_eval = evaluate_schedule(best_assignment, pref)
    return {
        "selected": best_assignment,
        "eval": final_eval,
        "time_ms": elapsed_ms,
        "nodes_visited": nodes_visited,
        "optimal": not timed_out,
    }


def _quick_check_feasible(slots: list[RequirementSlot], max_nodes: int = 2000) -> bool:
    """Fast randomized/MRV feasibility check to ensure synthetic instances are satisfiable."""
    n = len(slots)
    if n == 0 or any(len(s.candidates) == 0 for s in slots):
        return False
    order = sorted(range(n), key=lambda i: len(slots[i].candidates))
    cands_info = [
        [(grid_to_bitmask(c.grid), c.course_code) for c in slots[idx].candidates]
        for idx in order
    ]
    used: set[str] = set()
    nodes = 0

    def dfs(depth: int, mask: int) -> bool:
        nonlocal nodes
        if depth == n:
            return True
        nodes += 1
        if nodes > max_nodes:
            return False
        for bmask, code in cands_info[depth]:
            if (mask & bmask) == 0 and code not in used:
                used.add(code)
                if dfs(depth + 1, mask | bmask):
                    return True
                used.remove(code)
        return False

    return dfs(0, 0)


def precompute_catalog_combos(
    catalog: dict[str, dict],
    max_combos_per_course: int = 10,
    major: str | None = None,
) -> dict[str, list[SectionCombo]]:
    """Build SectionCombos once for all valid courses in the catalog."""
    combos_map: dict[str, list[SectionCombo]] = {}
    for code, course in catalog.items():
        combos = build_course_combos(
            course,
            major=major,
            max_combos=max_combos_per_course,
            registration_round=1,
        )
        # Filter to combos that actually occupy at least 1 time slot
        valid = [c for c in combos if float(np.sum(c.grid > 0.5)) > 0.0]
        if valid:
            combos_map[code] = valid
    return combos_map


def split_course_pool(
    catalog: dict[str, dict],
    unseen_ratio: float = 0.2,
    seed: int = 42,
    max_combos_per_course: int = 10,
    precomputed_combos: dict[str, list[SectionCombo]] | None = None,
) -> tuple[list[str], list[str]]:
    """Split valid catalog courses into strictly disjoint (train_pool, unseen_pool)."""
    if precomputed_combos is None:
        precomputed_combos = precompute_catalog_combos(
            catalog, max_combos_per_course=max_combos_per_course
        )
    valid_codes = sorted(precomputed_combos.keys())
    rng = random.Random(seed)
    rng.shuffle(valid_codes)

    n_unseen = max(1, int(round(len(valid_codes) * unseen_ratio)))
    unseen_pool = sorted(valid_codes[:n_unseen])
    train_pool = sorted(valid_codes[n_unseen:])
    assert set(train_pool).isdisjoint(set(unseen_pool))
    return train_pool, unseen_pool


def shuffle_problem_crns(
    slots: list[RequirementSlot],
    seed: int = 0,
    shuffle_order: bool = False,
) -> list[RequirementSlot]:
    """Return a deep copy of `slots` with randomized CRNs and combo IDs.

    Used for zero-shot CRN-invariance tests and unseen-semester evaluation.
    """
    rng = random.Random(seed)
    used_crns: set[str] = set()

    def next_crn() -> str:
        while True:
            val = str(rng.randint(10000, 99999))
            if val not in used_crns:
                used_crns.add(val)
                return val

    new_slots: list[RequirementSlot] = []
    for s_idx, slot in enumerate(slots):
        new_cands: list[SectionCombo] = []
        for c_idx, combo in enumerate(slot.candidates):
            new_combo = copy.deepcopy(combo)
            new_combo.crns = [next_crn() for _ in combo.crns]
            new_combo.combo_id = f"SHUF_{seed}_{s_idx}_{c_idx}_{rng.randint(1000, 9999)}"
            new_cands.append(new_combo)
        if shuffle_order:
            rng.shuffle(new_cands)
        new_slots.append(
            RequirementSlot(
                slot_id=slot.slot_id,
                name=slot.name,
                candidates=new_cands,
                required=slot.required,
            )
        )
    return new_slots


def _clone_combo_with_round(combo: SectionCombo, reg_round: int) -> SectionCombo:
    """Shallow-copy a SectionCombo with a specific registration_round."""
    return SectionCombo(
        combo_id=combo.combo_id,
        course_code=combo.course_code,
        course_title=combo.course_title,
        credit=combo.credit,
        sections=list(combo.sections),
        crns=list(combo.crns),
        grid=combo.grid.copy(),
        buildings=list(combo.buildings),
        meetings=list(combo.meetings),
        restrictions=list(combo.restrictions),
        registration_round=reg_round,
    )


def _sample_random_preference(
    slots: list[RequirementSlot],
    rng: random.Random,
) -> tuple[UserPreference, list[str]]:
    """Sample a diverse, realistic CityU student UserPreference for the given slots."""
    rules: list[dict[str, Any]] = []
    tags: list[str] = []

    # 1. Time-window rules (0 to 2 rules)
    scenario = rng.choices(
        ["after_time", "before_time", "block_window", "day_off", "combo_rules", "neutral"],
        weights=[0.24, 0.16, 0.16, 0.16, 0.20, 0.08],
        k=1,
    )[0]

    after_choices = ["10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00"]
    before_choices = ["15:00", "15:30", "16:00", "16:30", "17:00", "18:00"]
    block_windows = [
        ("09:00", "12:00"),
        ("12:00", "14:00"),
        ("14:00", "16:00"),
        ("15:00", "18:00"),
        ("18:00", "21:00"),
    ]

    if scenario == "after_time":
        t = rng.choice(after_choices)
        rules.append({"type": "after_time", "time": t, "days": [0, 1, 2, 3, 4], "penalty": -1.0, "bonus": 0.4})
        tags.append(f"after_{t}")
    elif scenario == "before_time":
        t = rng.choice(before_choices)
        rules.append({"type": "before_time", "time": t, "days": [0, 1, 2, 3, 4], "penalty": -1.0, "bonus": 0.4})
        tags.append(f"before_{t}")
    elif scenario == "block_window":
        day = rng.randint(0, 4)
        st, en = rng.choice(block_windows)
        rules.append({"type": "block_window", "day": day, "start": st, "end": en, "penalty": -1.0})
        tags.append(f"block_d{day}_{st}-{en}")
    elif scenario == "day_off":
        day = rng.randint(0, 4)
        rules.append({"type": "day_off", "day": day, "penalty": -1.0})
        tags.append(f"specific_day_off_{day}")
    elif scenario == "combo_rules":
        t = rng.choice(after_choices[:6])
        rules.append({"type": "after_time", "time": t, "days": [0, 1, 2, 3, 4], "penalty": -0.9, "bonus": 0.3})
        if rng.random() < 0.5:
            day = rng.randint(0, 4)
            st, en = rng.choice(block_windows)
            rules.append({"type": "block_window", "day": day, "start": st, "end": en, "penalty": -1.0})
            tags.append(f"after_{t}+block")
        else:
            day = rng.randint(0, 4)
            rules.append({"type": "day_off", "day": day, "penalty": -1.0})
            tags.append(f"after_{t}+day_off_{day}")
    else:
        tags.append("neutral_time")

    time_grid = make_time_grid(rules) if rules else np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)

    # 2. Weights & min_days_off
    w_time_grid = round(rng.uniform(0.6, 1.8), 2) if rules else round(rng.uniform(0.1, 0.5), 2)

    dense_mode = rng.random() < 0.45
    w_dense_gaps = round(rng.uniform(0.8, 1.8), 2) if dense_mode else round(rng.uniform(0.1, 0.5), 2)
    if dense_mode:
        tags.append("dense")

    days_off_roll = rng.random()
    if days_off_roll < 0.35:
        min_days_off = 0
        w_fewer_days = round(rng.uniform(0.1, 0.6), 2)
    elif days_off_roll < 0.78:
        min_days_off = 1
        w_fewer_days = round(rng.uniform(0.7, 1.6), 2)
        tags.append("min_1_day_off")
    else:
        min_days_off = 2
        w_fewer_days = round(rng.uniform(0.9, 1.8), 2)
        tags.append("min_2_days_off")

    # 3. Course preferences in multi-course elective slots
    course_prefs: dict[str, float] = {}
    multi_course_slots = []
    for slot in slots:
        codes = sorted({c.course_code for c in slot.candidates})
        if len(codes) >= 2:
            multi_course_slots.append(codes)

    if multi_course_slots and rng.random() < 0.75:
        for codes in multi_course_slots:
            if rng.random() < 0.8:
                preferred = rng.choice(codes)
                course_prefs[preferred] = round(rng.uniform(0.5, 1.0), 2)
                others = [c for c in codes if c != preferred]
                if others and rng.random() < 0.5:
                    disliked = rng.choice(others)
                    course_prefs[disliked] = round(rng.uniform(-1.0, -0.4), 2)
        w_course_pref = round(rng.uniform(0.4, 1.5), 2)
        tags.append("course_pref")
    else:
        w_course_pref = round(rng.uniform(0.1, 0.4), 2)

    pref = UserPreference(
        time_grid=time_grid,
        w_time_grid=w_time_grid,
        w_dense_gaps=w_dense_gaps,
        w_fewer_days=w_fewer_days,
        w_course_pref=w_course_pref,
        min_days_off=min_days_off,
        course_prefs=course_prefs,
        raw_prompt="synthetic: " + ", ".join(tags),
    )
    return pref, tags


def generate_synthetic_problems(
    catalog: dict[str, dict],
    num_problems: int = 200,
    course_pool: list[str] | None = None,
    seed: int = 42,
    min_slots: int = 3,
    max_slots: int = 6,
    max_combos_per_course: int = 8,
    max_cands_per_elective_slot: int = 20,
    shuffle_crns: bool = False,
    precomputed_combos: dict[str, list[SectionCombo]] | None = None,
    split_name: str = "synthetic",
) -> list[SchedulingProblem]:
    """Generate diverse, guaranteed-feasible CityU course scheduling problems.

    Each problem has 3 to 6 `RequirementSlot`s combining:
    - Single-course core slots (1 course with 1..`max_combos_per_course` section combos)
    - Multi-course elective slots (2..5 eligible courses competing for 1 slot)
    """
    if precomputed_combos is None:
        precomputed_combos = precompute_catalog_combos(
            catalog, max_combos_per_course=max_combos_per_course
        )

    if course_pool is None:
        valid_pool = sorted(precomputed_combos.keys())
    else:
        valid_pool = [c for c in course_pool if c in precomputed_combos and len(precomputed_combos[c]) > 0]

    if len(valid_pool) < max_slots + 4:
        raise ValueError(
            f"course_pool too small ({len(valid_pool)} valid courses) for {max_slots}-slot problems"
        )

    # Separate courses with >=2 combos (more interesting scheduling choices) vs 1 combo
    multi_sec_courses = [c for c in valid_pool if len(precomputed_combos[c]) >= 2]
    rng = random.Random(seed)
    problems: list[SchedulingProblem] = []
    attempts = 0
    max_attempts = num_problems * 25

    while len(problems) < num_problems and attempts < max_attempts:
        attempts += 1
        n_slots = rng.randint(min_slots, max_slots)
        # Mix of single-course core slots and multi-course elective slots
        n_elective = rng.randint(1, min(3, n_slots - 1))
        n_core = n_slots - n_elective

        # Pick core courses (bias toward multi-section courses so choices matter)
        chosen_core: list[str] = []
        used_in_core: set[str] = set()
        for _ in range(n_core):
            if multi_sec_courses and rng.random() < 0.72:
                cand_pool = [c for c in multi_sec_courses if c not in used_in_core]
            else:
                cand_pool = [c for c in valid_pool if c not in used_in_core]
            if not cand_pool:
                break
            c = rng.choice(cand_pool)
            chosen_core.append(c)
            used_in_core.add(c)

        if len(chosen_core) < n_core:
            continue

        slots: list[RequirementSlot] = []
        for idx, code in enumerate(chosen_core):
            combos = precomputed_combos[code]
            if len(combos) > max_combos_per_course:
                combos = rng.sample(combos, max_combos_per_course)
            cloned = [_clone_combo_with_round(c, 1) for c in combos]
            slots.append(
                RequirementSlot(
                    slot_id=f"core_{idx + 1}",
                    name=f"Core: {code}",
                    candidates=cloned,
                    required=True,
                )
            )

        # Build multi-course elective slots (allow occasional shared courses across elective slots
        # so the model learns duplicate-course avoidance too!)
        remaining_pool = [c for c in valid_pool if c not in used_in_core]
        if len(remaining_pool) < 5:
            continue

        elective_ok = True
        prev_elective_codes: list[str] = []
        for e_idx in range(n_elective):
            k_courses = rng.randint(2, min(5, len(remaining_pool)))
            roll_share = rng.random()
            if prev_elective_codes and roll_share < 0.25 and len(prev_elective_codes) >= 3:
                # Mirror real CityU profiles where 2-3 elective slots draw from the SAME eligible pool
                picked_codes = list(prev_elective_codes)
            elif prev_elective_codes and roll_share < 0.60:
                # Deliberately overlap 1-2 eligible courses across elective slots
                overlap_k = min(len(prev_elective_codes), rng.randint(1, 2))
                shared = rng.sample(prev_elective_codes, overlap_k)
                others = [c for c in remaining_pool if c not in shared]
                picked_codes = shared + rng.sample(others, max(0, k_courses - len(shared)))
            else:
                picked_codes = rng.sample(remaining_pool, k_courses)

            prev_elective_codes = picked_codes
            reg_round = 2 if e_idx == 0 else 3

            # Collect candidates across the competing courses, capping total per slot
            per_course_cap = max(2, max_cands_per_elective_slot // len(picked_codes))
            slot_cands: list[SectionCombo] = []
            for code in picked_codes:
                combos = precomputed_combos[code]
                if len(combos) > per_course_cap:
                    combos = rng.sample(combos, per_course_cap)
                slot_cands.extend(_clone_combo_with_round(c, reg_round) for c in combos)

            if len(slot_cands) > max_cands_per_elective_slot:
                slot_cands = rng.sample(slot_cands, max_cands_per_elective_slot)
            if not slot_cands:
                elective_ok = False
                break

            slots.append(
                RequirementSlot(
                    slot_id=f"elective_{e_idx + 1}",
                    name=f"Elective Slot {e_idx + 1}",
                    candidates=slot_cands,
                    required=True,
                )
            )

        if not elective_ok:
            continue

        if not _quick_check_feasible(slots):
            continue

        if shuffle_crns:
            slots = shuffle_problem_crns(slots, seed=seed * 10000 + len(problems))

        pref, tags = _sample_random_preference(slots, rng)
        prob_id = f"{split_name}_{len(problems):04d}"
        problems.append(
            SchedulingProblem(
                problem_id=prob_id,
                slots=slots,
                pref=pref,
                metadata={
                    "split": split_name,
                    "num_slots": n_slots,
                    "num_core_slots": n_core,
                    "num_elective_slots": n_elective,
                    "total_candidates": sum(len(s.candidates) for s in slots),
                    "tags": tags,
                    "shuffled_crns": shuffle_crns,
                },
            )
        )

    return problems


def get_standard_splits(
    catalog: dict[str, dict] | None = None,
    train_size: int = 1800,
    val_size: int = 200,
    test_indist_size: int = 200,
    test_unseen_size: int = 200,
    seed: int = 42,
    max_combos_per_course: int = 8,
) -> dict[str, Any]:
    """Generate reproducible train, val, in-dist test, and unseen+shuffled-CRN test splits."""
    if catalog is None:
        catalog = load_catalog()
    precomputed = precompute_catalog_combos(catalog, max_combos_per_course=max_combos_per_course)
    train_pool, unseen_pool = split_course_pool(
        catalog,
        unseen_ratio=0.2,
        seed=seed,
        max_combos_per_course=max_combos_per_course,
        precomputed_combos=precomputed,
    )

    splits: dict[str, Any] = {
        "train_pool": train_pool,
        "unseen_pool": unseen_pool,
        "val": generate_synthetic_problems(
            catalog,
            num_problems=val_size,
            course_pool=train_pool,
            seed=seed + 101,
            max_combos_per_course=max_combos_per_course,
            shuffle_crns=False,
            precomputed_combos=precomputed,
            split_name="val",
        ),
        "test_indist": generate_synthetic_problems(
            catalog,
            num_problems=test_indist_size,
            course_pool=train_pool,
            seed=seed + 202,
            max_combos_per_course=max_combos_per_course,
            shuffle_crns=False,
            precomputed_combos=precomputed,
            split_name="test_indist",
        ),
        "test_unseen": generate_synthetic_problems(
            catalog,
            num_problems=test_unseen_size,
            course_pool=unseen_pool,
            seed=seed + 303,
            max_combos_per_course=max_combos_per_course,
            shuffle_crns=True,
            precomputed_combos=precomputed,
            split_name="test_unseen",
        ),
    }

    if train_size > 0:
        splits["train"] = generate_synthetic_problems(
            catalog,
            num_problems=train_size,
            course_pool=train_pool,
            seed=seed + 1,
            max_combos_per_course=max_combos_per_course,
            shuffle_crns=False,
            precomputed_combos=precomputed,
            split_name="train",
        )
    else:
        splits["train"] = []

    return splits

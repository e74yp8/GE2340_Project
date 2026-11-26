"""Structured user scheduling preferences and exact ground-truth schedule evaluator."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.catalog import (
    NUM_DAYS,
    NUM_SLOTS,
    SLOT_START_MIN,
    SLOT_STEP_MIN,
    SectionCombo,
    time_to_minutes,
)


@dataclass
class UserPreference:
    """Structured preferences over the (6, 28) timetable grid and course choices."""

    time_grid: np.ndarray = field(
        default_factory=lambda: np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)
    )
    w_time_grid: float = 1.0
    w_dense_gaps: float = 0.5
    w_fewer_days: float = 0.5
    w_course_pref: float = 0.5
    min_days_off: int = 0  # 0..4 weekdays (Mon-Fri) completely free
    course_prefs: dict[str, float] = field(default_factory=dict)
    raw_prompt: str = ""

    def __post_init__(self) -> None:
        arr = np.asarray(self.time_grid, dtype=np.float32)
        if arr.shape != (NUM_DAYS, NUM_SLOTS):
            raise ValueError(
                f"time_grid must have shape {(NUM_DAYS, NUM_SLOTS)}, got {arr.shape}"
            )
        self.time_grid = np.clip(arr, -1.0, 1.0)
        self.min_days_off = int(max(0, min(4, self.min_days_off)))
        self.course_prefs = {
            str(k).strip().upper(): float(np.clip(v, -1.0, 1.0))
            for k, v in self.course_prefs.items()
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize preference to a JSON-compatible dictionary."""
        return {
            "time_grid": [[round(float(x), 4) for x in row] for row in self.time_grid],
            "w_time_grid": float(self.w_time_grid),
            "w_dense_gaps": float(self.w_dense_gaps),
            "w_fewer_days": float(self.w_fewer_days),
            "w_course_pref": float(self.w_course_pref),
            "min_days_off": int(self.min_days_off),
            "course_prefs": {k: float(v) for k, v in self.course_prefs.items()},
            "raw_prompt": str(self.raw_prompt),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserPreference:
        """Deserialize preference from a dictionary."""
        raw_grid = data.get("time_grid")
        if raw_grid is None:
            grid = np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)
        else:
            grid = np.asarray(raw_grid, dtype=np.float32)
        return cls(
            time_grid=grid,
            w_time_grid=float(data.get("w_time_grid", 1.0)),
            w_dense_gaps=float(data.get("w_dense_gaps", 0.5)),
            w_fewer_days=float(data.get("w_fewer_days", 0.5)),
            w_course_pref=float(data.get("w_course_pref", 0.5)),
            min_days_off=int(data.get("min_days_off", 0)),
            course_prefs=dict(data.get("course_prefs", {})),
            raw_prompt=str(data.get("raw_prompt", "")),
        )


def _slot_floor(time_str: str) -> int:
    mins = time_to_minutes(time_str)
    return max(0, min(NUM_SLOTS, (mins - SLOT_START_MIN) // SLOT_STEP_MIN))


def _slot_ceil(time_str: str) -> int:
    mins = time_to_minutes(time_str)
    return max(
        0,
        min(NUM_SLOTS, (mins - SLOT_START_MIN + SLOT_STEP_MIN - 1) // SLOT_STEP_MIN),
    )


def _extract_days(rule: dict[str, Any], default_all: bool = True) -> list[int]:
    if "days" in rule and rule["days"] is not None:
        days = rule["days"]
        return [int(d) for d in days if 0 <= int(d) < NUM_DAYS]
    if "day" in rule and rule["day"] is not None:
        d = rule["day"]
        if isinstance(d, (list, tuple)):
            return [int(x) for x in d if 0 <= int(x) < NUM_DAYS]
        return [int(d)] if 0 <= int(d) < NUM_DAYS else []
    return list(range(NUM_DAYS)) if default_all else [0, 1, 2, 3, 4]


def _apply_penalty(grid: np.ndarray, day: int, start: int, end: int, penalty: float) -> None:
    if start >= end:
        return
    p = float(np.clip(penalty, -1.0, 0.0))
    grid[day, start:end] = np.minimum(grid[day, start:end], p)


def _apply_bonus(grid: np.ndarray, day: int, start: int, end: int, bonus: float) -> None:
    if start >= end or bonus <= 0.0:
        return
    b = float(np.clip(bonus, 0.0, 1.0))
    sl = grid[day, start:end]
    mask = sl >= 0.0
    sl[mask] = np.maximum(sl[mask], b)


def make_time_grid(rules: list[dict[str, Any]]) -> np.ndarray:
    """Build a float32 (6, 28) time preference mask in [-1.0, +1.0] from rules."""
    grid = np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)

    for rule in rules:
        rtype = str(rule.get("type", "")).strip().lower()
        days = _extract_days(rule, default_all=True)

        if rtype == "after_time":
            cut = _slot_ceil(str(rule["time"]))
            penalty = float(rule.get("penalty", -1.0))
            bonus = float(rule.get("bonus", 0.5))
            for d in days:
                _apply_penalty(grid, d, 0, cut, penalty)
                _apply_bonus(grid, d, cut, NUM_SLOTS, bonus)

        elif rtype == "before_time":
            cut = _slot_floor(str(rule["time"]))
            penalty = float(rule.get("penalty", -1.0))
            bonus = float(rule.get("bonus", 0.5))
            for d in days:
                _apply_penalty(grid, d, cut, NUM_SLOTS, penalty)
                _apply_bonus(grid, d, 0, cut, bonus)

        elif rtype == "block_window":
            s_idx = _slot_floor(str(rule["start"]))
            e_idx = _slot_ceil(str(rule["end"]))
            penalty = float(rule.get("penalty", -1.0))
            for d in days:
                _apply_penalty(grid, d, s_idx, e_idx, penalty)

        elif rtype == "prefer_window":
            s_idx = _slot_floor(str(rule["start"]))
            e_idx = _slot_ceil(str(rule["end"]))
            bonus = float(rule.get("bonus", 1.0))
            for d in days:
                _apply_bonus(grid, d, s_idx, e_idx, bonus)

        elif rtype == "day_off":
            penalty = float(rule.get("penalty", -1.0))
            for d in days:
                _apply_penalty(grid, d, 0, NUM_SLOTS, penalty)

        else:
            raise ValueError(f"Unknown time-grid rule type: {rtype!r}")

    return np.clip(grid, -1.0, 1.0).astype(np.float32)


def compute_day_gaps(grid: np.ndarray) -> tuple[float, int, int]:
    """Compute (total_gap_hours, active_weekdays_mon_fri, free_weekdays_mon_fri)."""
    occ = np.asarray(grid) > 0.0
    total_gap_slots = 0
    for d in range(NUM_DAYS):
        idx = np.flatnonzero(occ[d])
        if idx.size > 1:
            span = int(idx[-1] - idx[0] + 1)
            total_gap_slots += span - int(idx.size)

    active_weekdays = int(sum(1 for d in range(5) if np.any(occ[d])))
    free_weekdays = 5 - active_weekdays
    total_gap_hours = total_gap_slots * (SLOT_STEP_MIN / 60.0)
    return float(total_gap_hours), active_weekdays, free_weekdays


def evaluate_schedule(
    selected: list[SectionCombo],
    pref: UserPreference,
) -> dict[str, Any]:
    """Compute exact ground-truth schedule feasibility, objective score, and diagnostics."""
    sum_grid = np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)
    for combo in selected:
        sum_grid += combo.grid

    overlap_cells = int(np.sum(sum_grid > 1.0 + 1e-6))
    code_counts = Counter(c.course_code for c in selected)
    duplicate_course_codes = sorted(
        code for code, cnt in code_counts.items() if cnt > 1
    )
    duplicate_courses = int(len(selected) - len(code_counts))
    feasible = (overlap_cells == 0) and (duplicate_courses == 0)

    occ_grid = (sum_grid > 0.0).astype(np.float32)
    total_occ_cells = float(np.sum(occ_grid))

    if total_occ_cells > 0.0:
        time_grid_score = float(np.sum(occ_grid * pref.time_grid) / total_occ_cells)
    else:
        time_grid_score = 0.0

    total_gap_hours, active_weekdays, free_weekdays = compute_day_gaps(occ_grid)
    min_days_off_met = bool(free_weekdays >= pref.min_days_off)

    if selected and pref.course_prefs:
        course_pref_score = float(
            np.mean([pref.course_prefs.get(c.course_code, 0.0) for c in selected])
        )
    else:
        course_pref_score = 0.0

    days_off_deficit = max(0, pref.min_days_off - free_weekdays)
    total_score = (
        pref.w_time_grid * time_grid_score
        + pref.w_dense_gaps * (1.0 - total_gap_hours / 10.0)
        + pref.w_fewer_days * (free_weekdays / 5.0)
        + pref.w_course_pref * course_pref_score
        - 2.0 * float(days_off_deficit)
        - 10.0 * float(overlap_cells)
        - 10.0 * float(duplicate_courses)
    )

    sat_num = 0.0
    sat_den = 0.0

    if pref.w_time_grid > 0.0 and np.any(pref.time_grid != 0.0):
        g_min = float(np.min(pref.time_grid))
        g_max = float(np.max(pref.time_grid))
        if g_max > g_min:
            sat_time = float(np.clip((time_grid_score - g_min) / (g_max - g_min), 0.0, 1.0))
        else:
            sat_time = 1.0 if time_grid_score >= 0.0 else 0.0
        sat_num += pref.w_time_grid * sat_time
        sat_den += pref.w_time_grid

    if pref.w_dense_gaps > 0.0:
        sat_gaps = float(np.clip(1.0 - total_gap_hours / 8.0, 0.0, 1.0))
        sat_num += pref.w_dense_gaps * sat_gaps
        sat_den += pref.w_dense_gaps

    if pref.w_fewer_days > 0.0:
        if pref.min_days_off > 0:
            sat_days = float(min(1.0, free_weekdays / float(pref.min_days_off)))
        else:
            sat_days = float(min(1.0, free_weekdays / 3.0))
        sat_num += pref.w_fewer_days * sat_days
        sat_den += pref.w_fewer_days

    if pref.min_days_off > 0:
        sat_min_off = 1.0 if min_days_off_met else float(free_weekdays / pref.min_days_off)
        sat_num += 1.0 * sat_min_off
        sat_den += 1.0

    if pref.w_course_pref > 0.0 and pref.course_prefs:
        sat_course = float(np.clip(0.5 * (course_pref_score + 1.0), 0.0, 1.0))
        sat_num += pref.w_course_pref * sat_course
        sat_den += pref.w_course_pref

    if sat_den > 0.0:
        pref_sat = 100.0 * (sat_num / sat_den)
    else:
        pref_sat = 100.0

    if not feasible:
        pref_sat = 0.0

    pref_sat = float(np.clip(pref_sat, 0.0, 100.0))

    total_credits = float(sum(c.credit for c in selected))

    crn_checklist: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
    for combo in selected:
        rnd = combo.registration_round if combo.registration_round in (1, 2, 3) else 3
        crn_checklist[rnd].append(
            {
                "course_code": combo.course_code,
                "course_title": combo.course_title,
                "sections": list(combo.sections),
                "crns": list(combo.crns),
                "credit": float(combo.credit),
                "buildings": list(combo.buildings),
            }
        )

    return {
        "feasible": feasible,
        "overlap_cells": overlap_cells,
        "duplicate_courses": duplicate_courses,
        "duplicate_course_codes": duplicate_course_codes,
        "total_score": float(total_score),
        "preference_satisfaction": pref_sat,
        "total_gap_hours": float(total_gap_hours),
        "active_weekdays": int(active_weekdays),
        "free_weekdays": int(free_weekdays),
        "min_days_off_met": min_days_off_met,
        "time_grid_score": float(time_grid_score),
        "course_pref_score": float(course_pref_score),
        "total_credits": total_credits,
        "crn_checklist": crn_checklist,
    }

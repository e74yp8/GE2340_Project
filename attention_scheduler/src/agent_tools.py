"""Pure-JSON, CWD-independent runtime tools for the CityU Attention-NN scheduler.

All scheduling executes exclusively through the trained PyTorch checkpoint
(`checkpoints/attention_scheduler.pt`) with zero external LLM API dependencies.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.attention_model import load_trained_model, predict_schedule
from src.catalog import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_PROFILES_PATH,
    NUM_DAYS,
    NUM_SLOTS,
    SLOT_START_MIN,
    SLOT_STEP_MIN,
    RequirementSlot,
    SectionCombo,
    StudentProfile,
    build_course_combos,
    build_problem_slots,
    check_exclusive,
    check_prerequisites,
    load_catalog,
    load_profiles,
    meetings_to_grid,
)
from src.preferences import UserPreference, evaluate_schedule, make_time_grid

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CKPT_PATH = _PACKAGE_ROOT / "checkpoints" / "attention_scheduler.pt"
_DEFAULT_HEATMAP_PATH = _PACKAGE_ROOT / "results" / "timetable_preview.png"

DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat")
DAY_FULL_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")

# Module-level caches for fast repeated MCP tool invocations
_CATALOG_CACHE: dict[str, dict[str, Any]] | None = None
_CRN_INDEX_CACHE: dict[str, tuple[dict[str, Any], dict[str, Any]]] | None = None
_PROFILES_CACHE: list[StudentProfile] | None = None
_MODEL_CACHE: tuple[Any, torch.device] | None = None


def _get_catalog() -> dict[str, dict[str, Any]]:
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        _CATALOG_CACHE = load_catalog(str(DEFAULT_CATALOG_PATH))
    return _CATALOG_CACHE


def _get_crn_index() -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    global _CRN_INDEX_CACHE
    if _CRN_INDEX_CACHE is None:
        idx: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for course in _get_catalog().values():
            for sec in course.get("sections", []):
                crn = str(sec.get("crn", "")).strip()
                if crn:
                    idx[crn] = (course, sec)
        _CRN_INDEX_CACHE = idx
    return _CRN_INDEX_CACHE


def _get_profiles() -> list[StudentProfile]:
    global _PROFILES_CACHE
    if _PROFILES_CACHE is None:
        _PROFILES_CACHE = load_profiles(str(DEFAULT_PROFILES_PATH))
    return _PROFILES_CACHE


def _get_model() -> tuple[Any, torch.device]:
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_trained_model(_DEFAULT_CKPT_PATH, device=device)
        _MODEL_CACHE = (model, device)
    return _MODEL_CACHE


def _slot_time_label(idx: int) -> str:
    mins = SLOT_START_MIN + idx * SLOT_STEP_MIN
    return f"{mins // 60:02d}:{mins % 60:02d}"


def _summarize_meetings(meetings: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for mt in meetings:
        day_raw = mt.get("day_of_week", mt.get("day"))
        if day_raw is None:
            continue
        d = int(day_raw)
        day_label = DAY_NAMES[d - 1] if 1 <= d <= 6 else f"D{d}"
        st = str(mt.get("start_time", mt.get("start", "")))
        en = str(mt.get("end_time", mt.get("end", "")))
        key = (day_label, st, en)
        if key not in seen:
            seen.add(key)
            parts.append(f"{day_label} {st}-{en}")
    return ", ".join(parts) if parts else "TBA"


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


def _serialize_combo(combo: SectionCombo) -> dict[str, Any]:
    return {
        "combo_id": combo.combo_id,
        "course_code": combo.course_code,
        "course_title": combo.course_title,
        "credit": float(combo.credit),
        "sections": list(combo.sections),
        "crns": list(combo.crns),
        "times": _summarize_meetings(combo.meetings),
        "buildings": list(combo.buildings),
        "meetings": list(combo.meetings),
        "restrictions": list(combo.restrictions),
        "registration_round": int(combo.registration_round),
    }


def _build_crn_checklist(selected: list[SectionCombo]) -> dict[str, list[dict[str, Any]]]:
    rounds: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
    for combo in selected:
        r = int(combo.registration_round) if combo.registration_round in (1, 2, 3) else 3
        rounds[r].append(
            {
                "course_code": combo.course_code,
                "course_title": combo.course_title,
                "sections": list(combo.sections),
                "crns": list(combo.crns),
                "times": _summarize_meetings(combo.meetings),
                "credit": float(combo.credit),
            }
        )
    return {
        "round_1": rounds[1],
        "round_2": rounds[2],
        "round_3": rounds[3],
    }


def _format_markdown_summary(
    selected: list[SectionCombo],
    eval_res: dict[str, Any],
    pref: UserPreference,
    heading: str = "CityU Course Schedule Summary",
) -> str:
    feasible = bool(eval_res.get("feasible", False))
    pref_sat = float(eval_res.get("preference_satisfaction", 0.0))
    total_score = float(eval_res.get("total_score", 0.0))
    gap_hrs = float(eval_res.get("total_gap_hours", 0.0))
    active_days = int(eval_res.get("active_weekdays", 0))
    free_days = int(eval_res.get("free_weekdays", 0))
    days_off_met = bool(eval_res.get("min_days_off_met", True))
    total_credits = float(eval_res.get("total_credits", sum(c.credit for c in selected)))
    overlap_cells = int(eval_res.get("overlap_cells", 0))
    dup_info = eval_res.get("duplicate_course_codes") or eval_res.get("duplicate_courses", 0)

    lines: list[str] = [f"# {heading}", ""]
    lines.append("## Metrics")
    lines.append(
        f"- **Feasible:** {'Yes (0 conflicts)' if feasible else f'No (overlaps={overlap_cells}, duplicates={dup_info})'}"
    )
    lines.append(f"- **Courses Selected:** {len(selected)} ({total_credits:.1f} credits)")
    lines.append(f"- **Preference Satisfaction:** {pref_sat:.1f}% (score = {total_score:.3f})")
    lines.append(
        f"- **Weekly Load:** {active_days} active weekday(s), {free_days} free weekday(s) "
        f"(min_days_off={pref.min_days_off}: {'Met' if days_off_met else 'Not Met'})"
    )
    lines.append(f"- **Total Same-Day Gaps:** {gap_hrs:.2f} hours")
    lines.append("")

    lines.append("## Selected Courses")
    lines.append("| Course | Title | Sections | CRNs | Meeting Times | Credits | Round |")
    lines.append("|---|---|---|---|---|---|---|")
    for c in selected:
        lines.append(
            f"| {c.course_code} | {c.course_title} | {'+'.join(c.sections)} | "
            f"{', '.join(c.crns)} | {_summarize_meetings(c.meetings)} | {c.credit:.0f} | R{c.registration_round} |"
        )
    lines.append("")

    # Chronological Mon-Sat view
    lines.append("## Weekly Timetable (Mon–Sat)")
    day_events: dict[int, list[tuple[str, str, str, str]]] = {d: [] for d in range(NUM_DAYS)}
    for c in selected:
        seen_mt: set[tuple[int, str, str, str]] = set()
        for mt in c.meetings:
            d_raw = mt.get("day_of_week", mt.get("day"))
            if d_raw is None:
                continue
            d = int(d_raw) - 1
            st = str(mt.get("start_time", mt.get("start", "")))
            en = str(mt.get("end_time", mt.get("end", "")))
            bldg = str(mt.get("building", "")).strip()
            key = (d, st, en, c.course_code)
            if 0 <= d < NUM_DAYS and key not in seen_mt:
                seen_mt.add(key)
                sec_bldg = f"{'+'.join(c.sections)}" + (f" ({bldg})" if bldg else "")
                day_events[d].append((st, en, c.course_code, sec_bldg))

    for d in range(NUM_DAYS):
        evs = sorted(day_events[d], key=lambda x: x[0])
        if not evs:
            lines.append(f"- **{DAY_FULL_NAMES[d]}:** FREE")
        else:
            desc = "; ".join(f"{st}–{en} {code} {sb}" for st, en, code, sb in evs)
            lines.append(f"- **{DAY_FULL_NAMES[d]}:** {desc}")
    lines.append("")

    checklist = _build_crn_checklist(selected)
    round_meta = [
        ("round_1", "Round 1 — Core / Major Required Courses"),
        ("round_2", "Round 2 — Major Electives / Supporting Courses"),
        ("round_3", "Round 3 — GE / Free Electives"),
    ]
    lines.append("## 3-Round CityU AIMS CRN Registration Checklist")
    for rk, title in round_meta:
        items = checklist[rk]
        lines.append(f"### {title}")
        if not items:
            lines.append("- *(None)*")
        else:
            for it in items:
                crns_fmt = ", ".join(f"`{crn}`" for crn in it["crns"])
                lines.append(
                    f"- [ ] **{it['course_code']}** ({'+'.join(it['sections'])}) — CRNs: {crns_fmt} ({it['course_title']})"
                )
    return "\n".join(lines)


def _build_preference(
    time_rules: list[dict[str, Any]] | None = None,
    w_time_grid: float = 1.0,
    w_dense_gaps: float = 0.5,
    w_fewer_days: float = 0.5,
    w_course_pref: float = 0.5,
    min_days_off: int = 0,
    course_prefs: dict[str, float] | None = None,
) -> UserPreference:
    grid = (
        make_time_grid(time_rules)
        if time_rules
        else np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)
    )
    cp = {
        str(k).strip().upper(): float(v)
        for k, v in (course_prefs or {}).items()
    }
    return UserPreference(
        time_grid=grid,
        w_time_grid=float(w_time_grid),
        w_dense_gaps=float(w_dense_gaps),
        w_fewer_days=float(w_fewer_days),
        w_course_pref=float(w_course_pref),
        min_days_off=int(min_days_off),
        course_prefs=cp,
    )


def _infer_registration_round(course_code: str) -> int:
    code = course_code.upper()
    if code.startswith(("GE", "CHIN", "EN")):
        return 3
    if code.startswith(("CS4", "CS3")):
        return 2
    return 1


def _resolve_crns_to_combos(
    crns: list[str],
) -> tuple[list[SectionCombo], list[str], list[str], int]:
    """Resolve raw CRN strings into `SectionCombo` objects.

    Combines distinct linked component sections (e.g. C01 + T01) of the same
    course into a single `SectionCombo`, while keeping duplicate components of
    the same course separate so `evaluate_schedule` catches duplicate courses
    and time overlaps accurately.

    Returns: `(combos, matched_crns, unknown_crns, internal_overlap_cells)`.
    """
    crn_index = _get_crn_index()
    matched_crns: list[str] = []
    unknown_crns: list[str] = []
    by_course: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)

    for raw in crns:
        c_str = str(raw).strip()
        if not c_str:
            continue
        hit = crn_index.get(c_str)
        if hit is None:
            unknown_crns.append(c_str)
        else:
            matched_crns.append(c_str)
            course_code = str(hit[0]["full_code"]).strip().upper()
            by_course[course_code].append(hit)

    combos: list[SectionCombo] = []
    internal_overlaps = 0

    for course_code, pairs in by_course.items():
        course = pairs[0][0]
        course_title = str(course.get("title", "")).strip()
        reg_round = _infer_registration_round(course_code)

        # Group sections by component letter; duplicate components split into separate combos
        groups: list[list[dict[str, Any]]] = []
        used_comps_per_group: list[set[str]] = []

        for _, sec in pairs:
            sec_name = str(sec.get("section", "")).strip()
            comp = sec_name[0].upper() if sec_name else "?"
            placed = False
            for g_idx, used_c in enumerate(used_comps_per_group):
                if comp not in used_c:
                    groups[g_idx].append(sec)
                    used_c.add(comp)
                    placed = True
                    break
            if not placed:
                groups.append([sec])
                used_comps_per_group.append({comp})

        for g_idx, sec_list in enumerate(groups):
            sec_grids = [meetings_to_grid(s.get("meetings", [])) for s in sec_list]
            summed = np.sum(sec_grids, axis=0)
            internal_overlaps += int(np.sum(summed > 1.0 + 1e-6))
            combined_grid = (summed > 0.0).astype(np.float32)

            sec_names = [str(s.get("section", "")).strip() for s in sec_list]
            sec_crns = [str(s.get("crn", "")).strip() for s in sec_list]

            credit_val = 0.0
            for s in sec_list:
                try:
                    credit_val += float(s.get("credit") or 0.0)
                except (TypeError, ValueError):
                    pass
            if credit_val <= 0.0:
                try:
                    credit_val = float(course.get("credit") or 3.0)
                except (TypeError, ValueError):
                    credit_val = 3.0

            meetings: list[dict[str, Any]] = []
            buildings_set: set[str] = set()
            restrictions: list[str] = []
            for s in sec_list:
                for m in s.get("meetings", []):
                    meetings.append(m)
                    b = str(m.get("building", "")).strip()
                    if b:
                        buildings_set.add(b)
                for r in s.get("restrictions", []):
                    if r not in restrictions:
                        restrictions.append(r)

            suffix = "" if g_idx == 0 else f"_dup{g_idx}"
            combos.append(
                SectionCombo(
                    combo_id=f"{course_code}_{'_'.join(sec_names)}{suffix}",
                    course_code=course_code,
                    course_title=course_title,
                    credit=float(credit_val),
                    sections=sec_names,
                    crns=sec_crns,
                    grid=combined_grid,
                    buildings=sorted(buildings_set),
                    meetings=meetings,
                    restrictions=restrictions,
                    registration_round=reg_round,
                )
            )

    return combos, matched_crns, unknown_crns, internal_overlaps


def list_student_profiles() -> dict[str, Any]:
    """List all anonymized CityU student profiles available for scheduling."""
    profiles = _get_profiles()
    items = [
        {
            "profile_id": p.profile_id,
            "label": p.label,
            "major": p.major,
            "cohort": p.cohort,
            "credits_applied": float(p.credits_applied),
            "credits_required": float(p.credits_required),
            "max_credits": float(p.max_credits),
            "num_completed": len(p.completed_courses),
            "num_in_progress": len(p.in_progress_courses),
            "num_requirement_slots": len(p.requirement_slots),
        }
        for p in profiles
    ]
    return _to_json_safe({"ok": True, "count": len(items), "profiles": items})


def get_student_progress(profile_id: str) -> dict[str, Any]:
    """Return a student's degree progress, completed/in-progress courses, and
    eligible requirement slots with candidate section times and CRNs."""
    profiles = _get_profiles()
    profile = next((p for p in profiles if p.profile_id == profile_id), None)
    if profile is None:
        return {
            "ok": False,
            "error": f"Unknown profile_id '{profile_id}'. Available: {[p.profile_id for p in profiles]}",
        }

    catalog = _get_catalog()
    slots = build_problem_slots(profile, catalog, max_combos_per_course=8)

    slot_summaries: list[dict[str, Any]] = []
    for slot in slots:
        by_course: dict[str, list[SectionCombo]] = defaultdict(list)
        for c in slot.candidates:
            by_course[c.course_code].append(c)

        elig_courses = []
        for code in sorted(by_course.keys()):
            c_list = by_course[code]
            elig_courses.append(
                {
                    "course_code": code,
                    "course_title": c_list[0].course_title,
                    "credit": float(c_list[0].credit),
                    "registration_round": int(c_list[0].registration_round),
                    "num_combos": len(c_list),
                    "combos": [
                        {
                            "combo_id": cb.combo_id,
                            "sections": list(cb.sections),
                            "crns": list(cb.crns),
                            "times": _summarize_meetings(cb.meetings),
                            "buildings": list(cb.buildings),
                        }
                        for cb in c_list
                    ],
                }
            )

        slot_summaries.append(
            {
                "slot_id": slot.slot_id,
                "name": slot.name,
                "required": bool(slot.required),
                "num_candidates": len(slot.candidates),
                "num_eligible_courses": len(elig_courses),
                "eligible_courses": elig_courses,
            }
        )

    return _to_json_safe(
        {
            "ok": True,
            "profile_id": profile.profile_id,
            "label": profile.label,
            "major": profile.major,
            "cohort": profile.cohort,
            "credits_applied": float(profile.credits_applied),
            "credits_required": float(profile.credits_required),
            "credits_remaining": max(0.0, float(profile.credits_required - profile.credits_applied)),
            "max_credits": float(profile.max_credits),
            "completed_courses": list(profile.completed_courses),
            "in_progress_courses": list(profile.in_progress_courses),
            "requirement_slots": slot_summaries,
        }
    )


def search_courses(
    subject: str | None = None,
    query: str | None = None,
    major: str = "CSC",
    completed_courses: list[str] | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Search the CityU Sem B 2026/27 catalog by subject, keyword, major, and prerequisites."""
    catalog = _get_catalog()
    taken = {str(c).strip().upper() for c in (completed_courses or [])}
    subj_u = subject.strip().upper() if subject else None
    q_l = query.strip().lower() if query else None
    q_tokens = [tok for tok in q_l.split() if tok] if q_l else []
    major_filter = major.strip().upper() if major else None
    cap = max(1, min(100, int(limit)))

    matches: list[tuple[int, str, dict[str, Any]]] = []
    for code, course in catalog.items():
        if code in taken:
            continue
        course_subj = str(course.get("subject", "")).strip().upper()
        if subj_u and not (course_subj == subj_u or code.startswith(subj_u)):
            continue

        title = str(course.get("title", "")).strip()
        haystack = f"{code} {title} {course_subj}".lower()
        match_score = 0
        if q_l:
            if q_l in haystack:
                match_score += 4
            else:
                hits = sum(1 for tok in q_tokens if tok in haystack)
                if hits == 0:
                    continue
                match_score += hits

        combos = build_course_combos(
            course,
            major=major_filter,
            max_combos=6,
            registration_round=_infer_registration_round(code),
        )
        if not combos:
            continue

        prereq_ok = check_prerequisites(str(course.get("prerequisites", "")), taken)
        excl_ok = check_exclusive(str(course.get("exclusive_courses", "")), taken)
        eligible = bool(prereq_ok and excl_ok)
        if eligible:
            match_score += 2

        entry = {
            "course_code": code,
            "title": title,
            "subject": course_subj,
            "credit": float(combos[0].credit),
            "eligible": eligible,
            "prerequisites_met": prereq_ok,
            "exclusive_ok": excl_ok,
            "prerequisites": str(course.get("prerequisites", "")).strip(),
            "exclusive_courses": str(course.get("exclusive_courses", "")).strip(),
            "num_combos": len(combos),
            "combos": [
                {
                    "combo_id": cb.combo_id,
                    "sections": list(cb.sections),
                    "crns": list(cb.crns),
                    "times": _summarize_meetings(cb.meetings),
                    "buildings": list(cb.buildings),
                }
                for cb in combos
            ],
        }
        matches.append((match_score, code, entry))

    matches.sort(key=lambda x: (-x[0], x[1]))
    results = [item[2] for item in matches[:cap]]
    return _to_json_safe(
        {
            "ok": True,
            "query": query,
            "subject": subj_u,
            "major": major_filter,
            "total_matches": len(matches),
            "count": len(results),
            "courses": results,
        }
    )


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
    """Schedule courses using the standalone trained Conflict-Aware Attention-NN.

    Supported `mode` values:
    - `"beam"` (recommended): Conflict-masked Beam Search (`beam_width` beams)
    - `"greedy"`: Conflict-masked Greedy decoding
    - `"raw"`: Pure unconstrained neural Greedy decoding (no action mask)
    """
    t0 = time.perf_counter()
    catalog = _get_catalog()
    slots: list[RequirementSlot] = []
    source_label = ""
    major_u = major.strip().upper() if major else None

    if custom_slots:
        source_label = "custom_slots"
        for i, s_cfg in enumerate(custom_slots):
            slot_id = str(s_cfg.get("slot_id", f"custom_slot_{i + 1}"))
            name = str(s_cfg.get("name", slot_id))
            required = bool(s_cfg.get("required", True))
            codes = [str(c).strip().upper() for c in s_cfg.get("courses", [])]
            reg_round = int(s_cfg.get("registration_round", 1 if len(codes) == 1 else 2))
            cands: list[SectionCombo] = []
            for code in codes:
                course = catalog.get(code)
                if course is None:
                    continue
                cands.extend(
                    build_course_combos(
                        course,
                        major=major_u,
                        max_combos=8,
                        registration_round=reg_round,
                    )
                )
            if cands:
                slots.append(
                    RequirementSlot(
                        slot_id=slot_id,
                        name=name,
                        candidates=cands,
                        required=required,
                    )
                )
    elif course_codes:
        source_label = "course_codes"
        for i, raw_code in enumerate(course_codes):
            code = str(raw_code).strip().upper()
            course = catalog.get(code)
            if course is None:
                continue
            combos = build_course_combos(
                course,
                major=major_u,
                max_combos=8,
                registration_round=_infer_registration_round(code),
            )
            if combos:
                slots.append(
                    RequirementSlot(
                        slot_id=f"course_{i + 1}_{code}",
                        name=code,
                        candidates=combos,
                        required=True,
                    )
                )
    elif profile_id:
        profiles = _get_profiles()
        profile = next((p for p in profiles if p.profile_id == profile_id), None)
        if profile is None:
            return {
                "ok": False,
                "error": f"Unknown profile_id '{profile_id}'. Available: {[p.profile_id for p in profiles]}",
            }
        source_label = profile.profile_id
        slots = build_problem_slots(profile, catalog, max_combos_per_course=8)
    else:
        return {
            "ok": False,
            "error": "Provide at least one of `profile_id`, `course_codes`, or `custom_slots`.",
        }

    if not slots:
        return {
            "ok": False,
            "source": source_label,
            "error": "No schedulable requirement slots with valid sections were found.",
        }

    pref = _build_preference(
        time_rules=time_rules,
        w_time_grid=w_time_grid,
        w_dense_gaps=w_dense_gaps,
        w_fewer_days=w_fewer_days,
        w_course_pref=w_course_pref,
        min_days_off=min_days_off,
        course_prefs=course_prefs,
    )

    mode_l = str(mode).strip().lower()
    if mode_l == "beam":
        decode_mode = "beam"
        mask_conflicts = True
    elif mode_l == "greedy":
        decode_mode = "greedy"
        mask_conflicts = True
    elif mode_l == "raw":
        decode_mode = "greedy"
        mask_conflicts = False
    else:
        return {
            "ok": False,
            "error": f"Unsupported mode '{mode}'. Choose one of 'beam', 'greedy', or 'raw'.",
        }

    model, device = _get_model()
    res = predict_schedule(
        model,
        slots,
        pref,
        mode=decode_mode,
        beam_width=max(1, int(beam_width)),
        mask_hard_conflicts=mask_conflicts,
        device=device,
    )
    selected: list[SectionCombo] = res["selected"]
    eval_res: dict[str, Any] = res["eval"]
    checklist = _build_crn_checklist(selected)
    md_summary = _format_markdown_summary(
        selected,
        eval_res,
        pref,
        heading=f"CityU Attention-NN Schedule ({source_label})",
    )
    total_ms = (time.perf_counter() - t0) * 1000.0

    return _to_json_safe(
        {
            "ok": True,
            "source": source_label,
            "mode": mode_l,
            "beam_width": max(1, int(beam_width)) if decode_mode == "beam" else 1,
            "mask_hard_conflicts": mask_conflicts,
            "device": str(device),
            "num_slots": len(slots),
            "total_candidates": sum(len(s.candidates) for s in slots),
            "selected": [_serialize_combo(c) for c in selected],
            "selected_crns": [crn for c in selected for crn in c.crns],
            "eval": eval_res,
            "crn_checklist": checklist,
            "markdown_summary": md_summary,
            "inference_time_ms": round(float(res.get("time_ms", 0.0)), 3),
            "total_time_ms": round(total_ms, 3),
        }
    )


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
    """Validate and score any CRN list against CityU timetable constraints and user preferences."""
    pref = _build_preference(
        time_rules=time_rules,
        w_time_grid=w_time_grid,
        w_dense_gaps=w_dense_gaps,
        w_fewer_days=w_fewer_days,
        w_course_pref=w_course_pref,
        min_days_off=min_days_off,
        course_prefs=course_prefs,
    )
    combos, matched_crns, unknown_crns, internal_overlaps = _resolve_crns_to_combos(crns)
    eval_res = dict(evaluate_schedule(combos, pref))

    if internal_overlaps > 0:
        eval_res["overlap_cells"] = int(eval_res.get("overlap_cells", 0)) + internal_overlaps
        eval_res["feasible"] = False
        eval_res["preference_satisfaction"] = 0.0
    if unknown_crns or not combos:
        eval_res["feasible"] = False
        if not combos:
            eval_res["preference_satisfaction"] = 0.0

    checklist = _build_crn_checklist(combos)
    md_summary = _format_markdown_summary(
        combos,
        eval_res,
        pref,
        heading="CityU CRN Schedule Evaluation",
    )

    return _to_json_safe(
        {
            "ok": True,
            "requested_crns": [str(c).strip() for c in crns],
            "matched_crns": matched_crns,
            "unknown_crns": unknown_crns,
            "selected": [_serialize_combo(c) for c in combos],
            "eval": eval_res,
            "crn_checklist": checklist,
            "markdown_summary": md_summary,
        }
    )


def render_timetable_heatmap(
    crns: list[str],
    time_rules: list[dict[str, Any]] | None = None,
    title: str = "",
    output_path: str | None = None,
) -> dict[str, Any]:
    """Render a side-by-side 6×28 user preference mask vs. scheduled occupancy PNG heatmap."""
    pref = _build_preference(time_rules=time_rules)
    combos, matched_crns, unknown_crns, internal_overlaps = _resolve_crns_to_combos(crns)
    eval_res = dict(evaluate_schedule(combos, pref))
    if internal_overlaps > 0 or unknown_crns or not combos:
        eval_res["feasible"] = False

    out_file = Path(output_path).expanduser().resolve() if output_path else _DEFAULT_HEATMAP_PATH
    out_file.parent.mkdir(parents=True, exist_ok=True)

    pref_mat = pref.time_grid.T  # (28, 6)
    fig, axes = plt.subplots(
        1, 2, figsize=(15.4, 7.0), dpi=300, sharey=True, gridspec_kw={"wspace": 0.24}
    )

    # Panel A: User Preference Mask
    ax0 = axes[0]
    im = ax0.imshow(pref_mat, aspect="auto", cmap="RdYlGn", vmin=-1.0, vmax=1.0, interpolation="nearest")
    ax0.set_title("A. User Time-Preference Mask (6 × 28)", fontsize=11, fontweight="bold", pad=10)
    ax0.set_xticks(range(NUM_DAYS))
    ax0.set_xticklabels(DAY_NAMES, fontsize=10, fontweight="bold")
    ytick_idx = list(range(0, NUM_SLOTS, 2))
    ax0.set_yticks(ytick_idx)
    ax0.set_yticklabels([_slot_time_label(i) for i in ytick_idx], fontsize=9)
    ax0.set_ylabel("Time of Day (30-min slots, 09:00–23:00)", fontsize=10)
    cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
    cbar.set_label("Preference Weight (-1 = Avoid, +1 = Prefer)", fontsize=9)
    ax0.set_xticks(np.arange(-0.5, NUM_DAYS, 1), minor=True)
    ax0.set_yticks(np.arange(-0.5, NUM_SLOTS, 1), minor=True)
    ax0.grid(which="minor", color="white", linestyle="-", linewidth=0.5, alpha=0.6)
    ax0.tick_params(which="minor", length=0)

    # Panel B: Selected Schedule Occupancy
    ax1 = axes[1]
    ax1.imshow(pref_mat, aspect="auto", cmap="RdYlGn", vmin=-1.0, vmax=1.0, alpha=0.22, interpolation="nearest")
    palette = ["#1D4E89", "#00B2CA", "#F79256", "#7DCFB6", "#6B4C9A", "#C73E1D"]
    occ_total = np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)

    for idx, combo in enumerate(combos):
        color = palette[idx % len(palette)]
        occ_total += combo.grid
        for d in range(NUM_DAYS):
            active = np.where(combo.grid[d] > 0.5)[0]
            if active.size == 0:
                continue
            runs = np.split(active, np.where(np.diff(active) > 1)[0] + 1)
            for run in runs:
                y0 = run[0] - 0.48
                height = len(run) - 0.04
                rect = mpatches.FancyBboxPatch(
                    (d - 0.45, y0),
                    0.90,
                    height,
                    boxstyle="round,pad=0.02,rounding_size=0.12",
                    facecolor=color,
                    edgecolor="white",
                    linewidth=1.5,
                    alpha=0.94,
                )
                ax1.add_patch(rect)
                mid_y = float(run[0] + run[-1]) / 2.0
                sec_lbl = "+".join(combo.sections)
                time_lbl = f"{_slot_time_label(int(run[0]))}–{_slot_time_label(int(run[-1]) + 1)}"
                ax1.text(
                    d,
                    mid_y,
                    f"{combo.course_code}\n{sec_lbl}\n{time_lbl}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7.8,
                    fontweight="bold",
                )

    for d in range(5):
        if np.sum(occ_total[d]) == 0:
            ax1.text(
                d,
                1.2,
                "DAY\nOFF",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#2A9D8F",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#E9F7F5", edgecolor="#2A9D8F", linewidth=1.2),
            )

    ax1.set_xlim(-0.5, NUM_DAYS - 0.5)
    ax1.set_ylim(NUM_SLOTS - 0.5, -0.5)
    ax1.set_xticks(range(NUM_DAYS))
    ax1.set_xticklabels(DAY_NAMES, fontsize=10, fontweight="bold")
    ax1.set_xticks(np.arange(-0.5, NUM_DAYS, 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, NUM_SLOTS, 1), minor=True)
    ax1.grid(which="minor", color="#CCCCCC", linestyle="-", linewidth=0.5, alpha=0.5)
    ax1.tick_params(which="minor", length=0)

    sat = float(eval_res.get("preference_satisfaction", 0.0))
    free_d = int(eval_res.get("free_weekdays", 0))
    gaps = float(eval_res.get("total_gap_hours", 0.0))
    ax1.set_title(
        f"B. Selected Schedule (Sat={sat:.1f}%, Free Weekdays={free_d}, Gaps={gaps:.1f}h)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    banner = title.strip() if title and title.strip() else "CityU Course Timetable Heatmap"
    fig.suptitle(banner, fontsize=12, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.90, wspace=0.24)
    fig.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close(fig)

    return _to_json_safe(
        {
            "ok": True,
            "output_path": str(out_file),
            "exists": out_file.exists(),
            "file_size_bytes": out_file.stat().st_size if out_file.exists() else 0,
            "num_courses": len(combos),
            "matched_crns": matched_crns,
            "unknown_crns": unknown_crns,
            "eval": eval_res,
        }
    )

"""Pure-JSON, CWD-independent runtime tools for the standalone CityU CSP solver.

Executes exclusively through ``CSPSolver`` (exact branch-and-bound + conflict
repair), shared catalog/preference helpers, and ``data_pipeline/`` with zero
neural-network or external LLM API dependencies.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ATTENTION_DIR = _REPO_ROOT / "attention_scheduler"
DEFAULT_CATALOG_PATH = _REPO_ROOT / "data" / "courses_with_crn.json"
DEFAULT_PROFILES_PATH = _REPO_ROOT / "data" / "student_profiles.json"

DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat")
DAY_FULL_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")
NUM_DAYS = 6

# Module-level caches for fast repeated MCP tool invocations
_CATALOG_CACHE: dict[str, dict[str, Any]] | None = None
_CRN_INDEX_CACHE: dict[str, tuple[dict[str, Any], dict[str, Any]]] | None = None
_PROFILES_CACHE: list[Any] | None = None


def _ensure_paths() -> None:
    """Ensure repo root and shared catalog/preference package root are importable."""
    for target in (str(_REPO_ROOT), str(_ATTENTION_DIR)):
        if target not in sys.path:
            sys.path.insert(0, target)


def _invalidate_catalog_cache() -> None:
    global _CATALOG_CACHE, _CRN_INDEX_CACHE
    _CATALOG_CACHE = None
    _CRN_INDEX_CACHE = None


def _invalidate_profiles_cache() -> None:
    global _PROFILES_CACHE
    _PROFILES_CACHE = None


def _load_raw_catalog_map(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load catalog JSON keyed by uppercase course code using stdlib only."""
    target = path or DEFAULT_CATALOG_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "courses" in raw:
        courses = raw["courses"]
    elif isinstance(raw, list):
        courses = raw
    elif isinstance(raw, dict):
        return {str(k).strip().upper(): v for k, v in raw.items()}
    else:
        raise ValueError(f"Unsupported catalog JSON format in {target}")
    return {
        str(c["full_code"]).strip().upper(): c
        for c in courses
        if isinstance(c, dict) and c.get("full_code")
    }


def _get_catalog() -> dict[str, dict[str, Any]]:
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        _CATALOG_CACHE = _load_raw_catalog_map(DEFAULT_CATALOG_PATH)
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


def _get_profiles() -> list[Any]:
    global _PROFILES_CACHE
    if _PROFILES_CACHE is None:
        _ensure_paths()
        from src.catalog import load_profiles

        _PROFILES_CACHE = load_profiles(str(DEFAULT_PROFILES_PATH))
    return _PROFILES_CACHE


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    # Handle numpy scalar/array values cleanly without requiring numpy at import time
    mod = type(obj).__module__
    if mod == "numpy":
        if hasattr(obj, "tolist"):
            return _to_json_safe(obj.tolist())
        if hasattr(obj, "item"):
            return obj.item()
    return obj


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


def _serialize_combo(combo: Any) -> dict[str, Any]:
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


def _build_crn_checklist(selected: list[Any]) -> dict[str, list[dict[str, Any]]]:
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


def _infer_registration_round(course_code: str) -> int:
    code = course_code.upper()
    if code.startswith(("GE", "CHIN", "EN", "LC")):
        return 3
    if len(code) >= 5 and any(ch.isdigit() for ch in code):
        digits = "".join(ch for ch in code if ch.isdigit())
        if digits and digits[0] in ("3", "4"):
            return 2
    return 1


def _format_markdown_summary(
    selected: list[Any],
    eval_res: dict[str, Any],
    pref: Any,
    heading: str = "CityU Exact CSP Schedule Summary",
    *,
    optimal: bool | None = None,
    nodes_visited: int | None = None,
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
    if optimal is not None:
        opt_label = "Proven optimal within budget" if optimal else "Best feasible within budget"
        nodes_suffix = f" ({nodes_visited} nodes)" if nodes_visited is not None else ""
        lines.append(f"- **CSP Optimality:** {opt_label}{nodes_suffix}")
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

    lines.append("## Weekly Timetable (Mon-Sat)")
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
            desc = "; ".join(f"{st}-{en} {code} {sb}" for st, en, code, sb in evs)
            lines.append(f"- **{DAY_FULL_NAMES[d]}:** {desc}")
    lines.append("")

    checklist = _build_crn_checklist(selected)
    round_meta = [
        ("round_1", "Round 1 - Core / Major Required Courses"),
        ("round_2", "Round 2 - Major Electives / Supporting Courses"),
        ("round_3", "Round 3 - GE / Free Electives"),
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
                    f"- [ ] **{it['course_code']}** ({'+'.join(it['sections'])}) - CRNs: {crns_fmt} ({it['course_title']})"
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
) -> Any:
    _ensure_paths()
    import numpy as np
    from src.catalog import NUM_SLOTS
    from src.preferences import UserPreference, make_time_grid

    grid = (
        make_time_grid(time_rules)
        if time_rules
        else np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)
    )
    cp = {str(k).strip().upper(): float(v) for k, v in (course_prefs or {}).items()}
    return UserPreference(
        time_grid=grid,
        w_time_grid=float(w_time_grid),
        w_dense_gaps=float(w_dense_gaps),
        w_fewer_days=float(w_fewer_days),
        w_course_pref=float(w_course_pref),
        min_days_off=int(min_days_off),
        course_prefs=cp,
    )


def _resolve_crns_to_combos(
    crns: list[str],
) -> tuple[list[Any], list[str], list[str], int]:
    """Resolve raw CRN strings into SectionCombo objects."""
    _ensure_paths()
    import numpy as np
    from src.catalog import SectionCombo, meetings_to_grid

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

    combos: list[Any] = []
    internal_overlaps = 0

    for course_code, pairs in by_course.items():
        course = pairs[0][0]
        course_title = str(course.get("title", "")).strip()
        reg_round = _infer_registration_round(course_code)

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


def _build_slots_from_inputs(
    *,
    profile_id: str | None = None,
    course_codes: list[str] | None = None,
    custom_slots: list[dict[str, Any]] | None = None,
    major: str | None = None,
    college: str | None = None,
) -> tuple[list[Any], str, str | None]:
    """Build RequirementSlot list from custom_slots, course_codes, or profile_id."""
    _ensure_paths()
    from src.catalog import RequirementSlot, build_course_combos, build_problem_slots

    catalog = _get_catalog()
    major_u = major.strip().upper() if major and major.strip() else None
    college_u = college.strip().upper() if college and college.strip() else None
    slots: list[Any] = []

    if custom_slots:
        source_label = "custom_slots"
        for i, s_cfg in enumerate(custom_slots):
            slot_id = str(s_cfg.get("slot_id", f"custom_slot_{i + 1}"))
            name = str(s_cfg.get("name", slot_id))
            required = bool(s_cfg.get("required", True))
            codes = [str(c).strip().upper() for c in s_cfg.get("courses", [])]
            reg_round = int(s_cfg.get("registration_round", 1 if len(codes) == 1 else 2))
            cands: list[Any] = []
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
                        college=college_u,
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
        return slots, source_label, None

    if course_codes:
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
                college=college_u,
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
        return slots, source_label, None

    if profile_id:
        profiles = _get_profiles()
        profile = next((p for p in profiles if p.profile_id == profile_id), None)
        if profile is None:
            return (
                [],
                profile_id,
                f"Unknown profile_id '{profile_id}'. Available: {[p.profile_id for p in profiles]}",
            )
        slots = build_problem_slots(profile, catalog, max_combos_per_course=8)
        return slots, profile.profile_id, None

    return (
        [],
        "",
        "Provide at least one of `profile_id`, `course_codes`, or `custom_slots`.",
    )


# ---------------------------------------------------------------------------
# Public MCP tool functions (10 standalone CSP tools)
# ---------------------------------------------------------------------------


def list_student_profiles() -> dict[str, Any]:
    """List all anonymized CityU student profiles available for scheduling."""
    if not DEFAULT_PROFILES_PATH.is_file():
        return {"ok": False, "error": f"Student profiles file not found: {DEFAULT_PROFILES_PATH}"}
    raw = json.loads(DEFAULT_PROFILES_PATH.read_text(encoding="utf-8"))
    raw_items = raw["profiles"] if isinstance(raw, dict) and "profiles" in raw else raw
    items = [
        {
            "profile_id": str(p["profile_id"]),
            "label": str(p["label"]),
            "major": str(p["major"]),
            "college": p.get("college"),
            "cohort": int(p["cohort"]),
            "credits_applied": float(p.get("credits_applied", 0.0)),
            "credits_required": float(p.get("credits_required", 120.0)),
            "max_credits": float(p.get("max_credits", 144.0)),
            "num_completed": len(p.get("completed_courses", [])),
            "num_in_progress": len(p.get("in_progress_courses", [])),
            "num_requirement_slots": len(p.get("requirement_slots", [])),
        }
        for p in raw_items
    ]
    return _to_json_safe({"ok": True, "count": len(items), "profiles": items})


def get_student_progress(profile_id: str) -> dict[str, Any]:
    """Inspect a student's degree progress and eligible requirement slots."""
    _ensure_paths()
    from src.catalog import build_problem_slots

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
        by_course: dict[str, list[Any]] = defaultdict(list)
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
            "college": getattr(profile, "college", None),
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
    major: str | None = None,
    college: str | None = None,
    completed_courses: list[str] | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Search the CityU catalog by subject, keyword, major/college, and prerequisites."""
    _ensure_paths()
    from src.catalog import build_course_combos, check_exclusive, check_prerequisites

    catalog = _get_catalog()
    taken = {str(c).strip().upper() for c in (completed_courses or [])}
    subj_u = subject.strip().upper() if subject else None
    q_l = query.strip().lower() if query else None
    q_tokens = [tok for tok in q_l.split() if tok] if q_l else []
    major_filter = major.strip().upper() if major and major.strip() else None
    college_filter = college.strip().upper() if college and college.strip() else None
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
            college=college_filter,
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
            "college": college_filter,
            "total_matches": len(matches),
            "count": len(results),
            "courses": results,
        }
    )


def check_data_status(
    catalog_path: str | None = None,
    profiles_path: str | None = None,
) -> dict[str, Any]:
    """Check whether CityU CRN catalog and student profile files are present and valid."""
    _ensure_paths()
    from data_pipeline.crn_scraper import check_catalog_status

    cat_target = Path(catalog_path).expanduser().resolve() if catalog_path else DEFAULT_CATALOG_PATH
    prof_target = Path(profiles_path).expanduser().resolve() if profiles_path else DEFAULT_PROFILES_PATH

    catalog_status = check_catalog_status(cat_target)

    profiles_info: dict[str, Any] = {
        "exists": prof_target.is_file(),
        "path": str(prof_target),
        "valid": False,
        "count": 0,
        "profile_ids": [],
        "term": None,
        "semester": None,
        "file_size_bytes": prof_target.stat().st_size if prof_target.is_file() else 0,
        "error": None,
    }
    if prof_target.is_file():
        try:
            raw_profs = json.loads(prof_target.read_text(encoding="utf-8"))
            items = raw_profs.get("profiles", []) if isinstance(raw_profs, dict) else raw_profs
            if isinstance(items, list):
                profiles_info["valid"] = True
                profiles_info["count"] = len(items)
                profiles_info["profile_ids"] = [
                    str(it.get("profile_id", "")) for it in items if isinstance(it, dict)
                ]
            if isinstance(raw_profs, dict):
                profiles_info["term"] = raw_profs.get("term")
                profiles_info["semester"] = raw_profs.get("semester")
        except Exception as exc:
            profiles_info["error"] = str(exc)

    actions_needed: list[str] = []
    if not catalog_status.get("exists"):
        actions_needed.append(
            "CRN catalog is missing. Call `refresh_crn_catalog(term='202702')` or run "
            "`python3 -m data_pipeline crn --term 202702`."
        )
    elif not catalog_status.get("valid"):
        actions_needed.append(
            "CRN catalog failed schema validation. Re-scrape via `refresh_crn_catalog` "
            "or inspect with `python3 -m data_pipeline validate`."
        )
    if not profiles_info["exists"] or not profiles_info["valid"]:
        actions_needed.append(
            "No valid saved student profiles found. Call `ingest_degreeworks_audit` on a pasted "
            "or saved DegreeWorks audit to generate solver-ready `custom_slots`."
        )

    scaffold_commands = {
        "refresh_catalog_public": "python3 -m data_pipeline crn --term 202702 --output data/courses_with_crn.json",
        "refresh_catalog_subjects": "python3 -m data_pipeline crn --term 202702 --subjects CS GE MA --output data/courses_with_crn.json",
        "parse_saved_banweb_html": "python3 -m data_pipeline crn --term 202702 --from-html-dir <html_dir> --output data/courses_with_crn.json",
        "validate_catalog": "python3 -m data_pipeline validate --catalog data/courses_with_crn.json",
        "ingest_degreeworks_cli": "python3 -m data_pipeline degreeworks --from-html <audit.html> --target-credits 15",
        "solve_csp_cli": "python3 -m csp_solver.src --degreeworks-file <audit.html> --target-credits 15",
    }

    ready = bool(catalog_status.get("exists") and catalog_status.get("valid"))
    return _to_json_safe(
        {
            "ok": True,
            "solver_backend": "csp",
            "ready": ready,
            "catalog": catalog_status,
            "profiles": profiles_info,
            "actions_needed": actions_needed,
            "scaffold_commands": scaffold_commands,
        }
    )


def refresh_crn_catalog(
    term: str = "202702",
    subjects: list[str] | None = None,
    output_path: str | None = None,
    source: str = "bwckschd",
    skip_details: bool = False,
) -> dict[str, Any]:
    """Live-scrape CityU Banweb CRN catalog and invalidate cached catalog if updated."""
    _ensure_paths()
    from data_pipeline.crn_scraper import refresh_crn_catalog as _pipeline_refresh

    target_path = Path(output_path).expanduser().resolve() if output_path else DEFAULT_CATALOG_PATH
    summary = _pipeline_refresh(
        term=str(term),
        subjects=subjects,
        output_path=target_path,
        source=source,
        skip_details=bool(skip_details),
    )
    if summary.get("ok") and target_path == DEFAULT_CATALOG_PATH.resolve():
        _invalidate_catalog_cache()
    return _to_json_safe(summary)


def parse_banweb_html_to_catalog(
    overview_html: str | None = None,
    detail_html_by_code: dict[str, str] | None = None,
    term: str = "202702",
    semester: str | None = None,
    merge_with_existing: bool = False,
    save_to_path: str | None = None,
) -> dict[str, Any]:
    """Parse Banweb overview and/or detail HTML into the canonical CityU CRN catalog schema."""
    if not overview_html and not detail_html_by_code:
        return {
            "ok": False,
            "error": "Provide at least one of `overview_html` or `detail_html_by_code`.",
        }

    _ensure_paths()
    from data_pipeline.crn_scraper import build_catalog_from_html, validate_catalog_data

    existing_catalog: dict[str, Any] | None = None
    if merge_with_existing and DEFAULT_CATALOG_PATH.is_file():
        existing_catalog = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))

    try:
        payload = build_catalog_from_html(
            overview_html=overview_html,
            detail_html_by_code=detail_html_by_code,
            term=str(term),
            semester=semester,
            existing_catalog=existing_catalog,
        )
        validation = validate_catalog_data(payload)
    except Exception as exc:
        return {"ok": False, "error": f"Failed to parse Banweb HTML: {exc}"}

    saved_path_str: str | None = None
    if save_to_path:
        out_path = Path(save_to_path).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        saved_path_str = str(out_path)
        if out_path == DEFAULT_CATALOG_PATH.resolve():
            _invalidate_catalog_cache()

    courses = payload.get("courses", [])
    courses_summary = [
        {
            "full_code": c.get("full_code", ""),
            "title": c.get("title", ""),
            "credit": c.get("credit", 0),
            "num_sections": len(c.get("sections", [])),
            "crns": [s.get("crn", "") for s in c.get("sections", [])],
            "prerequisites": c.get("prerequisites", ""),
            "exclusive_courses": c.get("exclusive_courses", ""),
        }
        for c in courses[:50]
    ]

    result: dict[str, Any] = {
        "ok": True,
        "term": payload["term"],
        "semester": payload["semester"],
        "total_courses": payload["total_courses"],
        "total_sections": sum(len(c.get("sections", [])) for c in courses),
        "course_codes": [c.get("full_code", "") for c in courses],
        "courses_summary": courses_summary,
        "validation": validation,
        "saved_path": saved_path_str,
    }
    if saved_path_str is None and len(courses) <= 100:
        result["catalog"] = payload
    return _to_json_safe(result)


def ingest_degreeworks_audit(
    content: str,
    content_type: str = "auto",
    major: str | None = None,
    college: str | None = None,
    target_credits: float = 15.0,
    profile_id: str = "live_student_anon",
    save_profile: bool = False,
) -> dict[str, Any]:
    """Parse pasted DegreeWorks text, saved HTML, or JSON into anonymized solver-ready slots.

    Auto-detects student major and college from the audit when not explicitly supplied,
    strips all personal identifiers, and filters eligible courses against the CRN catalog.
    """
    if not isinstance(content, str) or not content.strip():
        return {"ok": False, "error": "Provide non-empty DegreeWorks HTML, plain text, JSON, or file path."}

    _ensure_paths()
    from data_pipeline.degreeworks import ingest_degreeworks

    catalog: dict[str, dict[str, Any]] | None = None
    catalog_filtered = False
    if DEFAULT_CATALOG_PATH.is_file():
        catalog = _get_catalog()
        catalog_filtered = True

    try:
        res = ingest_degreeworks(
            content=content,
            content_type=content_type,
            major=major if (major and major.strip()) else None,
            college=college if (college and college.strip()) else None,
            target_credits=float(target_credits),
            profile_id=profile_id,
            catalog=catalog,
        )
    except Exception as exc:
        return {"ok": False, "error": f"Failed to parse DegreeWorks audit: {exc}"}

    profile_dict = dict(res["profile"])
    saved_to_profiles = False
    saved_profiles_path: str | None = None

    if save_profile:
        prof_path = DEFAULT_PROFILES_PATH
        if prof_path.is_file():
            raw = json.loads(prof_path.read_text(encoding="utf-8"))
        else:
            raw = {"term": 202702, "semester": "Semester B 2026/27", "profiles": []}
        profiles_list = list(raw.get("profiles", [])) if isinstance(raw, dict) else list(raw)
        replaced = False
        for idx, existing in enumerate(profiles_list):
            if isinstance(existing, dict) and existing.get("profile_id") == profile_dict["profile_id"]:
                profiles_list[idx] = profile_dict
                replaced = True
                break
        if not replaced:
            profiles_list.append(profile_dict)
        if isinstance(raw, dict):
            raw["profiles"] = profiles_list
            out_payload: Any = raw
        else:
            out_payload = profiles_list
        prof_path.parent.mkdir(parents=True, exist_ok=True)
        prof_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _invalidate_profiles_cache()
        saved_to_profiles = True
        saved_profiles_path = str(prof_path)

    return _to_json_safe(
        {
            "ok": True,
            "source_format": res["source_format"],
            "catalog_filtered": catalog_filtered,
            "profile": profile_dict,
            "custom_slots": res["custom_slots"],
            "completed_courses": res["completed_courses"],
            "in_progress_courses": res["in_progress_courses"],
            "still_needed_requirements": res["still_needed_requirements"],
            "exceptions": res["exceptions"],
            "summary": res["summary"],
            "saved_to_profiles": saved_to_profiles,
            "saved_profiles_path": saved_profiles_path,
            "next_step": "Pass `custom_slots`, `major`, and `college` directly to `solve_with_csp(...)`.",
        }
    )


def solve_with_csp(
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
    major: str | None = None,
    college: str | None = None,
    time_limit_s: float = 2.0,
    max_nodes: int = 200_000,
) -> dict[str, Any]:
    """Solve a CityU course timetable using exact branch-and-bound CSP search."""
    _ensure_paths()
    from csp_solver.src.solver import CSPSolver

    t0 = time.perf_counter()
    slots, source_label, err = _build_slots_from_inputs(
        profile_id=profile_id,
        course_codes=course_codes,
        custom_slots=custom_slots,
        major=major,
        college=college,
    )
    if err is not None:
        return {"ok": False, "error": err}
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

    solver = CSPSolver(time_limit_s=float(time_limit_s), max_nodes=int(max_nodes))
    res = solver.solve(slots, pref)
    selected: list[Any] = list(res["selected"])
    eval_res: dict[str, Any] = dict(res["eval"])
    checklist = _build_crn_checklist(selected)
    md_summary = _format_markdown_summary(
        selected,
        eval_res,
        pref,
        heading=f"CityU Exact CSP Schedule ({source_label})",
        optimal=bool(res["optimal"]),
        nodes_visited=int(res["nodes_visited"]),
    )
    total_ms = (time.perf_counter() - t0) * 1000.0

    return _to_json_safe(
        {
            "ok": True,
            "source": source_label,
            "mode": "solve",
            "optimal": bool(res["optimal"]),
            "nodes_visited": int(res["nodes_visited"]),
            "time_ms": round(float(res.get("time_ms", 0.0)), 3),
            "total_time_ms": round(total_ms, 3),
            "num_slots": len(slots),
            "total_candidates": sum(len(s.candidates) for s in slots),
            "selected": [_serialize_combo(c) for c in selected],
            "selected_crns": [crn for c in selected for crn in c.crns],
            "eval": eval_res,
            "crn_checklist": checklist,
            "markdown_summary": md_summary,
        }
    )


def _map_crns_to_slot_selection(
    slots: list[Any],
    draft_combos: list[Any],
    requested_crn_set: set[str],
) -> tuple[list[Any], list[str]]:
    """Map draft combos/CRNs to slot-aligned candidate combos for CSPSolver.repair."""
    slot_selection: list[Any] = [None] * len(slots)
    used_draft: set[int] = set()

    # Pass 1: exact CRN-set match against a slot candidate
    for s_idx, slot in enumerate(slots):
        for d_idx, dc in enumerate(draft_combos):
            if d_idx in used_draft:
                continue
            dc_crns = set(dc.crns)
            hit = next((cb for cb in slot.candidates if set(cb.crns) == dc_crns), None)
            if hit is not None:
                slot_selection[s_idx] = hit
                used_draft.add(d_idx)
                break

    # Pass 2: subset CRN match or same course with overlapping CRN
    for s_idx, slot in enumerate(slots):
        if slot_selection[s_idx] is not None:
            continue
        for d_idx, dc in enumerate(draft_combos):
            if d_idx in used_draft:
                continue
            dc_crns = set(dc.crns)
            hit = next(
                (
                    cb
                    for cb in slot.candidates
                    if cb.course_code == dc.course_code and (set(cb.crns) & dc_crns)
                ),
                None,
            )
            if hit is not None:
                slot_selection[s_idx] = hit
                used_draft.add(d_idx)
                break

    # Pass 3: raw requested_crn_set full-combo match (handles duplicate CRNs or split combos)
    for s_idx, slot in enumerate(slots):
        if slot_selection[s_idx] is not None:
            continue
        hit = next(
            (cb for cb in slot.candidates if cb.crns and set(cb.crns) <= requested_crn_set),
            None,
        )
        if hit is not None:
            slot_selection[s_idx] = hit

    missing_required = [
        slot.slot_id
        for slot, chosen in zip(slots, slot_selection)
        if slot.required and chosen is None
    ]
    return slot_selection, missing_required


def repair_schedule_with_csp(
    selected_crns: list[str],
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
    major: str | None = None,
    college: str | None = None,
    time_limit_s: float = 2.0,
    max_nodes: int = 200_000,
) -> dict[str, Any]:
    """Verify and repair an existing CRN list against requirement slots using CSPSolver.repair."""
    _ensure_paths()
    from csp_solver.src.solver import CSPSolver

    t0 = time.perf_counter()
    slots, source_label, err = _build_slots_from_inputs(
        profile_id=profile_id,
        course_codes=course_codes,
        custom_slots=custom_slots,
        major=major,
        college=college,
    )
    if err is not None:
        return {"ok": False, "error": err}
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

    draft_combos, matched_crns, unknown_crns, internal_overlaps = _resolve_crns_to_combos(selected_crns)
    req_crn_set = {str(c).strip() for c in (selected_crns or []) if str(c).strip()}
    slot_selection, missing_required = _map_crns_to_slot_selection(slots, draft_combos, req_crn_set)

    solver = CSPSolver(time_limit_s=float(time_limit_s), max_nodes=int(max_nodes))
    res = solver.repair(slots, pref, slot_selection)

    # If the draft omitted one or more required slots and the remaining partial picks had
    # zero overlaps, CSPSolver.repair treats the partial list as feasible; complete it cleanly.
    if missing_required and not res.get("repaired_slots"):
        full_res = solver.solve(slots, pref)
        full_res["mode"] = "repair"
        full_res["repaired_slots"] = list(missing_required)
        full_res["dropped_conflicts"] = int(internal_overlaps > 0) + len(unknown_crns)
        full_res["conflicts_before"] = int(internal_overlaps) + len(missing_required) + len(unknown_crns)
        res = full_res

    selected: list[Any] = list(res["selected"])
    eval_res: dict[str, Any] = dict(res["eval"])
    checklist = _build_crn_checklist(selected)
    md_summary = _format_markdown_summary(
        selected,
        eval_res,
        pref,
        heading=f"CityU CSP Verified & Repaired Schedule ({source_label})",
        optimal=bool(res["optimal"]),
        nodes_visited=int(res["nodes_visited"]),
    )
    total_ms = (time.perf_counter() - t0) * 1000.0

    return _to_json_safe(
        {
            "ok": True,
            "source": source_label,
            "mode": "repair",
            "optimal": bool(res["optimal"]),
            "nodes_visited": int(res["nodes_visited"]),
            "time_ms": round(float(res.get("time_ms", 0.0)), 3),
            "total_time_ms": round(total_ms, 3),
            "conflicts_before": int(res.get("conflicts_before", 0)) + int(internal_overlaps),
            "repaired_slots": list(res.get("repaired_slots", [])),
            "dropped_conflicts": int(res.get("dropped_conflicts", 0)),
            "requested_crns": [str(c).strip() for c in (selected_crns or [])],
            "matched_crns": matched_crns,
            "unknown_crns": unknown_crns,
            "selected": [_serialize_combo(c) for c in selected],
            "selected_crns": [crn for c in selected for crn in c.crns],
            "eval": eval_res,
            "crn_checklist": checklist,
            "markdown_summary": md_summary,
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
    _ensure_paths()
    from src.preferences import evaluate_schedule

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

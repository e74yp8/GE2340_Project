"""Command line entry point: ``python -m csp_solver.src``.

Examples
--------
    python -m csp_solver.src --list-profiles
    python -m csp_solver.src --profile cs_year4_real_anon
    python -m csp_solver.src --profile cs_year4_real_anon --compare-attention
    python -m csp_solver.src --profile cs_year4_real_anon --json
    python -m csp_solver.src --degreeworks-file my_audit.html --major AC --college CB --target-credits 15
    python -m csp_solver.src --catalog data/courses_with_crn.json --degreeworks-file audit.txt --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# The attention sources import as ``src.*``, so that directory goes on sys.path.
ATTENTION_DIR = REPO_ROOT / "attention_scheduler"
if str(ATTENTION_DIR) not in sys.path:
    sys.path.insert(0, str(ATTENTION_DIR))

from src.catalog import StudentProfile, build_problem_slots, load_catalog, load_profiles  # noqa: E402
from src.preferences import UserPreference  # noqa: E402

from .solver import CSPSolver, solve_crns  # noqa: E402


def _load(
    profile_id: str,
    min_days_off: int,
    *,
    catalog_path: str | None = None,
    degreeworks_file: str | None = None,
    major: str | None = None,
    college: str | None = None,
    target_credits: float = 15.0,
):
    catalog = load_catalog(catalog_path or None)
    dw_summary: dict | None = None

    if degreeworks_file:
        dw_path = Path(degreeworks_file)
        if not dw_path.is_file():
            raise SystemExit(f"DegreeWorks audit file not found: {degreeworks_file}")
        from data_pipeline.degreeworks import load_degreeworks_file

        ingested = load_degreeworks_file(
            dw_path,
            major=major,
            college=college,
            target_credits=target_credits,
            profile_id=profile_id or "live_student_anon",
            catalog=catalog,
        )
        pdict = ingested["profile"]
        profile = StudentProfile(
            profile_id=str(pdict["profile_id"]),
            label=str(pdict["label"]),
            major=str(pdict["major"]),
            cohort=int(pdict["cohort"]),
            completed_courses=list(pdict.get("completed_courses", [])),
            in_progress_courses=list(pdict.get("in_progress_courses", [])),
            credits_applied=float(pdict.get("credits_applied", 0.0)),
            credits_required=float(pdict.get("credits_required", 120.0)),
            max_credits=float(pdict.get("max_credits", 144.0)),
            requirement_slots=list(pdict.get("requirement_slots", [])),
            college=pdict.get("college"),
        )
        dw_summary = dict(ingested.get("summary") or {})
    else:
        profiles = load_profiles()
        if not profiles:
            raise SystemExit("no student profiles found in data/student_profiles.json")
        if profile_id:
            profile = next((p for p in profiles if p.profile_id == profile_id), None)
            if profile is None:
                known = ", ".join(p.profile_id for p in profiles)
                raise SystemExit(f"unknown profile {profile_id!r}; known: {known}")
        else:
            profile = profiles[0]

    slots = build_problem_slots(profile, catalog)
    pref = UserPreference(min_days_off=min_days_off)
    return profile, slots, pref, dw_summary


def _summary(result: dict, slots) -> dict:
    ev = result["eval"]
    return {
        "slots": len(slots),
        "selected": [c.course_code for c in result["selected"]],
        "crns": solve_crns(result["selected"]),
        "feasible": bool(ev.get("feasible")),
        "total_score": round(float(ev.get("total_score", 0.0)), 4),
        "pref_sat_pct": ev.get("pref_sat_pct"),
        "overlap_cells": ev.get("overlap_cells"),
        "duplicate_courses": ev.get("duplicate_courses"),
        "gap_hours": ev.get("total_gap_hours"),
        "free_weekdays": ev.get("free_weekdays"),
        "time_ms": round(float(result["time_ms"]), 2),
        "nodes_visited": result["nodes_visited"],
        "optimal": result["optimal"],
        "mode": result.get("mode"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Runtime CSP solver for CityU timetabling")
    parser.add_argument("--profile", default="", help="student profile id (default: first profile)")
    parser.add_argument("--catalog", default=None, help="path to CityU CRN catalog JSON (default: data/courses_with_crn.json)")
    parser.add_argument(
        "--degreeworks-file",
        default=None,
        help="path to a CityU DegreeWorks audit file (.html, .txt, or .json) to parse on the fly",
    )
    parser.add_argument(
        "--major",
        default=None,
        help="override student major code when using --degreeworks-file (e.g. CSC, AC, EE)",
    )
    parser.add_argument(
        "--college",
        default=None,
        help="override student college/school code when using --degreeworks-file (e.g. CC, CB, CENG)",
    )
    parser.add_argument(
        "--target-credits",
        type=float,
        default=15.0,
        help="target semester credits for DegreeWorks slot expansion (default: 15.0)",
    )
    parser.add_argument("--min-days-off", type=int, default=0, help="soft requirement: free weekdays (0-4)")
    parser.add_argument("--time-limit", type=float, default=2.0, help="search time limit in seconds")
    parser.add_argument("--max-nodes", type=int, default=200_000, help="search node budget")
    parser.add_argument("--compare-attention", action="store_true", help="also run the attention model and repair its output")
    parser.add_argument("--list-profiles", action="store_true", help="list available student profiles")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)

    if args.list_profiles:
        for profile in load_profiles():
            print(f"{profile.profile_id}\t{profile.label}")
        return 0

    profile, slots, pref, dw_summary = _load(
        args.profile,
        args.min_days_off,
        catalog_path=args.catalog,
        degreeworks_file=args.degreeworks_file,
        major=args.major,
        college=args.college,
        target_credits=args.target_credits,
    )
    solver = CSPSolver(time_limit_s=args.time_limit, max_nodes=args.max_nodes)
    result = solver.solve(slots, pref)
    payload = {"profile": profile.profile_id, "csp": _summary(result, slots)}
    if dw_summary is not None:
        payload["degreeworks_summary"] = dw_summary

    if args.compare_attention:
        from attention_scheduler.src.attention_model import load_trained_model, predict_schedule

        model = load_trained_model()
        attention = predict_schedule(model, slots, pref, mode="beam", beam_width=3, mask_hard_conflicts=True)
        repaired = solver.repair(slots, pref, list(attention.get("selected") or []))
        payload["attention"] = {
            "feasible": bool(attention["eval"].get("feasible")),
            "total_score": round(float(attention["eval"].get("total_score", 0.0)), 4),
            "time_ms": round(float(attention.get("time_ms", 0.0)), 2),
        }
        payload["repair"] = _summary(repaired, slots)
        payload["repair"]["conflicts_before"] = repaired.get("conflicts_before")
        payload["repair"]["repaired_slots"] = repaired.get("repaired_slots")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"profile      : {profile.profile_id}")
    if dw_summary is not None:
        print(
            f"degreeworks  : major={dw_summary.get('major')} college={dw_summary.get('college')} "
            f"completed={dw_summary.get('completed_courses_count')} "
            f"in_progress={dw_summary.get('in_progress_courses_count')} slots={dw_summary.get('generated_slots_count')}"
        )
    print(f"slots        : {payload['csp']['slots']}")
    print(f"selected     : {', '.join(payload['csp']['selected']) or '-'}")
    print(f"CRNs         : {', '.join(payload['csp']['crns']) or '-'}")
    print(f"feasible     : {payload['csp']['feasible']}")
    print(f"score        : {payload['csp']['total_score']}")
    print(f"time / nodes : {payload['csp']['time_ms']} ms / {payload['csp']['nodes_visited']}")
    if "attention" in payload:
        print("")
        print(f"attention    : feasible={payload['attention']['feasible']} score={payload['attention']['total_score']} ({payload['attention']['time_ms']} ms)")
        print(f"after repair : feasible={payload['repair']['feasible']} score={payload['repair']['total_score']} conflicts_before={payload['repair']['conflicts_before']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

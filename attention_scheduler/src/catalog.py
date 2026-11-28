"""CityU course catalog loading, eligibility checks, and section-combo builder."""

from __future__ import annotations

import html
import itertools
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

NUM_DAYS = 6  # 0=Mon, 1=Tue, 2=Wed, 3=Thu, 4=Fri, 5=Sat
NUM_SLOTS = 28  # 30-min slots: 09:00-23:00
SLOT_START_MIN = 540  # 09:00
SLOT_STEP_MIN = 30
DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat")

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG_PATH = _REPO_ROOT / "data" / "courses_with_crn.json"
DEFAULT_PROFILES_PATH = _REPO_ROOT / "data" / "student_profiles.json"

_COURSE_CODE_RE = re.compile(r"[A-Z]{2,5}[0-9]{4}[A-Z]?")
_TOKEN_RE = re.compile(r"\(|\)|[A-Za-z0-9_]+")
_EXCHANGE_PROGS = frozenset({"EXFB", "EXGB", "VSTB"})

_MAJOR_NAME_TO_CODE: dict[str, str] = {
    "COMPUTER SCIENCE": "CSC",
    "BSC COMPUTER SCIENCE": "CSC",
    "BSC IN COMPUTER SCIENCE": "CSC",
    "BACHELOR OF SCIENCE IN COMPUTER SCIENCE": "CSC",
    "BSCCS": "CSC",
    "BSCCC": "CSC",
    "DATA SCIENCE": "DSC",
    "DATA AND SYSTEMS ENGINEERING": "DSE",
    "COMPUTER AND DATA ENGINEERING": "CDE",
    "INFORMATION ENGINEERING": "INFE",
    "ELECTRICAL ENGINEERING": "EE",
    "ELECTRONIC AND ELECTRICAL ENGINEERING": "EE",
    "ELECTRONIC AND COMMUNICATION ENGINEERING": "ECE",
    "CYBERSECURITY": "CYBE",
    "INFORMATION SYSTEMS": "IS",
    "ACCOUNTANCY": "AC",
    "FINANCE": "FIN",
    "COMPUTATIONAL FINANCE": "CFIN",
    "MARKETING": "MKT",
    "MANAGEMENT": "MGT",
    "MANAGEMENT SCIENCES": "MS",
    "GLOBAL BUSINESS": "GBU",
    "BUSINESS ECONOMICS": "BE",
    "BUSINESS ANALYSIS": "BANL",
    "MATHEMATICS": "MA",
    "COMPUTING MATHEMATICS": "CM",
    "PHYSICS": "PHY",
    "CHEMISTRY": "CHEM",
    "BIOMEDICAL ENGINEERING": "BME",
    "BIOMEDICAL SCIENCES": "BMS",
    "BIOLOGICAL SCIENCES": "BMS",
    "MECHANICAL ENGINEERING": "MNE",
    "AEROSPACE ENGINEERING": "AE",
    "NUCLEAR AND RISK ENGINEERING": "NRE",
    "MATERIALS SCIENCE AND ENGINEERING": "MSE",
    "CIVIL ENGINEERING": "CVE",
    "ARCHITECTURAL ENGINEERING": "ARCE",
    "ARCHITECTURE": "ARCE",
    "CREATIVE MEDIA": "CM",
    "ENERGY SCIENCE AND ENGINEERING": "ESE",
    "ENVIRONMENTAL SCIENCE AND ENGINEERING": "EVE",
    "ENGLISH": "EN",
    "LINGUISTICS": "LT",
    "CHINESE HISTORY": "CHIS",
    "LAW": "LW",
    "LAWS": "LW",
    "BACHELOR OF LAWS": "LW",
    "VETERINARY MEDICINE": "VM",
    "PSYCHOLOGY": "PSY",
    "SOCIAL WORK": "SW",
    "SOCIOLOGY": "SOC",
    "PUBLIC POLICY AND POLITICS": "PPP",
}

_COLLEGE_NAME_TO_CODE: dict[str, str] = {
    "COLLEGE OF COMPUTING": "CC",
    "COLLEGE OF BUSINESS": "CB",
    "COLLEGE OF ENGINEERING": "CENG",
    "COLLEGE OF LIBERAL ARTS AND SOCIAL SCIENCES": "CLASS",
    "COLLEGE OF SCIENCE": "CSCI",
    "SCHOOL OF LAW": "SLW",
    "SCHOOL OF CREATIVE MEDIA": "SCM",
    "SCHOOL OF ENERGY AND ENVIRONMENT": "SEE",
    "JOCKEY CLUB COLLEGE OF VETERINARY MEDICINE AND LIFE SCIENCES": "JCC",
    "COLLEGE OF VETERINARY MEDICINE AND LIFE SCIENCES": "JCC",
    "VETERINARY MEDICINE AND LIFE SCIENCES": "JCC",
    "COLLEGE OF BIOMEDICINE": "CBM",
}

_COLLEGE_ALIAS_GROUPS: dict[str, frozenset[str]] = {
    "CENG": frozenset({"CENG", "EG"}),
    "EG": frozenset({"CENG", "EG"}),
    "CLASS": frozenset({"CLASS", "CH"}),
    "CH": frozenset({"CLASS", "CH"}),
    "CSCI": frozenset({"CSCI", "SI"}),
    "SI": frozenset({"CSCI", "SI"}),
    "SLW": frozenset({"SLW", "FL"}),
    "FL": frozenset({"SLW", "FL"}),
    "SCM": frozenset({"SCM", "SM"}),
    "SM": frozenset({"SCM", "SM"}),
    "SEE": frozenset({"SEE", "E2"}),
    "E2": frozenset({"SEE", "E2"}),
    "JCC": frozenset({"JCC", "VM"}),
    "VM": frozenset({"JCC", "VM"}),
}


def _norm_major_item(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw).strip().upper()
    return _MAJOR_NAME_TO_CODE.get(s, s)


def _norm_college_item(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw).strip().upper()
    return _COLLEGE_NAME_TO_CODE.get(s, s)


def _college_matches(student_college: str, restriction_items: set[str]) -> bool:
    norm_student = _norm_college_item(student_college)
    student_variants = _COLLEGE_ALIAS_GROUPS.get(norm_student, frozenset({norm_student}))
    for item in restriction_items:
        norm_item = _norm_college_item(item)
        item_variants = _COLLEGE_ALIAS_GROUPS.get(norm_item, frozenset({norm_item}))
        if student_variants & item_variants:
            return True
    return False


@dataclass
class SectionCombo:
    """A valid combination of linked sections for a single course."""

    combo_id: str
    course_code: str
    course_title: str
    credit: float
    sections: list[str]
    crns: list[str]
    grid: np.ndarray  # float32 (6, 28) binary 0.0 / 1.0
    buildings: list[str]
    meetings: list[dict[str, Any]]
    restrictions: list[str]
    registration_round: int = 1  # 1=Core/Major, 2=Major Electives, 3=GE/Free


@dataclass
class RequirementSlot:
    """One curriculum requirement slot with candidate course section combos."""

    slot_id: str
    name: str
    candidates: list[SectionCombo]
    required: bool = True


@dataclass
class StudentProfile:
    """Anonymized student degree audit and target semester requirement slots."""

    profile_id: str
    label: str
    major: str
    cohort: int
    completed_courses: list[str]
    in_progress_courses: list[str]
    credits_applied: float
    credits_required: float
    max_credits: float
    requirement_slots: list[dict[str, Any]] = field(default_factory=list)
    college: str | None = None


def _parse_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return default
    try:
        return float(s)
    except ValueError:
        m = re.search(r"[0-9]+(?:\.[0-9]+)?", s)
        return float(m.group(0)) if m else default


def _parse_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, int):
        return value
    s = str(value).strip()
    if not s:
        return default
    try:
        return int(float(s))
    except ValueError:
        return default


def _clean_html_text(text: str | None) -> str:
    if not text or not isinstance(text, str):
        return ""
    cleaned = text.replace("&nbsp;", " ").replace("&nbsp", " ")
    cleaned = html.unescape(cleaned).replace("\xa0", " ")
    return cleaned.strip()


def time_to_minutes(time_str: str) -> int:
    """Convert 'HH:MM' to minutes since midnight."""
    parts = time_str.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid time string: {time_str!r}")
    return int(parts[0]) * 60 + int(parts[1])


def _resolve_default_path(
    path: str | Path | None,
    default_path: Path,
    legacy_names: tuple[str, ...],
) -> Path:
    """Resolve CWD-independent data path with safe fallback to legacy relative paths."""
    if path is None:
        if default_path.exists():
            return default_path
        for rel in legacy_names:
            cand = Path(rel)
            if cand.exists():
                return cand
        return default_path

    p = Path(path)
    if p.exists():
        return p
    if str(path) in legacy_names and default_path.exists():
        return default_path
    return p


def load_catalog(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load CityU course catalog keyed by `full_code` (CWD-independent default)."""
    p = _resolve_default_path(
        path,
        DEFAULT_CATALOG_PATH,
        ("courses_with_crn.json", "data/courses_with_crn.json"),
    )
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict) and "courses" in raw:
        course_list = raw["courses"]
    elif isinstance(raw, list):
        course_list = raw
    elif isinstance(raw, dict):
        return {str(k).upper(): v for k, v in raw.items()}
    else:
        raise ValueError(f"Unsupported catalog JSON format in {p}")

    catalog: dict[str, dict[str, Any]] = {}
    for course in course_list:
        code = str(course["full_code"]).strip().upper()
        catalog[code] = course
    return catalog


def load_profiles(path: str | Path | None = None) -> list[StudentProfile]:
    """Load anonymized student profiles from JSON (CWD-independent default)."""
    p = _resolve_default_path(
        path,
        DEFAULT_PROFILES_PATH,
        ("data/student_profiles.json", "student_profiles.json"),
    )
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    items = raw["profiles"] if isinstance(raw, dict) and "profiles" in raw else raw
    profiles: list[StudentProfile] = []
    for item in items:
        profiles.append(
            StudentProfile(
                profile_id=str(item["profile_id"]),
                label=str(item["label"]),
                major=str(item["major"]),
                cohort=int(item["cohort"]),
                completed_courses=[str(c).upper() for c in item.get("completed_courses", [])],
                in_progress_courses=[str(c).upper() for c in item.get("in_progress_courses", [])],
                credits_applied=float(item.get("credits_applied", 0.0)),
                credits_required=float(item.get("credits_required", 120.0)),
                max_credits=float(item.get("max_credits", 144.0)),
                requirement_slots=list(item.get("requirement_slots", [])),
                college=(
                    str(item["college"]).strip().upper()
                    if item.get("college")
                    else None
                ),
            )
        )
    return profiles


def meetings_to_grid(meetings: list[dict[str, Any]]) -> np.ndarray:
    """Convert a list of meeting dicts into a binary float32 (6, 28) occupancy grid.

    Uses boolean-OR assignment so dual-room same-time meetings never double-count.
    """
    grid = np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)
    for m in meetings:
        day_raw = m.get("day_of_week")
        st = m.get("start_time")
        et = m.get("end_time")
        if day_raw is None or not st or not et:
            continue
        day_idx = int(day_raw) - 1
        if not (0 <= day_idx < NUM_DAYS):
            continue
        start_min = time_to_minutes(str(st))
        end_min = time_to_minutes(str(et))
        if end_min <= start_min:
            continue
        s_idx = max(0, (start_min - SLOT_START_MIN) // SLOT_STEP_MIN)
        e_idx = min(
            NUM_SLOTS,
            (end_min - SLOT_START_MIN + SLOT_STEP_MIN - 1) // SLOT_STEP_MIN,
        )
        if s_idx < e_idx:
            grid[day_idx, s_idx:e_idx] = 1.0
    return grid


def check_prerequisites(prereq_str: str, taken_courses: set[str]) -> bool:
    """Parse and evaluate CityU boolean prerequisite expressions (`and`, `or`, `()`)."""
    cleaned = _clean_html_text(prereq_str)
    if not cleaned or cleaned.lower() in {"nil", "none", "n/a", "-"}:
        return True

    tokens = _TOKEN_RE.findall(cleaned)
    if not tokens:
        return True

    taken = {str(c).strip().upper() for c in taken_courses}
    pos = 0
    n = len(tokens)

    def peek() -> str | None:
        return tokens[pos] if pos < n else None

    def consume() -> str:
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        return tok

    def parse_or() -> bool:
        val = parse_and()
        while (tok := peek()) is not None and tok.lower() == "or":
            consume()
            rhs = parse_and()
            val = val or rhs
        return val

    def parse_and() -> bool:
        val = parse_factor()
        while (tok := peek()) is not None and tok.lower() == "and":
            consume()
            rhs = parse_factor()
            val = val and rhs
        return val

    def parse_factor() -> bool:
        tok = peek()
        if tok is None:
            return True
        if tok == "(":
            consume()
            val = parse_or()
            if peek() == ")":
                consume()
            return val
        if tok == ")":
            return True
        consume()
        return tok.upper() in taken

    result = parse_or()
    while pos < n:
        if peek() == ")":
            consume()
            continue
        if peek() is not None and peek().lower() == "or":
            consume()
            result = result or parse_and()
        elif peek() is not None and peek().lower() == "and":
            consume()
            result = result and parse_factor()
        else:
            result = result and parse_or()
    return bool(result)


def check_exclusive(exclusive_str: str, taken_courses: set[str]) -> bool:
    """Return True iff NONE of the exclusive courses have already been taken."""
    cleaned = _clean_html_text(exclusive_str)
    if not cleaned or cleaned.lower() in {"nil", "none", "n/a", "-"}:
        return True
    taken = {str(c).strip().upper() for c in taken_courses}
    excl_codes = _COURSE_CODE_RE.findall(cleaned.upper())
    return not any(code in taken for code in excl_codes)


def check_restrictions(
    restrictions: list[str],
    major: str | None = None,
    minor: str | None = None,
    college: str | None = None,
) -> bool:
    """Check whether a student's major/minor/college satisfies section restrictions."""
    if not restrictions:
        return True

    major_u = _norm_major_item(major) if major else None
    minor_u = _norm_major_item(minor) if minor else None
    college_u = _norm_college_item(college) if college else None

    for raw_r in restrictions:
        r = _clean_html_text(raw_r)
        if not r:
            continue
        rl = r.lower()
        if "administrative use only" in rl:
            return False

        if ":" not in r:
            continue
        prefix, body = r.split(":", 1)
        prefix_l = prefix.strip().lower()
        items = {tok.strip().upper() for tok in body.split(",") if tok.strip()}
        if not items:
            continue

        if prefix_l == "only for major":
            norm_items = {_norm_major_item(it) for it in items}
            if major_u is not None and major_u not in norm_items:
                return False
        elif prefix_l == "not for major":
            norm_items = {_norm_major_item(it) for it in items}
            if major_u is not None and major_u in norm_items:
                return False
        elif prefix_l == "only for minor":
            norm_items = {_norm_major_item(it) for it in items}
            if minor_u is not None:
                if minor_u not in norm_items:
                    return False
            elif major_u is not None:
                return False
        elif prefix_l == "not for minor":
            norm_items = {_norm_major_item(it) for it in items}
            if minor_u is not None and minor_u in norm_items:
                return False
        elif prefix_l == "only for college":
            if college_u is not None and not _college_matches(college_u, items):
                return False
        elif prefix_l == "not for college":
            if college_u is not None and _college_matches(college_u, items):
                return False
        elif prefix_l == "only for programme":
            if major_u is not None:
                if items.issubset(_EXCHANGE_PROGS):
                    return False
                if major_u in {"CSC", "CSC1"}:
                    if not any(
                        p.startswith(
                            (
                                "BSCCC",
                                "BSCCS",
                                "BENGCC",
                                "DBSC",
                                "BACHELOR OF SCIENCE",
                                "BACHELOR OF ENGINEERING",
                            )
                        )
                        for p in items
                    ):
                        return False
    return True


def _section_component(sec_code: str) -> str:
    return sec_code[0].upper() if sec_code else "?"


def _section_group(sec_code: str) -> str:
    """Extract CityU linked section group key (`CA1`->'A', `C61`->'6', `C01`->'0')."""
    if len(sec_code) < 2:
        return "0"
    rest = sec_code[1:].upper()
    if rest[0].isalpha():
        return rest[0]
    if rest.isdigit():
        num = int(rest)
        if num >= 60:
            return rest[0]
        return "0"
    return rest[0]


def _make_combo(
    course: dict[str, Any],
    secs: list[dict[str, Any]],
    registration_round: int,
) -> SectionCombo | None:
    """Build a SectionCombo from component sections; returns None if self-conflicting."""
    course_code = str(course["full_code"]).strip().upper()
    course_title = str(course.get("title", "")).strip()

    sec_grids = [meetings_to_grid(s.get("meetings", [])) for s in secs]
    if len(sec_grids) > 1:
        summed = np.sum(sec_grids, axis=0)
        if np.any(summed > 1.0 + 1e-6):
            return None
        combined_grid = (summed > 0.0).astype(np.float32)
    else:
        combined_grid = sec_grids[0]

    if not np.any(combined_grid > 0.0):
        return None

    sec_names = [str(s["section"]).strip() for s in secs]
    crns = [str(s["crn"]).strip() for s in secs]

    credit_sum = sum(_parse_float(s.get("credit"), 0.0) for s in secs)
    if credit_sum <= 0.0:
        credit_sum = _parse_float(course.get("credit"), 3.0)

    meetings: list[dict[str, Any]] = []
    buildings_set: set[str] = set()
    restrictions: list[str] = []
    seen_restr: set[str] = set()

    for s in secs:
        for m in s.get("meetings", []):
            meetings.append(m)
            b = str(m.get("building", "")).strip()
            if b:
                buildings_set.add(b)
        for r in s.get("restrictions", []):
            if r not in seen_restr:
                seen_restr.add(r)
                restrictions.append(r)

    combo_id = f"{course_code}_{'_'.join(sec_names)}"
    return SectionCombo(
        combo_id=combo_id,
        course_code=course_code,
        course_title=course_title,
        credit=float(credit_sum),
        sections=sec_names,
        crns=crns,
        grid=combined_grid,
        buildings=sorted(buildings_set),
        meetings=meetings,
        restrictions=restrictions,
        registration_round=registration_round,
    )


def build_course_combos(
    course: dict[str, Any],
    major: str | None = None,
    max_combos: int = 16,
    registration_round: int = 1,
    college: str | None = None,
) -> list[SectionCombo]:
    """Build valid multi-component CityU section combinations for a course."""
    raw_sections = course.get("sections", [])
    valid_secs: list[dict[str, Any]] = []
    for s in raw_sections:
        if not s.get("meetings"):
            continue
        if not np.any(meetings_to_grid(s["meetings"]) > 0.0):
            continue
        if major is not None or college is not None:
            if not check_restrictions(
                s.get("restrictions", []), major=major, minor=None, college=college
            ):
                continue
        valid_secs.append(s)

    if not valid_secs:
        return []

    by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in valid_secs:
        comp = _section_component(str(s.get("section", "")))
        by_comp[comp].append(s)

    comp_priority = {"C": 0, "S": 1, "D": 2, "F": 3, "L": 4, "T": 5}
    comps = sorted(by_comp.keys(), key=lambda c: (comp_priority.get(c, 9), c))

    combos: list[SectionCombo] = []
    if len(comps) == 1:
        for s in by_comp[comps[0]]:
            c_obj = _make_combo(course, [s], registration_round)
            if c_obj is not None:
                combos.append(c_obj)
    else:
        primary_comp = comps[0]
        other_comps = comps[1:]
        for p_sec in by_comp[primary_comp]:
            p_grp = _section_group(str(p_sec["section"]))
            p_restr = frozenset(p_sec.get("restrictions", []))

            matched_lists: list[list[dict[str, Any]]] = []
            possible = True
            for oc in other_comps:
                oc_secs = by_comp[oc]
                same_grp = [
                    x for x in oc_secs if _section_group(str(x["section"])) == p_grp
                ]
                if same_grp:
                    matched_lists.append(same_grp)
                    continue
                same_restr = [
                    x
                    for x in oc_secs
                    if frozenset(x.get("restrictions", [])) == p_restr
                ]
                if same_restr:
                    matched_lists.append(same_restr)
                    continue
                unrestricted = [x for x in oc_secs if not x.get("restrictions")]
                if unrestricted:
                    matched_lists.append(unrestricted)
                elif oc_secs:
                    matched_lists.append(oc_secs)
                else:
                    possible = False
                    break

            if not possible:
                continue

            for other_tuple in itertools.product(*matched_lists):
                sec_list = [p_sec, *other_tuple]
                c_obj = _make_combo(course, sec_list, registration_round)
                if c_obj is not None:
                    combos.append(c_obj)

    if len(combos) > max_combos:
        seen_grids: set[bytes] = set()
        deduped: list[SectionCombo] = []
        for cb in combos:
            key = cb.grid.tobytes()
            if key not in seen_grids:
                seen_grids.add(key)
                deduped.append(cb)
        combos = deduped
        if len(combos) > max_combos:
            indices = np.linspace(0, len(combos) - 1, max_combos, dtype=int)
            combos = [combos[int(i)] for i in indices]

    return combos


def build_problem_slots(
    profile: StudentProfile,
    catalog: dict[str, dict[str, Any]],
    max_combos_per_course: int = 8,
) -> list[RequirementSlot]:
    """Build eligible RequirementSlots for a StudentProfile against the catalog."""
    taken = {c.upper() for c in profile.completed_courses} | {
        c.upper() for c in profile.in_progress_courses
    }
    slots: list[RequirementSlot] = []

    for slot_cfg in profile.requirement_slots:
        slot_id = str(slot_cfg["slot_id"])
        name = str(slot_cfg["name"])
        required = bool(slot_cfg.get("required", True))
        course_list = [str(c).strip().upper() for c in slot_cfg.get("courses", [])]
        default_round = 1 if len(course_list) == 1 else 2
        reg_round = int(slot_cfg.get("registration_round", default_round))

        candidates: list[SectionCombo] = []
        for code in course_list:
            if code in taken:
                continue
            course = catalog.get(code)
            if course is None:
                continue
            if not check_prerequisites(course.get("prerequisites", ""), taken):
                continue
            if not check_exclusive(course.get("exclusive_courses", ""), taken):
                continue
            combos = build_course_combos(
                course,
                major=profile.major,
                max_combos=max_combos_per_course,
                registration_round=reg_round,
                college=getattr(profile, "college", None),
            )
            candidates.extend(combos)

        if candidates:
            slots.append(
                RequirementSlot(
                    slot_id=slot_id,
                    name=name,
                    candidates=candidates,
                    required=required,
                )
            )
    return slots

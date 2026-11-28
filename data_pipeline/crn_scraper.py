"""CityU Master Class Schedule (CRN) scraper, offline HTML parser, and validator.

Stdlib-only implementation (`html.parser`, `urllib.request`, `re`, `json`) so it runs
in any Python 3.12+ environment with zero mandatory third-party dependencies.

Supports BOTH CityU Banweb schedule endpoints:
  1. **Public zero-login Banner Dynamic Schedule (`bwckschd`)** [default live source]:
     - Term page:    `bwckschd.p_disp_dyn_sched`
     - Class search: `bwckschd.p_get_crse_unsec` (HTTP 200, no login/cookie needed)
     - Detail page:  `bwckschd.p_disp_detail_sched?term_in=<term>&crn_in=<CRN>`
  2. **Legacy AIMS Master Class Schedule (`hwscrssh_cityu`)** [`--source hwscrssh`]:
     - Overview:     `hwscrssh_cityu.P_GetCrse`
     - Detail page:  `hwscrssh_cityu.P_DispOneSection` / `P_DispCrse`

Offline HTML parsers (`parse_overview_html`, `parse_detail_html`,
`build_catalog_from_html`, `parse_html_directory`) auto-detect both formats and
always emit the canonical `data/courses_with_crn.json` schema consumed by
`attention_scheduler/src/catalog.py` and `csp_solver/`.
"""

from __future__ import annotations

import argparse
import html as html_lib
import http.cookiejar
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TERM = "202702"
DEFAULT_SOURCE = "bwckschd"
DEFAULT_CATALOG_PATH = _REPO_ROOT / "data" / "courses_with_crn.json"
DEFAULT_CACHE_ROOT = _REPO_ROOT / "data" / "cache"

BASE_URL = "https://banweb.cityu.edu.hk/pls/PROD/"

# Public zero-login Banner Dynamic Schedule endpoints
BWCKSCHD_TERM_URL = urllib.parse.urljoin(BASE_URL, "bwckschd.p_disp_dyn_sched")
BWCKGENS_TERM_PROC_URL = urllib.parse.urljoin(BASE_URL, "bwckgens.p_proc_term_date")
BWCKSCHD_SEARCH_URL = urllib.parse.urljoin(BASE_URL, "bwckschd.p_get_crse_unsec")
BWCKSCHD_DETAIL_URL = urllib.parse.urljoin(BASE_URL, "bwckschd.p_disp_detail_sched")

# Legacy AIMS Master Class Schedule endpoints (requires Banweb session cookie)
GET_CRSE_URL = urllib.parse.urljoin(BASE_URL, "hwscrssh_cityu.P_GetCrse")
DISP_ONE_SECTION_URL = urllib.parse.urljoin(BASE_URL, "hwscrssh_cityu.P_DispOneSection")
COOKIE_ENV_VAR = "CITYU_BANWEB_COOKIE"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

DAY_MAP: dict[str, int] = {
    "M": 1,
    "T": 2,
    "W": 3,
    "R": 4,
    "F": 5,
    "S": 6,
    "U": 7,
}

FALLBACK_SUBJECTS: list[str] = [
    "AC", "ADSE", "AIS", "AR", "BCH", "BIO", "BIOS", "BME", "BMS", "CA",
    "CAH", "CB", "CENG", "CHEM", "CHIN", "CLA", "CLASS", "CLAW", "COB",
    "COM", "CS", "CSCI", "DSC", "EC", "EE", "EF", "ELC", "EN", "FB", "FS",
    "GE", "IS", "JC", "JCC", "LC", "LT", "LW", "MA", "MBE", "ME", "MG",
    "MGT", "MK", "MKT", "MNE", "MS", "MSE", "NE", "NS", "PED", "PH", "PHY",
    "PIA", "POL", "SA", "SDSC", "SEE", "SEEM", "SM", "SS", "SYE", "VCS",
    "VM",
]

# Canonical CityU full-name -> Banweb short-code maps (aligned with degreeworks.py & catalog.py)
_CITYU_MAJOR_NAME_TO_CODE: dict[str, str] = {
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

_CITYU_COLLEGE_NAME_TO_CODE: dict[str, str] = {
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

REQUIRED_TOP_LEVEL_KEYS = ("term", "semester", "total_courses", "courses")
REQUIRED_COURSE_KEYS = (
    "category",
    "offering_academic_unit",
    "subject",
    "course_code",
    "full_code",
    "title",
    "credit",
    "web_enabled",
    "level",
    "avail",
    "avail_raw",
    "cap",
    "waitlist_avail",
    "medium_of_instruction",
    "section_detail_url",
    "prerequisites",
    "exclusive_courses",
    "sections",
)
REQUIRED_SECTION_KEYS = (
    "crn",
    "section",
    "credit",
    "campus",
    "web_enabled",
    "level",
    "avail",
    "cap",
    "waitlist_avail",
    "date_range",
    "instructor",
    "medium",
    "meetings",
    "restrictions",
)
REQUIRED_MEETING_KEYS = (
    "date_range",
    "day_code",
    "day_of_week",
    "start_time",
    "end_time",
    "building",
    "room",
    "instructor",
)

_SUBJ_RE = re.compile(r"^[A-Z]{2,5}$")
_CRSE_NUM_RE = re.compile(r"^\d{4}[A-Z]?$")
_FULL_CODE_RE = re.compile(r"\b([A-Z]{2,5})\s*(\d{4}[A-Z]?)\b")
_CRN_RE = re.compile(r"^\d{5}$")
_TIME_RANGE_24_RE = re.compile(r"(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})")
_TIME_RANGE_12_RE = re.compile(
    r"(\d{1,2}):(\d{2})\s*([ap]\.?m\.?)\s*-\s*(\d{1,2}):(\d{2})\s*([ap]\.?m\.?)",
    re.IGNORECASE,
)
_HHMM_RE = re.compile(r"^\d{2}:\d{2}$")
_DATE_RANGE_RE = re.compile(r"\d{1,2}/\d{1,2}/\d{2,4}\s*-\s*\d{1,2}/\d{1,2}/\d{2,4}")
_BANNER_DATE_RE = re.compile(
    r"([A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})\s*-\s*([A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})"
)
_BANNER_TITLE_RE = re.compile(
    r"^(.*?)\s+-\s+(\d{5})\s+-\s+([A-Z]{2,5})\s+(\d{4}[A-Z]?)\s+-\s+([A-Za-z0-9]+)\s*$"
)
_RESTRICTION_HINT_RE = re.compile(
    r"\b(?:only\s+for|not\s+for|administrative|remark|major|minor|college|programme|cohort|student)\b",
    re.IGNORECASE,
)
_FULL_STR_RE = re.compile(r"^ful\s*l$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Text, Term, Time, and Value Helpers
# ---------------------------------------------------------------------------


def term_to_semester_label(term: str) -> str:
    """Convert a CityU Banweb term code (e.g. '202702') into a semester label."""
    t = str(term).strip()
    if len(t) == 6 and t.isdigit():
        year = int(t[:4])
        month = t[4:]
        if month == "09":
            return f"Semester A {year}/{str(year + 1)[-2:]}"
        if month == "02":
            return f"Semester B {year - 1}/{str(year)[-2:]}"
        if month == "06":
            return f"Summer Term {year - 1}/{str(year)[-2:]}"
    return f"Term {t}" if t else "Unknown Term"


def _clean_text(text: str, preserve_newlines: bool = False) -> str:
    """Clean HTML entities (including Banweb's malformed '&nbsp') and whitespace."""
    if not text:
        return ""
    cleaned = text.replace("&nbsp;", " ").replace("&nbsp", " ")
    cleaned = html_lib.unescape(cleaned).replace("\xa0", " ")
    if preserve_newlines:
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
        return "\n".join(ln for ln in lines if ln)
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    s = _clean_text(str(value))
    if not s:
        return default
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    return default


def _parse_credit_number(value: Any, default: int | float = 3) -> int | float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        fval = float(value)
        return int(fval) if fval.is_integer() else fval
    s = _clean_text(str(value))
    if not s:
        return default
    m = re.search(r"\d+(?:\.\d+)?", s)
    if not m:
        return default
    fval = float(m.group(0))
    return int(fval) if fval.is_integer() else fval


def _format_credit_str(value: Any, default: str = "3") -> str:
    num = _parse_credit_number(value, default=-1)
    if num == -1:
        return default
    if isinstance(num, int):
        return str(num)
    return f"{num:g}"


def _normalize_yn(value: Any) -> str:
    s = _clean_text(str(value)).upper()
    if s.startswith("Y"):
        return "Y"
    if re.match(r"^:\s*[1-9]\d*$", s):
        return "Y"
    return "N"


def _normalize_level(raw: str) -> str:
    s = _clean_text(raw)
    if not s:
        return "B"
    low = s.lower()
    if len(s) == 1 and s.isalpha():
        return s.upper()
    if "bachelor" in low or "undergraduate" in low:
        return "B"
    if "postgraduate" in low or "master" in low or "doctor" in low or "phd" in low:
        return "P"
    if "associate" in low:
        return "A"
    return s


def _normalize_date_range(raw: str) -> str:
    s = _clean_text(raw)
    if not s:
        return ""
    m = _BANNER_DATE_RE.search(s)
    if m:
        for fmt in ("%b %d, %Y", "%B %d, %Y"):
            try:
                d1 = datetime.strptime(m.group(1), fmt)
                d2 = datetime.strptime(m.group(2), fmt)
                return f"{d1.strftime('%d/%m/%Y')} - {d2.strftime('%d/%m/%Y')}"
            except ValueError:
                continue
    return s


def _split_banner_where(where_str: str) -> tuple[str, str]:
    """Split Banner `Where` string (e.g. 'YEUNG LT-1', 'LI 3601') into (building, room)."""
    s = _clean_text(where_str)
    if not s or s.upper() == "TBA":
        return ("", "")
    parts = s.split()
    if len(parts) == 1:
        return (parts[0], "")
    # Last token is room (e.g. '3601', 'LT-1', 'G4701', 'B5-207')
    return (" ".join(parts[:-1]), parts[-1])


def _clean_instructor(raw: str) -> str:
    s = _clean_text(raw)
    if not s:
        return ""
    # Strip Banner primary/secondary markers like "(P)" or "(S)"
    s = re.sub(r"\s*\([PS]\)", "", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return s.strip(" ,")


def _clean_prereq_or_excl(raw: str) -> str:
    cleaned = _clean_text(raw)
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low in {"nil", "none", "n/a", "-", "nil."}:
        return ""
    if low.startswith(("exclusive course", "crn", "equivalent course", "section")):
        return ""
    return cleaned


def _normalize_banner_prereq_expr(raw: str) -> str:
    """Normalize verbose Banner prerequisite text into `catalog.py`-compatible boolean expr.

    Example:
        '( Undergraduate level CS 2310 Minimum Grade of D or Undergraduate level CS 2311 Minimum Grade of D )'
        -> '(CS2310 or CS2311)'
    """
    cleaned = _clean_prereq_or_excl(raw)
    if not cleaned:
        return ""

    # Join spaced course codes: 'CS 2310' -> 'CS2310'
    text = re.sub(r"\b([A-Z]{2,5})\s+(\d{4}[A-Z]?)\b", r"\1\2", cleaned)

    # If it doesn't look like verbose Banner phrasing, keep the cleaned string as-is
    if not re.search(
        r"\b(?:minimum\s+grade|undergraduate\s+level|postgraduate\s+level|bachelor'?s?\s+degree\s+level|course\s+or\s+test)\b",
        text,
        re.IGNORECASE,
    ):
        return text

    # Extract only course codes, 'and', 'or', '(', ')'
    tokens = re.findall(r"\(|\)|[A-Z]{2,5}\d{4}[A-Z]?|\band\b|\bor\b", text, flags=re.IGNORECASE)
    if not tokens:
        return ""

    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in ("and", "or"):
            if not out or out[-1] in ("(", "and", "or"):
                continue
            out.append(low)
        elif tok == ")":
            while out and out[-1] in ("and", "or"):
                out.pop()
            if out and out[-1] == "(":
                out.pop()
                continue
            out.append(")")
        else:
            out.append(tok.upper() if tok != "(" else "(")

    while out and out[-1] in ("and", "or", "("):
        out.pop()

    expr = " ".join(out)
    expr = re.sub(r"\(\s+", "(", expr)
    expr = re.sub(r"\s+\)", ")", expr)
    return expr.strip()


def _normalize_restriction_entity_value(entity: str, raw_val: str) -> str:
    """Normalize a Banner restriction value (e.g. 'Accountancy' -> 'AC', 'College of Business' -> 'CB')."""
    txt = _clean_text(raw_val)
    if not txt:
        return ""
    code_m = re.search(r"\(([A-Z0-9]{2,10})\)\s*$", txt)
    if code_m:
        cand = code_m.group(1).upper()
        if entity == "Major":
            return _CITYU_MAJOR_NAME_TO_CODE.get(cand, cand)
        if entity == "College":
            return _CITYU_COLLEGE_NAME_TO_CODE.get(cand, cand)
        return cand

    upper = txt.upper()
    if entity == "Major":
        if upper in _CITYU_MAJOR_NAME_TO_CODE:
            return _CITYU_MAJOR_NAME_TO_CODE[upper]
        if re.fullmatch(r"[A-Z]{2,5}\d?", upper) or re.fullmatch(r"[A-Z]\d{3}", upper):
            return upper
    elif entity == "College":
        if upper in _CITYU_COLLEGE_NAME_TO_CODE:
            return _CITYU_COLLEGE_NAME_TO_CODE[upper]
        if re.fullmatch(r"[A-Z]{2,5}\d?", upper) or re.fullmatch(r"[A-Z]\d", upper):
            return upper
    return txt


_BANNER_RESTRICTION_HEADER_RE = re.compile(
    r"^(Must|May\s+not)\s+be\s+enrolled\s+in\s+one\s+of\s+the\s+following\s+"
    r"(Majors?|Minors?|Colleges?|Programmes?|Programs?|Levels?|Campuses?|Classifications?|Degrees?|Fields\s+of\s+Study)\s*:?\s*(.*)$",
    re.IGNORECASE,
)
_BANNER_SKIP_ENTITIES = frozenset({"level", "levels", "campus", "campuses"})


def _normalize_banner_restrictions(lines: list[str]) -> list[str]:
    """Convert Banner verbose restriction blocks into `catalog.check_restrictions` format.

    Skips Level and Campus boilerplate blocks (already captured on section `level`/`campus`)
    and normalizes full CityU Major/College names to canonical codes while preserving
    unmapped names cleanly.
    """
    results: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        item = _clean_text(item)
        if item and item not in seen:
            seen.add(item)
            results.append(item)

    i = 0
    while i < len(lines):
        line = _clean_text(lines[i])
        if not line:
            i += 1
            continue

        # Already in hwscrssh format ("only for Major: ...", "not for College: ...", etc.)
        hm = re.match(
            r"^(only|not)\s+for\s+(major|minor|college|programme)\s*:\s*(.*)$",
            line,
            re.IGNORECASE,
        )
        if hm:
            polarity = f"{hm.group(1).lower()} for"
            entity = hm.group(2).capitalize()
            norm_vals = [
                _normalize_restriction_entity_value(entity, v)
                for v in hm.group(3).split(",")
                if v.strip()
            ]
            norm_vals = [v for v in dict.fromkeys(norm_vals) if v]
            if norm_vals:
                _add(f"{polarity} {entity}: {', '.join(norm_vals)}")
            i += 1
            continue

        # Verbose Banner pattern: "Must be enrolled in one of the following Majors:"
        m = _BANNER_RESTRICTION_HEADER_RE.match(line)
        if m:
            polarity = "only for" if m.group(1).lower() == "must" else "not for"
            entity_raw = m.group(2).lower()
            inline_val = m.group(3).strip()

            # Collect following value lines until next header
            vals: list[str] = []
            if inline_val:
                vals.extend(v.strip() for v in inline_val.split(",") if v.strip())

            j = i + 1
            while j < len(lines):
                nxt = _clean_text(lines[j])
                if not nxt:
                    j += 1
                    continue
                if re.match(
                    r"^(?:Must|May\s+not)\s+be\s+enrolled|"
                    r"^(?:only|not)\s+for\s+|"
                    r"^(?:Prerequisites?|Mutual\s+Exclusion|Exclusive\s+Course|Corequisites?|Levels?)\s*:",
                    nxt,
                    re.IGNORECASE,
                ):
                    break
                vals.append(nxt)
                j += 1

            # Skip Level & Campus boilerplate (captured on section['level'] / section['campus'])
            if entity_raw in _BANNER_SKIP_ENTITIES:
                i = j
                continue

            if entity_raw.startswith("major") or entity_raw.startswith("field"):
                entity = "Major"
            elif entity_raw.startswith("minor"):
                entity = "Minor"
            elif entity_raw.startswith("college"):
                entity = "College"
            elif entity_raw.startswith(("program", "degree")):
                entity = "Programme"
            else:
                entity = m.group(2).rstrip("sS").capitalize()

            norm_vals = [
                _normalize_restriction_entity_value(entity, v) for v in vals
            ]
            norm_vals = [v for v in dict.fromkeys(norm_vals) if v]

            if norm_vals:
                _add(f"{polarity} {entity}: {', '.join(norm_vals)}")
            i = j
            continue

        _add(line)
        i += 1

    return results


def _to_24h(hour: int, minute: int, meridiem: str) -> tuple[int, int]:
    mer = meridiem.lower().replace(".", "")
    if mer == "pm" and hour != 12:
        hour += 12
    elif mer == "am" and hour == 12:
        hour = 0
    return hour, minute


def parse_time_range(time_str: str) -> dict[str, Any] | None:
    """Parse 24-hour ('09:00 - 11:50') or 12-hour ('9:00 am - 11:50 am') time ranges."""
    if not time_str:
        return None

    m12 = _TIME_RANGE_12_RE.search(time_str)
    if m12:
        sh, sm = _to_24h(int(m12.group(1)), int(m12.group(2)), m12.group(3))
        eh, em = _to_24h(int(m12.group(4)), int(m12.group(5)), m12.group(6))
    else:
        m24 = _TIME_RANGE_24_RE.search(time_str)
        if not m24:
            return None
        sh, sm, eh, em = map(int, m24.groups())

    if not (0 <= sh <= 23 and 0 <= sm <= 59 and 0 <= eh <= 23 and 0 <= em <= 59):
        return None
    return {
        "start_time": f"{sh:02d}:{sm:02d}",
        "end_time": f"{eh:02d}:{em:02d}",
        "start_min": sh * 60 + sm,
        "end_min": eh * 60 + em,
    }


# ---------------------------------------------------------------------------
# Stdlib HTML Table & Document Parser
# ---------------------------------------------------------------------------


@dataclass
class _HtmlCell:
    tag: str
    text_parts: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    attrs: dict[str, str] = field(default_factory=dict)
    nested_tables: list[_HtmlTable] = field(default_factory=list)

    @property
    def css_class(self) -> str:
        return self.attrs.get("class", "").strip().lower()

    def text(self, preserve_newlines: bool = False) -> str:
        return _clean_text("".join(self.text_parts), preserve_newlines=preserve_newlines)


@dataclass
class _HtmlTable:
    rows: list[list[_HtmlCell]] = field(default_factory=list)
    heading_before: str = ""
    caption: str = ""
    attrs: dict[str, str] = field(default_factory=dict)
    _current_row: list[_HtmlCell] | None = field(default=None, repr=False)
    _current_cell: _HtmlCell | None = field(default=None, repr=False)

    @property
    def css_class(self) -> str:
        return self.attrs.get("class", "").strip().lower()

    def close_cell(self) -> None:
        if self._current_cell is not None:
            if self._current_row is None:
                self._current_row = []
                self.rows.append(self._current_row)
            self._current_row.append(self._current_cell)
            self._current_cell = None

    def close_row(self) -> None:
        self.close_cell()
        self._current_row = None

    def start_row(self) -> None:
        self.close_row()
        self._current_row = []
        self.rows.append(self._current_row)

    def start_cell(self, tag: str, attrs: dict[str, str]) -> None:
        self.close_cell()
        if self._current_row is None:
            self.start_row()
        self._current_cell = _HtmlCell(tag=tag, attrs=attrs)


class _BanwebHtmlParser(HTMLParser):
    """Tolerant HTML table + text extractor for Oracle Banweb & Banner pages.

    Handles unclosed `<td>`/`<tr>` tags, nested `<table>` elements (recording
    each nested table directly on its parent cell), uppercase tags, `<br>` line
    breaks, `<span class="fieldlabeltext">`, `<caption>`, and anchor `href`s.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[_HtmlTable] = []
        self.plain_text_parts: list[str] = []
        self.headings: list[str] = []
        self._table_stack: list[_HtmlTable] = []
        self._skip_depth: int = 0
        self._heading_tag: str | None = None
        self._heading_parts: list[str] = []
        self._last_heading: str = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_dict = {k.lower(): (v or "") for k, v in attrs}

        if tag in ("script", "style"):
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if tag in ("h1", "h2", "h3", "h4", "caption"):
            self._heading_tag = tag
            self._heading_parts = []

        if tag == "table":
            tbl = _HtmlTable(heading_before=self._last_heading, attrs=attr_dict)
            if self._table_stack and self._table_stack[-1]._current_cell is not None:
                self._table_stack[-1]._current_cell.nested_tables.append(tbl)
            self._table_stack.append(tbl)
            self.tables.append(tbl)
            return

        if tag == "tr":
            self.plain_text_parts.append("\n")
            if self._table_stack:
                self._table_stack[-1].start_row()
            return

        if tag in ("td", "th"):
            if self._table_stack:
                self._table_stack[-1].start_cell(tag, attr_dict)
            self.plain_text_parts.append(" ")
            return

        if tag == "a":
            href = attr_dict.get("href", "").strip()
            if href and self._table_stack and self._table_stack[-1]._current_cell is not None:
                self._table_stack[-1]._current_cell.links.append(href)
            return

        if tag == "span" and "fieldlabeltext" in attr_dict.get("class", "").lower():
            # Mark Banner field labels with a newline before them for clean section splitting
            self.plain_text_parts.append("\n")
            if self._table_stack and self._table_stack[-1]._current_cell is not None:
                self._table_stack[-1]._current_cell.text_parts.append("\n")
            return

        if tag in ("br", "p", "div", "li"):
            self.plain_text_parts.append("\n")
            if self._table_stack and self._table_stack[-1]._current_cell is not None:
                self._table_stack[-1]._current_cell.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("script", "style"):
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return

        if self._heading_tag and tag == self._heading_tag:
            heading_txt = _clean_text("".join(self._heading_parts))
            if heading_txt:
                self.headings.append(heading_txt)
                self._last_heading = heading_txt
                if tag == "caption" and self._table_stack:
                    self._table_stack[-1].caption = heading_txt
            self._heading_tag = None
            self._heading_parts = []

        if tag in ("td", "th"):
            if self._table_stack:
                self._table_stack[-1].close_cell()
            return

        if tag == "tr":
            self.plain_text_parts.append("\n")
            if self._table_stack:
                self._table_stack[-1].close_row()
            return

        if tag == "table":
            if self._table_stack:
                tbl = self._table_stack.pop()
                tbl.close_row()
            return

        if tag in ("p", "div"):
            self.plain_text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or not data:
            return
        self.plain_text_parts.append(data)
        if self._heading_tag is not None:
            self._heading_parts.append(data)
        if self._table_stack and self._table_stack[-1]._current_cell is not None:
            self._table_stack[-1]._current_cell.text_parts.append(data)

    def finalize(self) -> None:
        while self._table_stack:
            tbl = self._table_stack.pop()
            tbl.close_row()

    @property
    def plain_text(self) -> str:
        return _clean_text("".join(self.plain_text_parts), preserve_newlines=True)


def _parse_html_doc(html_text: str) -> _BanwebHtmlParser:
    parser = _BanwebHtmlParser()
    parser.feed(html_text or "")
    parser.close()
    parser.finalize()
    return parser


# ---------------------------------------------------------------------------
# Meeting Entry Builder (Shared by both bwckschd and hwscrssh)
# ---------------------------------------------------------------------------


def _build_meeting_entries(
    date_range: str,
    day_raw: str,
    time_str: str,
    building: str,
    room: str,
    instructor: str,
) -> list[dict[str, Any]]:
    time_clean = _clean_text(time_str)
    day_clean = _clean_text(day_raw).upper()
    norm_date = _normalize_date_range(date_range)
    clean_instr = _clean_instructor(instructor)

    time_info = parse_time_range(time_clean)
    if time_info is not None:
        days = [ch for ch in day_clean if ch in DAY_MAP]
        if not days:
            return [
                {
                    "date_range": norm_date,
                    "day_code": day_clean or "TBA",
                    "day_of_week": 0,
                    "start_time": time_info["start_time"],
                    "end_time": time_info["end_time"],
                    "building": building,
                    "room": room,
                    "instructor": clean_instr,
                }
            ]
        return [
            {
                "date_range": norm_date,
                "day_code": d,
                "day_of_week": DAY_MAP[d],
                "start_time": time_info["start_time"],
                "end_time": time_info["end_time"],
                "building": building,
                "room": room,
                "instructor": clean_instr,
            }
            for d in days
        ]

    if time_clean.upper() == "TBA" or (day_clean == "TBA" and not time_clean):
        return [
            {
                "date_range": norm_date,
                "day_code": day_clean or "TBA",
                "day_of_week": 0,
                "start_time": "TBA",
                "end_time": "TBA",
                "building": building,
                "room": room,
                "instructor": clean_instr,
            }
        ]

    return []


# ---------------------------------------------------------------------------
# Format Auto-Detection (bwckschd vs hwscrssh)
# ---------------------------------------------------------------------------


def _is_bwckschd_overview_html(html: str, doc: _BanwebHtmlParser) -> bool:
    low = html.lower()
    if "bwckschd.p_disp_detail_sched" in low or "scheduled meeting times" in low:
        return True
    for tbl in doc.tables:
        if "datadisplaytable" in tbl.css_class:
            for row in tbl.rows:
                if row and "ddtitle" in row[0].css_class and _BANNER_TITLE_RE.match(row[0].text()):
                    return True
    return False


def _is_bwckschd_detail_html(html: str, doc: _BanwebHtmlParser) -> bool:
    low = html.lower()
    if "detailed class information" in low or "registration availability" in low:
        return True
    for tbl in doc.tables:
        if "datadisplaytable" in tbl.css_class:
            for row in tbl.rows[:3]:
                if row and row[0].css_class in ("ddlabel", "ddtitle") and _BANNER_TITLE_RE.match(row[0].text()):
                    return True
    return False


# ---------------------------------------------------------------------------
# Public Banner Dynamic Schedule Parser (`bwckschd`)
# ---------------------------------------------------------------------------


def _build_bwckschd_detail_url(term: str, crn: str) -> str:
    return (
        f"{BWCKSCHD_DETAIL_URL}"
        f"?term_in={urllib.parse.quote(str(term))}"
        f"&crn_in={urllib.parse.quote(str(crn))}"
    )


def _parse_bwckschd_meeting_table(
    tbl: _HtmlTable,
    default_date_range: str = "",
) -> tuple[list[dict[str, Any]], str, str]:
    """Parse nested `Scheduled Meeting Times` table from `bwckschd.p_get_crse_unsec`.

    Returns `(meetings, first_date_range, primary_instructor)`.
    """
    meetings: list[dict[str, Any]] = []
    first_date = default_date_range
    first_instr = ""

    # Standard columns: Type(0), Time(1), Days(2), Where(3), Date Range(4), Schedule Type(5), Instructors(6)
    col_idx = {
        "type": 0,
        "time": 1,
        "days": 2,
        "where": 3,
        "date_range": 4,
        "schedule_type": 5,
        "instructors": 6,
    }
    start_row = 0
    if tbl.rows:
        hdr = [c.text().lower() for c in tbl.rows[0]]
        if any("time" in h for h in hdr) and any("day" in h for h in hdr):
            start_row = 1
            for idx, h in enumerate(hdr):
                if h == "type":
                    col_idx["type"] = idx
                elif "time" in h:
                    col_idx["time"] = idx
                elif "day" in h:
                    col_idx["days"] = idx
                elif "where" in h or "location" in h:
                    col_idx["where"] = idx
                elif "date" in h:
                    col_idx["date_range"] = idx
                elif "schedule" in h:
                    col_idx["schedule_type"] = idx
                elif "instruct" in h:
                    col_idx["instructors"] = idx

    for row in tbl.rows[start_row:]:
        texts = [c.text() for c in row]
        if not texts or all(not t for t in texts):
            continue

        def _g(key: str) -> str:
            i = col_idx[key]
            return texts[i] if i < len(texts) else ""

        time_str = _g("time")
        days_str = _g("days")
        where_str = _g("where")
        date_str = _normalize_date_range(_g("date_range")) or default_date_range
        instr_str = _clean_instructor(_g("instructors"))

        if date_str and not first_date:
            first_date = date_str
        if instr_str and not first_instr:
            first_instr = instr_str

        building, room = _split_banner_where(where_str)
        mtgs = _build_meeting_entries(
            date_range=date_str,
            day_raw=days_str,
            time_str=time_str,
            building=building,
            room=room,
            instructor=instr_str,
        )
        meetings.extend(mtgs)

    return meetings, first_date, first_instr


def _parse_bwckschd_overview(
    doc: _BanwebHtmlParser,
    term: str = DEFAULT_TERM,
    category: str | None = None,
) -> list[dict[str, Any]]:
    """Parse `bwckschd.p_get_crse_unsec` HTML into grouped course dicts with sections."""
    courses_by_code: dict[str, dict[str, Any]] = {}

    for tbl in doc.tables:
        if "datadisplaytable" not in tbl.css_class:
            continue
        # Skip nested Scheduled Meeting Times tables
        if "scheduled meeting times" in tbl.caption.lower():
            continue

        rows = tbl.rows
        i = 0
        while i < len(rows):
            row = rows[i]
            if not row:
                i += 1
                continue

            title_cell = row[0]
            if "ddtitle" not in title_cell.css_class and title_cell.tag != "th":
                i += 1
                continue

            header_text = title_cell.text()
            m = _BANNER_TITLE_RE.match(header_text)
            if not m:
                i += 1
                continue

            course_title = _clean_text(m.group(1))
            crn = m.group(2)
            subject = m.group(3).upper()
            course_num = m.group(4).upper()
            section_code = m.group(5).upper()
            full_code = f"{subject}{course_num}"

            detail_href = title_cell.links[0] if title_cell.links else ""
            sec_detail_url = (
                urllib.parse.urljoin(BASE_URL, detail_href)
                if detail_href
                else _build_bwckschd_detail_url(term, crn)
            )

            # Inspect paired body row (<td class="dddefault">)
            body_text = ""
            nested_tables: list[_HtmlTable] = []
            if i + 1 < len(rows) and rows[i + 1]:
                next_cell = rows[i + 1][0]
                if "dddefault" in next_cell.css_class or next_cell.tag == "td":
                    body_text = next_cell.text(preserve_newlines=True)
                    nested_tables = next_cell.nested_tables
                    i += 1

            # Extract section metadata from body_text
            level = "B"
            lvl_m = re.search(r"Levels?\s*:\s*([^\n]+)", body_text, re.IGNORECASE)
            if lvl_m:
                level = _normalize_level(lvl_m.group(1))

            campus = "Main Campus"
            camp_m = re.search(r"^([^\n]*?)\s+Campus\s*$", body_text, re.IGNORECASE | re.MULTILINE)
            if camp_m:
                c_txt = _clean_text(camp_m.group(1))
                if c_txt:
                    campus = c_txt if c_txt.lower().endswith("campus") else f"{c_txt} Campus"

            credit_val: int | float = 3
            cred_m = re.search(r"(\d+(?:\.\d+)?)\s+Credits?\b", body_text, re.IGNORECASE)
            if cred_m:
                credit_val = _parse_credit_number(cred_m.group(1), default=3)

            medium = "English"
            med_m = re.search(r"Medium\s+of\s+Instruction\s*:\s*([^\n]+)", body_text, re.IGNORECASE)
            if med_m:
                medium = _clean_text(med_m.group(1)) or "English"

            # Parse nested Scheduled Meeting Times table(s)
            meetings: list[dict[str, Any]] = []
            date_range = ""
            instructor = ""
            for nt in nested_tables:
                nt_mtgs, nt_date, nt_instr = _parse_bwckschd_meeting_table(nt)
                meetings.extend(nt_mtgs)
                if nt_date and not date_range:
                    date_range = nt_date
                if nt_instr and not instructor:
                    instructor = nt_instr

            section_obj: dict[str, Any] = {
                "crn": crn,
                "section": section_code,
                "credit": _format_credit_str(credit_val, default="3"),
                "campus": campus,
                "web_enabled": "Y",
                "level": level,
                "avail": 0,
                "cap": 0,
                "waitlist_avail": "N",
                "date_range": date_range,
                "instructor": instructor,
                "medium": medium,
                "meetings": meetings,
                "restrictions": [],
            }

            if full_code not in courses_by_code:
                cat_val = category or subject
                courses_by_code[full_code] = {
                    "category": cat_val,
                    "offering_academic_unit": subject,
                    "subject": subject,
                    "course_code": course_num,
                    "full_code": full_code,
                    "title": course_title,
                    "credit": credit_val,
                    "web_enabled": "Y",
                    "level": level,
                    "avail": 0,
                    "avail_raw": "0",
                    "cap": 0,
                    "waitlist_avail": "N",
                    "medium_of_instruction": medium,
                    "section_detail_url": sec_detail_url,
                    "prerequisites": "",
                    "exclusive_courses": "",
                    "sections": [],
                }

            # Avoid duplicate CRN if same page parsed twice
            existing_crns = {s["crn"] for s in courses_by_code[full_code]["sections"]}
            if crn not in existing_crns:
                courses_by_code[full_code]["sections"].append(section_obj)
            # Track per-section detail URLs cleanly via non-serialized or query lookup
            i += 1

    return list(courses_by_code.values())


def _extract_bwckschd_field_blocks(body_text: str) -> dict[str, list[str]]:
    """Split `bwckschd.p_disp_detail_sched` body text into labeled field sections."""
    known_labels = (
        "associated term",
        "levels",
        "attributes",
        "restrictions",
        "prerequisites",
        "pre-requisites",
        "general requirements",
        "corequisites",
        "mutual exclusion",
        "mutually exclusive",
        "exclusive course",
        "exclusive courses",
        "cross list",
        "registration availability",
    )
    blocks: dict[str, list[str]] = {}
    current_key: str | None = None

    for raw_line in body_text.splitlines():
        line = _clean_text(raw_line)
        if not line:
            continue
        low = line.lower()

        matched_label: str | None = None
        remainder = ""
        for lbl in known_labels:
            if low.startswith(lbl):
                rest = line[len(lbl) :].strip()
                if not rest or rest.startswith(":"):
                    matched_label = lbl
                    remainder = rest.lstrip(":").strip()
                    break

        if matched_label is not None:
            current_key = matched_label
            blocks.setdefault(current_key, [])
            if remainder:
                blocks[current_key].append(remainder)
        elif current_key is not None:
            blocks[current_key].append(line)

    return blocks


def _parse_bwckschd_detail(doc: _BanwebHtmlParser) -> dict[str, Any]:
    """Parse `bwckschd.p_disp_detail_sched` HTML into canonical detail dict."""
    crn = ""
    section_code = ""
    level = "B"
    campus = "Main Campus"
    credit_str = "3"
    avail = 0
    cap = 0
    waitlist_avail = "N"
    restrictions: list[str] = []
    prerequisites = ""
    exclusive_courses = ""

    body_cell: _HtmlCell | None = None

    for tbl in doc.tables:
        if "datadisplaytable" not in tbl.css_class:
            continue
        for r_idx, row in enumerate(tbl.rows):
            if not row:
                continue
            cell0 = row[0]
            m = _BANNER_TITLE_RE.match(cell0.text())
            if m:
                crn = m.group(2)
                section_code = m.group(5).upper()
                if r_idx + 1 < len(tbl.rows) and tbl.rows[r_idx + 1]:
                    body_cell = tbl.rows[r_idx + 1][0]
                break
        if body_cell is not None:
            break

    # Inspect Registration Availability table (nested in body_cell or anywhere in doc)
    avail_tables = list(body_cell.nested_tables) if body_cell is not None else []
    for tbl in doc.tables:
        if tbl not in avail_tables:
            avail_tables.append(tbl)

    for tbl in avail_tables:
        if not tbl.rows:
            continue
        hdr_text = " ".join(c.text().lower() for c in tbl.rows[0])
        if "capacity" in hdr_text and "remaining" in hdr_text:
            cap_idx = next((i for i, c in enumerate(tbl.rows[0]) if "capacity" in c.text().lower()), 1)
            rem_idx = next((i for i, c in enumerate(tbl.rows[0]) if "remaining" in c.text().lower()), 3)
            for row in tbl.rows[1:]:
                texts = [c.text() for c in row]
                if not texts:
                    continue
                row_lbl = texts[0].lower()
                if row_lbl == "seats":
                    if cap_idx < len(texts):
                        cap = _parse_int(texts[cap_idx], default=0)
                    if rem_idx < len(texts):
                        avail = _parse_int(texts[rem_idx], default=0)
                elif "waitlist" in row_lbl:
                    wl_rem = _parse_int(texts[rem_idx], default=0) if rem_idx < len(texts) else 0
                    wl_cap = _parse_int(texts[cap_idx], default=0) if cap_idx < len(texts) else 0
                    waitlist_avail = "Y" if (wl_rem > 0 or wl_cap > 0) else "N"
            break

    body_text = body_cell.text(preserve_newlines=True) if body_cell is not None else doc.plain_text

    lvl_m = re.search(r"Levels?\s*:\s*([^\n]+)", body_text, re.IGNORECASE)
    if lvl_m:
        level = _normalize_level(lvl_m.group(1))
    camp_m = re.search(r"^([^\n]*?)\s+Campus\s*$", body_text, re.IGNORECASE | re.MULTILINE)
    if camp_m:
        c_txt = _clean_text(camp_m.group(1))
        if c_txt:
            campus = c_txt if c_txt.lower().endswith("campus") else f"{c_txt} Campus"
    cred_m = re.search(r"(\d+(?:\.\d+)?)\s+Credits?\b", body_text, re.IGNORECASE)
    if cred_m:
        credit_str = _format_credit_str(cred_m.group(1), default="3")

    blocks = _extract_bwckschd_field_blocks(body_text)

    if "restrictions" in blocks:
        restrictions = _normalize_banner_restrictions(blocks["restrictions"])

    for p_key in ("prerequisites", "pre-requisites", "general requirements"):
        if p_key in blocks and blocks[p_key]:
            prerequisites = _normalize_banner_prereq_expr(" ".join(blocks[p_key]))
            if prerequisites:
                break

    for e_key in ("mutual exclusion", "mutually exclusive", "exclusive courses", "exclusive course"):
        if e_key in blocks and blocks[e_key]:
            raw_excl = " ".join(blocks[e_key])
            # Join spaced course codes like "AC 3204" -> "AC3204"
            joined = re.sub(r"\b([A-Z]{2,5})\s+(\d{4}[A-Z]?)\b", r"\1\2", raw_excl)
            codes = re.findall(r"\b[A-Z]{2,5}\d{4}[A-Z]?\b", joined)
            exclusive_courses = ", ".join(dict.fromkeys(codes)) if codes else _clean_prereq_or_excl(joined)
            if exclusive_courses:
                break

    sections: list[dict[str, Any]] = []
    if crn:
        sections.append(
            {
                "crn": crn,
                "section": section_code,
                "credit": credit_str,
                "campus": campus,
                "web_enabled": "Y",
                "level": level,
                "avail": avail,
                "cap": cap,
                "waitlist_avail": waitlist_avail,
                "date_range": "",
                "instructor": "",
                "medium": "English",
                "meetings": [],
                "restrictions": restrictions,
            }
        )

    return {
        "prerequisites": prerequisites,
        "exclusive_courses": exclusive_courses,
        "sections": sections,
    }


# ---------------------------------------------------------------------------
# Legacy AIMS Overview & Detail Parsers (`hwscrssh_cityu`)
# ---------------------------------------------------------------------------


_GENERIC_HEADINGS = frozenset(
    {
        "master class schedule",
        "class schedule",
        "course schedule",
        "city university of hong kong",
        "course offering",
        "search results",
    }
)


def _is_generic_heading(text: str) -> bool:
    low = text.strip().lower()
    if not low or len(low) > 100:
        return True
    return any(g in low for g in _GENERIC_HEADINGS)


def _build_hwscrssh_detail_url(term: str, subject: str, course_code: str) -> str:
    return (
        f"{DISP_ONE_SECTION_URL}"
        f"?term={urllib.parse.quote(str(term))}"
        f"&subj={urllib.parse.quote(subject)}"
        f"&crse={urllib.parse.quote(course_code)}"
        f"&camp=C&web_avail="
    )


def _parse_hwscrssh_overview(
    doc: _BanwebHtmlParser,
    term: str = DEFAULT_TERM,
    category: str | None = None,
) -> list[dict[str, Any]]:
    courses_by_code: dict[str, dict[str, Any]] = {}

    for tbl in doc.tables:
        active_category = category
        if not active_category and tbl.heading_before and not _is_generic_heading(tbl.heading_before):
            active_category = tbl.heading_before

        for row in tbl.rows:
            if not row:
                continue
            texts = [c.text() for c in row]
            non_empty = [t for t in texts if t]
            if not non_empty:
                continue

            if len(non_empty) == 1 and len(row) <= 2 and not category:
                candidate = non_empty[0]
                if (
                    not _is_generic_heading(candidate)
                    and "subject" not in candidate.lower()
                    and "course" not in candidate.lower()
                    and not _CRN_RE.fullmatch(candidate)
                ):
                    active_category = candidate
                continue

            if len(row) < 10:
                continue

            subj_idx: int | None = None
            if (
                len(texts) >= 11
                and _SUBJ_RE.fullmatch(texts[1].upper())
                and _CRSE_NUM_RE.fullmatch(texts[2].upper())
            ):
                subj_idx = 1
            elif (
                len(texts) >= 10
                and _SUBJ_RE.fullmatch(texts[0].upper())
                and _CRSE_NUM_RE.fullmatch(texts[1].upper())
            ):
                subj_idx = 0

            if subj_idx is None:
                continue

            offering_unit = texts[0] if subj_idx == 1 else (active_category or "")
            subj = texts[subj_idx].upper()
            crse_num = texts[subj_idx + 1].upper()
            if subj == "SUBJECT" or crse_num == "COURSE":
                continue

            title = texts[subj_idx + 2]
            credit_raw = texts[subj_idx + 3]
            web_raw = texts[subj_idx + 4]
            level = texts[subj_idx + 5]
            avail_raw = texts[subj_idx + 6]
            cap_raw = texts[subj_idx + 7]
            waitlist_raw = texts[subj_idx + 8]
            medium = texts[subj_idx + 9] if len(texts) > subj_idx + 9 else ""

            detail_href = ""
            for idx in (subj_idx + 1, subj_idx + 2):
                if idx < len(row) and row[idx].links:
                    detail_href = row[idx].links[0]
                    break
            if not detail_href:
                for cell in row:
                    for lnk in cell.links:
                        if "P_DispOneSection" in lnk or "P_DispCrse" in lnk:
                            detail_href = lnk
                            break
                    if detail_href:
                        break

            section_detail_url = (
                urllib.parse.urljoin(BASE_URL, detail_href)
                if detail_href
                else _build_hwscrssh_detail_url(term, subj, crse_num)
            )

            full_code = f"{subj}{crse_num}"
            cat_value = active_category or offering_unit or subj

            courses_by_code[full_code] = {
                "category": cat_value,
                "offering_academic_unit": offering_unit,
                "subject": subj,
                "course_code": crse_num,
                "full_code": full_code,
                "title": title,
                "credit": _parse_credit_number(credit_raw, default=3),
                "web_enabled": _normalize_yn(web_raw),
                "level": level,
                "avail": _parse_int(avail_raw, default=0),
                "avail_raw": avail_raw,
                "cap": _parse_int(cap_raw, default=0),
                "waitlist_avail": _normalize_yn(waitlist_raw),
                "medium_of_instruction": medium,
                "section_detail_url": section_detail_url,
                "prerequisites": "",
                "exclusive_courses": "",
                "sections": [],
            }

    return list(courses_by_code.values())


def _parse_continuation_meetings(
    cells: list[str],
    default_date_range: str,
    default_instructor: str,
) -> list[dict[str, Any]]:
    """Extract extra meeting(s) from a continuation row below a CRN row."""
    t_idx = next(
        (i for i, c in enumerate(cells) if _TIME_RANGE_12_RE.search(c) or _TIME_RANGE_24_RE.search(c)),
        None,
    )
    if t_idx is not None:
        date_candidate = cells[t_idx - 2] if t_idx >= 2 else ""
        date_range = date_candidate or default_date_range
        day_raw = cells[t_idx - 1] if t_idx >= 1 else ""
        time_str = cells[t_idx]
        building = cells[t_idx + 1] if t_idx + 1 < len(cells) else ""
        room = cells[t_idx + 2] if t_idx + 2 < len(cells) else ""
        instructor = (
            cells[t_idx + 3]
            if t_idx + 3 < len(cells) and cells[t_idx + 3]
            else default_instructor
        )
        return _build_meeting_entries(
            date_range=date_range,
            day_raw=day_raw,
            time_str=time_str,
            building=building,
            room=room,
            instructor=instructor,
        )

    joined = " ".join(c for c in cells if c)
    if _RESTRICTION_HINT_RE.search(joined):
        return []

    tba_indices = [i for i, c in enumerate(cells) if c.strip().upper() == "TBA"]
    for idx in tba_indices:
        prev1 = cells[idx - 1].strip().upper() if idx >= 1 else ""
        prev2 = cells[idx - 2].strip() if idx >= 2 else ""
        is_date_before = bool(_DATE_RANGE_RE.search(prev2))
        is_day_before = prev1 in {"TBA", "M", "T", "W", "R", "F", "S", "U"} or (
            bool(prev1) and all(ch in DAY_MAP for ch in prev1)
        )
        if is_date_before or is_day_before or (len(cells) >= 12 and idx == 11):
            date_range = prev2 or default_date_range
            day_raw = prev1 or "TBA"
            building = cells[idx + 1] if idx + 1 < len(cells) else ""
            room = cells[idx + 2] if idx + 2 < len(cells) else ""
            instructor = (
                cells[idx + 3]
                if idx + 3 < len(cells) and cells[idx + 3]
                else default_instructor
            )
            return _build_meeting_entries(
                date_range=date_range,
                day_raw=day_raw,
                time_str="TBA",
                building=building,
                room=room,
                instructor=instructor,
            )

    return []


def _extract_label_value_from_tables(doc: _BanwebHtmlParser, label_pattern: re.Pattern[str]) -> str:
    for tbl in doc.tables:
        for row in tbl.rows:
            texts = [c.text() for c in row]
            for i, txt in enumerate(texts):
                if not txt or not label_pattern.search(txt):
                    continue
                if ":" in txt:
                    after = txt.split(":", 1)[1].strip()
                    if after:
                        return after
                for nxt in texts[i + 1 :]:
                    if nxt:
                        return nxt
    return ""


def _infer_crn_column_map(header_rows: list[list[str]]) -> dict[str, int]:
    col_map: dict[str, int] = {
        "crn": 0,
        "section": 1,
        "credit": 2,
        "campus": 3,
        "web_enabled": 4,
        "level": 5,
        "avail": 6,
        "cap": 7,
        "waitlist": 8,
        "date_range": 9,
        "day": 10,
        "time": 11,
        "building": 12,
        "room": 13,
        "instructor": 14,
        "medium": 15,
    }
    if not header_rows:
        return col_map

    best_hdr = max(header_rows, key=len)
    if len(best_hdr) < 12:
        return col_map

    detected: dict[str, int] = {}
    for idx, raw_hdr in enumerate(best_hdr):
        h = raw_hdr.strip().lower()
        if not h:
            continue
        if h == "crn":
            detected["crn"] = idx
        elif "section" in h or h == "sec":
            detected["section"] = idx
        elif "credit" in h:
            detected["credit"] = idx
        elif "campus" in h or h == "camp":
            detected["campus"] = idx
        elif "web" in h:
            detected["web_enabled"] = idx
        elif "level" in h or h == "levl":
            detected["level"] = idx
        elif "wait" in h:
            detected["waitlist"] = idx
        elif "avail" in h:
            detected["avail"] = idx
        elif h == "cap" or "capacity" in h:
            detected["cap"] = idx
        elif "date" in h:
            detected["date_range"] = idx
        elif h == "day" or h == "days":
            detected["day"] = idx
        elif "time" in h:
            detected["time"] = idx
        elif "bldg" in h or "build" in h:
            detected["building"] = idx
        elif "room" in h:
            detected["room"] = idx
        elif "instruct" in h or "teacher" in h or "staff" in h:
            detected["instructor"] = idx
        elif "medium" in h or "language" in h:
            detected["medium"] = idx

    if "crn" in detected and "section" in detected:
        col_map.update(detected)
    return col_map


def _parse_hwscrssh_detail(doc: _BanwebHtmlParser) -> dict[str, Any]:
    plain_text = doc.plain_text

    prereq_raw = _extract_label_value_from_tables(
        doc, re.compile(r"Pre-?requisites?(?:/precursors?)?", re.IGNORECASE)
    )
    if not prereq_raw:
        m = re.search(
            r"Pre-?requisites?(?:/precursors?)?\s*:?\s*(?:\n\s*)?(.+)",
            plain_text,
            re.IGNORECASE,
        )
        if m:
            prereq_raw = m.group(1)
    prerequisites = _clean_prereq_or_excl(prereq_raw)

    excl_raw = _extract_label_value_from_tables(
        doc, re.compile(r"Exclusive\s+Courses?", re.IGNORECASE)
    )
    if not excl_raw:
        m = re.search(
            r"Exclusive\s+Courses?\s*:?\s*(?:\n\s*)?(.+)",
            plain_text,
            re.IGNORECASE,
        )
        if m:
            excl_raw = m.group(1)
    exclusive_courses = _clean_prereq_or_excl(excl_raw)

    target_table: _HtmlTable | None = None
    header_end_idx = 0
    header_rows_texts: list[list[str]] = []

    for tbl in doc.tables:
        for r_idx, row in enumerate(tbl.rows[:5]):
            row_texts = [c.text() for c in row]
            if any(t.strip().upper() == "CRN" for t in row_texts):
                target_table = tbl
                header_rows_texts = [row_texts]
                header_end_idx = r_idx + 1
                if header_end_idx < len(tbl.rows):
                    next_texts = [c.text() for c in tbl.rows[header_end_idx]]
                    if next_texts and not _CRN_RE.fullmatch(next_texts[0]) and any(
                        t.strip().lower() in {"day", "time", "bldg", "room", "date"}
                        for t in next_texts
                    ):
                        header_rows_texts.append(next_texts)
                        header_end_idx += 1
                break
        if target_table is not None:
            break

    sections: list[dict[str, Any]] = []
    if target_table is None:
        return {
            "prerequisites": prerequisites,
            "exclusive_courses": exclusive_courses,
            "sections": sections,
        }

    col_map = _infer_crn_column_map(header_rows_texts)
    crn_idx = col_map["crn"]

    def _cell(cells: list[str], key: str, default: str = "") -> str:
        idx = col_map[key]
        return cells[idx] if idx < len(cells) else default

    current_sec: dict[str, Any] | None = None

    for row in target_table.rows[header_end_idx:]:
        cells = [c.text() for c in row]
        if not cells or all(c == "" for c in cells):
            continue

        crn_val = cells[crn_idx].strip() if crn_idx < len(cells) else ""
        if _CRN_RE.fullmatch(crn_val):
            date_range = _normalize_date_range(_cell(cells, "date_range"))
            day_raw = _cell(cells, "day")
            time_str = _cell(cells, "time")
            building = _cell(cells, "building")
            room = _cell(cells, "room")
            instructor = _clean_instructor(_cell(cells, "instructor"))
            medium = _cell(cells, "medium")

            meetings = _build_meeting_entries(
                date_range=date_range,
                day_raw=day_raw,
                time_str=time_str,
                building=building,
                room=room,
                instructor=instructor,
            )

            current_sec = {
                "crn": crn_val,
                "section": _cell(cells, "section"),
                "credit": _format_credit_str(_cell(cells, "credit"), default="3"),
                "campus": _cell(cells, "campus"),
                "web_enabled": _normalize_yn(_cell(cells, "web_enabled")),
                "level": _cell(cells, "level"),
                "avail": _parse_int(_cell(cells, "avail"), default=0),
                "cap": _parse_int(_cell(cells, "cap"), default=0),
                "waitlist_avail": _normalize_yn(_cell(cells, "waitlist")),
                "date_range": date_range,
                "instructor": instructor,
                "medium": medium,
                "meetings": meetings,
                "restrictions": [],
            }
            sections.append(current_sec)
        elif current_sec is not None:
            if any(c.strip().upper() == "CRN" for c in cells[:2]):
                continue

            extra_meetings = _parse_continuation_meetings(
                cells,
                default_date_range=current_sec["date_range"],
                default_instructor=current_sec["instructor"],
            )
            if extra_meetings:
                current_sec["meetings"].extend(extra_meetings)
            else:
                multiline_cells = [
                    c.text(preserve_newlines=True) for c in row if c.text(preserve_newlines=True)
                ]
                for cell_block in multiline_cells:
                    for line in cell_block.splitlines():
                        note = line.strip()
                        if note and note not in current_sec["restrictions"]:
                            current_sec["restrictions"].append(note)

    return {
        "prerequisites": prerequisites,
        "exclusive_courses": exclusive_courses,
        "sections": sections,
    }


# ---------------------------------------------------------------------------
# Public Auto-Detecting HTML Parsers
# ---------------------------------------------------------------------------


def parse_overview_html(
    html: str,
    term: str = DEFAULT_TERM,
    category: str | None = None,
) -> list[dict[str, Any]]:
    """Parse Banweb schedule overview HTML (auto-detects `bwckschd` and `hwscrssh`).

    Returns a list of course dicts matching the exact `data/courses_with_crn.json`
    course schema. For `bwckschd` HTML, sections and scheduled meetings are already
    populated directly on each course.
    """
    doc = _parse_html_doc(html)
    if _is_bwckschd_overview_html(html, doc):
        return _parse_bwckschd_overview(doc, term=term, category=category)
    return _parse_hwscrssh_overview(doc, term=term, category=category)


def parse_detail_html(html: str) -> dict[str, Any]:
    """Parse Banweb detail HTML (auto-detects `bwckschd` and `hwscrssh`).

    Returns:
        {
            "prerequisites": str,
            "exclusive_courses": str,
            "sections": list[dict],
        }
    """
    doc = _parse_html_doc(html)
    if _is_bwckschd_detail_html(html, doc):
        return _parse_bwckschd_detail(doc)
    return _parse_hwscrssh_detail(doc)


def extract_detail_course_metadata(html: str) -> dict[str, Any]:
    """Extract course header metadata (`full_code`, `subject`, `course_code`, `title`, `crn`)."""
    doc = _parse_html_doc(html)
    plain = doc.plain_text

    full_code = ""
    subject = ""
    course_code = ""
    title = ""
    crn = ""

    # Pattern 1: Banner `bwckschd` header: "Title - 10329 - CS 1102 - C01"
    for tbl in doc.tables:
        for row in tbl.rows[:3]:
            if not row:
                continue
            m = _BANNER_TITLE_RE.match(row[0].text())
            if m:
                title = _clean_text(m.group(1))
                crn = m.group(2)
                subject = m.group(3).upper()
                course_code = m.group(4).upper()
                full_code = f"{subject}{course_code}"
                return {
                    "full_code": full_code,
                    "subject": subject,
                    "course_code": course_code,
                    "title": title,
                    "crn": crn,
                }

    # Pattern 2: Legacy `hwscrssh` header: "Course : AC3202 - Corporate Accounting I"
    m = re.search(
        r"Course\s*:\s*([A-Z]{2,5})\s*(\d{4}[A-Z]?)(?:\s*[-–:]\s*|\s+)?([^\n]*)",
        plain,
    )
    if m:
        subject = m.group(1).upper()
        course_code = m.group(2).upper()
        full_code = f"{subject}{course_code}"
        title = _clean_text(m.group(3))
    else:
        for h in doc.headings:
            hm = re.search(r"\b([A-Z]{2,5})\s*(\d{4}[A-Z]?)\b(?:\s*[-–:]\s*|\s+)?(.*)", h)
            if hm:
                subject = hm.group(1).upper()
                course_code = hm.group(2).upper()
                full_code = f"{subject}{course_code}"
                title = _clean_text(hm.group(3))
                break

    return {
        "full_code": full_code,
        "subject": subject,
        "course_code": course_code,
        "title": title,
        "crn": crn,
    }


def is_banweb_session_expired(html: str) -> bool:
    """Detect whether a Banweb HTML response indicates an expired/missing session."""
    if not html or not html.strip():
        return True
    low = html.lower()
    if "no classes were found" in low:
        return False
    if "datadisplaytable" in low or "detailed class information" in low:
        return False
    login_markers = (
        "twbkwbis.p_wwwlogin",
        "user login",
        "session expired",
        "please sign in",
        "sign in to your account",
        "cityu electronic id",
        "www_user",
    )
    if any(m in low for m in login_markers):
        return True
    if "crn" not in low and "course" not in low and "subject" not in low:
        return True
    return False


# ---------------------------------------------------------------------------
# Catalog Assembly & Offline HTML Merging
# ---------------------------------------------------------------------------


def build_catalog_payload(
    courses: list[dict[str, Any]],
    term: str = DEFAULT_TERM,
    semester: str | None = None,
) -> dict[str, Any]:
    """Wrap a list of course dicts into the canonical top-level catalog JSON dict."""
    sorted_courses = sorted(courses, key=lambda c: str(c.get("full_code", "")))
    return {
        "term": str(term),
        "semester": semester or term_to_semester_label(term),
        "total_courses": len(sorted_courses),
        "courses": sorted_courses,
    }


def _recompute_course_aggregates(course: dict[str, Any]) -> None:
    """Recompute course-level avail/cap/waitlist from sections when overview lacked them."""
    sections = course.get("sections", [])
    if not sections:
        return
    sec_cap = sum(_parse_int(s.get("cap"), 0) for s in sections)
    sec_avail = sum(_parse_int(s.get("avail"), 0) for s in sections)
    if sec_cap > 0 and _parse_int(course.get("cap"), 0) == 0:
        course["cap"] = sec_cap
        course["avail"] = sec_avail
        course["avail_raw"] = str(sec_avail)
    if any(s.get("waitlist_avail") == "Y" for s in sections):
        course["waitlist_avail"] = "Y"


def _merge_detail_into_course(course: dict[str, Any], detail_data: dict[str, Any]) -> None:
    """Merge parsed detail data (`hwscrssh` or `bwckschd`) into an existing course dict."""
    if detail_data.get("prerequisites"):
        course["prerequisites"] = detail_data["prerequisites"]
    if detail_data.get("exclusive_courses"):
        course["exclusive_courses"] = detail_data["exclusive_courses"]

    new_secs = detail_data.get("sections", [])
    if not new_secs:
        return

    existing_secs: list[dict[str, Any]] = course.get("sections", [])
    if not existing_secs:
        course["sections"] = new_secs
        _recompute_course_aggregates(course)
        return

    # Merge by CRN: enrich seats/restrictions while preserving existing meetings
    by_crn = {str(s.get("crn", "")): s for s in existing_secs}
    for ns in new_secs:
        crn = str(ns.get("crn", ""))
        if crn in by_crn:
            target = by_crn[crn]
            if ns.get("cap", 0) > 0 or ns.get("avail", 0) != 0:
                target["avail"] = ns["avail"]
                target["cap"] = ns["cap"]
            if ns.get("waitlist_avail") == "Y":
                target["waitlist_avail"] = "Y"
            if ns.get("restrictions"):
                for r in ns["restrictions"]:
                    if r not in target["restrictions"]:
                        target["restrictions"].append(r)
            if ns.get("meetings") and not target.get("meetings"):
                target["meetings"] = ns["meetings"]
            if ns.get("date_range") and not target.get("date_range"):
                target["date_range"] = ns["date_range"]
            if ns.get("instructor") and not target.get("instructor"):
                target["instructor"] = ns["instructor"]
        else:
            existing_secs.append(ns)
            by_crn[crn] = ns

    _recompute_course_aggregates(course)


def _synthesize_course_from_detail(
    full_code: str,
    detail_data: dict[str, Any],
    meta: dict[str, Any],
    term: str,
) -> dict[str, Any]:
    m = _FULL_CODE_RE.search(full_code.upper())
    subject = meta.get("subject") or (m.group(1) if m else full_code[:2].upper())
    course_code = meta.get("course_code") or (m.group(2) if m else full_code[2:].upper())
    norm_code = f"{subject}{course_code}"
    sections = detail_data.get("sections", [])

    credit_val: int | float = 3
    level = "B"
    web_enabled = "N"
    waitlist_avail = "N"
    medium = "English"
    total_avail = 0
    total_cap = 0

    if sections:
        credit_val = _parse_credit_number(sections[0].get("credit"), default=3)
        level = sections[0].get("level") or "B"
        web_enabled = "Y" if any(s.get("web_enabled") == "Y" for s in sections) else "N"
        waitlist_avail = "Y" if any(s.get("waitlist_avail") == "Y" for s in sections) else "N"
        medium = next((s.get("medium") for s in sections if s.get("medium")), "English")
        total_avail = sum(_parse_int(s.get("avail"), 0) for s in sections)
        total_cap = sum(_parse_int(s.get("cap"), 0) for s in sections)

    return {
        "category": subject,
        "offering_academic_unit": subject,
        "subject": subject,
        "course_code": course_code,
        "full_code": norm_code,
        "title": meta.get("title") or norm_code,
        "credit": credit_val,
        "web_enabled": web_enabled,
        "level": level,
        "avail": total_avail,
        "avail_raw": str(total_avail),
        "cap": total_cap,
        "waitlist_avail": waitlist_avail,
        "medium_of_instruction": medium,
        "section_detail_url": _build_hwscrssh_detail_url(term, subject, course_code),
        "prerequisites": detail_data.get("prerequisites", ""),
        "exclusive_courses": detail_data.get("exclusive_courses", ""),
        "sections": sections,
    }


def build_catalog_from_html(
    overview_html: str | list[str] | None = None,
    detail_html_by_code: dict[str, str] | list[str] | None = None,
    term: str = DEFAULT_TERM,
    semester: str | None = None,
    existing_catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge overview HTML and/or detail HTML strings into a canonical catalog dict.

    Supports both `bwckschd` and `hwscrssh` HTML automatically. Designed for offline
    browser-capture workflows and MCP tool integration (`parse_banweb_html_to_catalog`).
    """
    courses_by_code: dict[str, dict[str, Any]] = {}

    if existing_catalog and isinstance(existing_catalog, dict):
        if not term and existing_catalog.get("term"):
            term = str(existing_catalog["term"])
        if not semester and existing_catalog.get("semester"):
            semester = str(existing_catalog["semester"])
        for c in existing_catalog.get("courses", []):
            code = str(c.get("full_code", "")).strip().upper()
            if code:
                courses_by_code[code] = dict(c)

    # 1. Parse overview HTML(s)
    overview_list: list[str] = []
    if isinstance(overview_html, str) and overview_html.strip():
        overview_list = [overview_html]
    elif isinstance(overview_html, list):
        overview_list = [h for h in overview_html if isinstance(h, str) and h.strip()]

    for ov_html in overview_list:
        for course in parse_overview_html(ov_html, term=term):
            code = course["full_code"]
            if code in courses_by_code:
                existing = courses_by_code[code]
                if not course.get("sections") and existing.get("sections"):
                    course["sections"] = existing["sections"]
                    course["prerequisites"] = existing.get("prerequisites", "")
                    course["exclusive_courses"] = existing.get("exclusive_courses", "")
                elif course.get("sections") and existing.get("sections"):
                    # Merge sections from multiple overview pages for same course
                    _merge_detail_into_course(existing, {"sections": course["sections"]})
                    course = existing
            courses_by_code[code] = course

    # 2. Parse detail HTML(s)
    detail_items: list[tuple[str, str]] = []
    if isinstance(detail_html_by_code, dict):
        for k, v in detail_html_by_code.items():
            if isinstance(v, str) and v.strip():
                detail_items.append((str(k).strip().upper(), v))
    elif isinstance(detail_html_by_code, list):
        for v in detail_html_by_code:
            if isinstance(v, str) and v.strip():
                detail_items.append(("", v))

    for explicit_key, det_html in detail_items:
        detail_data = parse_detail_html(det_html)
        meta = extract_detail_course_metadata(det_html)
        code = meta.get("full_code", "")
        if not code and _FULL_CODE_RE.fullmatch(explicit_key):
            code = explicit_key
        if not code:
            # Try matching by CRN against already-known courses
            det_crns = {str(s.get("crn", "")) for s in detail_data.get("sections", [])}
            if explicit_key and _CRN_RE.fullmatch(explicit_key):
                det_crns.add(explicit_key)
            for cand_code, cand_course in courses_by_code.items():
                if any(str(s.get("crn", "")) in det_crns for s in cand_course.get("sections", [])):
                    code = cand_code
                    break
        if not code:
            continue

        if code in courses_by_code:
            _merge_detail_into_course(courses_by_code[code], detail_data)
        else:
            courses_by_code[code] = _synthesize_course_from_detail(
                code, detail_data, meta, term=term
            )

    return build_catalog_payload(
        list(courses_by_code.values()),
        term=term,
        semester=semester,
    )


def parse_html_directory(
    html_dir: str | Path,
    term: str = DEFAULT_TERM,
    semester: str | None = None,
    detail_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Parse saved Banweb overview and/or detail HTML files from disk into a catalog dict.

    Auto-detects both `bwckschd` and `hwscrssh` overview and detail HTML files.
    """
    base = Path(html_dir)
    if not base.exists():
        raise FileNotFoundError(f"HTML directory does not exist: {base}")

    html_files: list[Path] = []
    if base.is_file():
        html_files.append(base)
    else:
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".html", ".htm"}:
                html_files.append(p)

    if detail_dir is not None:
        ddir = Path(detail_dir)
        if not ddir.exists():
            raise FileNotFoundError(f"Detail HTML directory does not exist: {ddir}")
        if ddir.is_file():
            if ddir not in html_files:
                html_files.append(ddir)
        else:
            for p in sorted(ddir.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".html", ".htm"} and p not in html_files:
                    html_files.append(p)

    overview_htmls: list[str] = []
    detail_htmls: list[str] = []
    detail_by_code: dict[str, str] = {}

    for fpath in html_files:
        text = fpath.read_text(encoding="utf-8", errors="replace")
        doc = _parse_html_doc(text)

        # Check detail first for bwckschd (since both use datadisplaytable)
        if _is_bwckschd_detail_html(text, doc) and not _is_bwckschd_overview_html(text, doc):
            detail_htmls.append(text)
            continue

        ov = parse_overview_html(text, term=term)
        if ov:
            overview_htmls.append(text)
            continue

        det = parse_detail_html(text)
        if det["sections"] or det["prerequisites"] or det["exclusive_courses"]:
            meta = extract_detail_course_metadata(text)
            code = meta.get("full_code", "")
            if not code:
                stem_m = _FULL_CODE_RE.search(fpath.stem.upper())
                if stem_m:
                    code = f"{stem_m.group(1)}{stem_m.group(2)}"
            if code:
                detail_by_code[code] = text
            else:
                detail_htmls.append(text)

    # First merge overview + keyed details, then any list-based details (e.g. per-CRN bwckschd)
    catalog = build_catalog_from_html(
        overview_html=overview_htmls,
        detail_html_by_code=detail_by_code,
        term=term,
        semester=semester,
    )
    if detail_htmls:
        catalog = build_catalog_from_html(
            detail_html_by_code=detail_htmls,
            term=term,
            semester=semester,
            existing_catalog=catalog,
        )
    return catalog


# ---------------------------------------------------------------------------
# Cookie Resolution & Stdlib HTTP Client
# ---------------------------------------------------------------------------


def resolve_banweb_cookie(
    cookie: str | None = None,
    cookie_file: str | Path | None = None,
) -> str:
    """Resolve optional Banweb session cookie from explicit arg, file, or env var.

    Never reads hardcoded credentials. Not needed for default `bwckschd` source.
    """
    if cookie and cookie.strip():
        return cookie.strip()

    if cookie_file is not None:
        p = Path(cookie_file)
        if not p.exists():
            raise FileNotFoundError(f"Cookie file not found: {p}")
        content = p.read_text(encoding="utf-8").strip()
        if content:
            return content

    return os.environ.get(COOKIE_ENV_VAR, "").strip()


class _BanwebClient:
    """Stdlib HTTP client supporting both public `bwckschd` and legacy `hwscrssh`."""

    def __init__(
        self,
        cookie: str = "",
        timeout: float = 30.0,
        retries: int = 2,
    ) -> None:
        self.cookie = cookie.strip()
        self.timeout = timeout
        self.retries = retries
        self.cookie_jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.cookie_jar)
        )

    def _headers(self, referer: str) -> dict[str, str]:
        headers = {
            "User-Agent": USER_AGENT,
            "Origin": "https://banweb.cityu.edu.hk",
            "Referer": referer,
        }
        cookie_parts = ["TESTID=set"]
        if self.cookie:
            cookie_parts.append(self.cookie)
        headers["Cookie"] = "; ".join(cookie_parts)
        return headers

    def _request(self, req: urllib.request.Request) -> str:
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with self.opener.open(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                    charset = resp.headers.get_content_charset() or "utf-8"
                    return raw.decode(charset, errors="replace")
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt < self.retries:
                    time.sleep(0.5 * (attempt + 1))
        assert last_err is not None
        raise last_err

    # --- Public zero-login bwckschd endpoints ---

    def fetch_bwckschd_terms(self) -> list[dict[str, str]]:
        req = urllib.request.Request(
            BWCKSCHD_TERM_URL,
            headers=self._headers(BWCKSCHD_TERM_URL),
            method="GET",
        )
        html_text = self._request(req)
        return parse_available_terms_html(html_text)

    def fetch_bwckschd_subjects(self, term: str) -> list[str]:
        payload = [
            ("p_calling_proc", "bwckschd.p_disp_dyn_sched"),
            ("p_term", str(term)),
        ]
        body = urllib.parse.urlencode(payload).encode("utf-8")
        headers = self._headers(BWCKSCHD_TERM_URL)
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        req = urllib.request.Request(
            BWCKGENS_TERM_PROC_URL, data=body, headers=headers, method="POST"
        )
        html_text = self._request(req)
        return parse_available_subjects_html(html_text)

    def fetch_bwckschd_overview(self, term: str, subject: str) -> str:
        payload = [
            ("term_in", str(term)),
            ("sel_subj", "dummy"),
            ("sel_day", "dummy"),
            ("sel_schd", "dummy"),
            ("sel_insm", "dummy"),
            ("sel_camp", "dummy"),
            ("sel_levl", "dummy"),
            ("sel_sess", "dummy"),
            ("sel_instr", "dummy"),
            ("sel_ptrm", "dummy"),
            ("sel_attr", "dummy"),
            ("sel_subj", subject.upper()),
            ("sel_crse", ""),
            ("sel_title", ""),
            ("sel_from_cred", ""),
            ("sel_to_cred", ""),
            ("begin_hh", "0"),
            ("begin_mi", "0"),
            ("begin_ap", "a"),
            ("end_hh", "0"),
            ("end_mi", "0"),
            ("end_ap", "a"),
        ]
        body = urllib.parse.urlencode(payload).encode("utf-8")
        headers = self._headers(BWCKSCHD_TERM_URL)
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        req = urllib.request.Request(
            BWCKSCHD_SEARCH_URL, data=body, headers=headers, method="POST"
        )
        return self._request(req)

    def fetch_bwckschd_detail(self, term: str, crn: str) -> str:
        url = _build_bwckschd_detail_url(term, crn)
        req = urllib.request.Request(
            url, headers=self._headers(BWCKSCHD_SEARCH_URL), method="GET"
        )
        return self._request(req)

    # --- Legacy AIMS hwscrssh endpoints ---

    def fetch_hwscrssh_overview(self, term: str, subject: str) -> str:
        payload = [
            ("TERM", str(term)),
            ("sel_levl", "dummy"),
            ("sel_dept", "dummy"),
            ("sel_subj", "dummy"),
            ("sel_day", "dummy"),
            ("sel_sess", "dummy"),
            ("sel_camp", "C"),
            ("sel_levl", "B"),
            ("sel_dept", "%"),
            ("sel_subj", subject.upper()),
            ("sel_sess", "%"),
            ("begin_hh", "0"),
            ("begin_mi", "0"),
            ("begin_ap", "a"),
            ("end_hh", "0"),
            ("end_mi", "0"),
            ("end_ap", "a"),
        ]
        body = urllib.parse.urlencode(payload).encode("utf-8")
        headers = self._headers(GET_CRSE_URL)
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        req = urllib.request.Request(GET_CRSE_URL, data=body, headers=headers, method="POST")
        return self._request(req)

    def fetch_hwscrssh_detail(self, url: str) -> str:
        req = urllib.request.Request(url, headers=self._headers(GET_CRSE_URL), method="GET")
        return self._request(req)


# ---------------------------------------------------------------------------
# Live & Offline Orchestration
# ---------------------------------------------------------------------------


def parse_available_terms_html(html: str) -> list[dict[str, str]]:
    """Parse available Banweb term options from `bwckschd.p_disp_dyn_sched` HTML."""
    terms: list[dict[str, str]] = []
    seen: set[str] = set()
    for m in re.finditer(
        r'<option\b[^>]*\bvalue=["\']?(\d{6})["\']?[^>]*>([^<]+)</option>',
        html or "",
        re.IGNORECASE,
    ):
        term_code = m.group(1).strip()
        if term_code in seen:
            continue
        seen.add(term_code)
        label = _clean_text(m.group(2)) or term_to_semester_label(term_code)
        terms.append({"term": term_code, "semester": label})
    return terms


def parse_available_subjects_html(html: str) -> list[str]:
    """Parse available subject codes from `bwckgens.p_proc_term_date` HTML (`<select name="sel_subj">`)."""
    if not html:
        return []
    m = re.search(
        r'<select\b[^>]*\bname=["\']?sel_subj["\']?[^>]*>(.*?)</select>',
        html,
        re.IGNORECASE | re.DOTALL,
    )
    segment = m.group(1) if m else ""
    if not segment:
        return []

    subjects: list[str] = []
    seen: set[str] = set()
    for opt_m in re.finditer(
        r'<option\b[^>]*\bvalue=["\']?([^"\'>\s]+)["\']?[^>]*>',
        segment,
        re.IGNORECASE,
    ):
        code = opt_m.group(1).strip().upper()
        if not code or code in {"%", "ALL", "DUMMY"}:
            continue
        if not re.fullmatch(r"[A-Z]{2,6}", code):
            continue
        if code not in seen:
            seen.add(code)
            subjects.append(code)
    return subjects


def fetch_available_subjects(term: str = DEFAULT_TERM, timeout: float = 15.0) -> list[str]:
    """Discover all available subject codes for a CityU term (public zero-login endpoint)."""
    client = _BanwebClient(timeout=timeout)
    return client.fetch_bwckschd_subjects(term=term)


def fetch_available_terms(timeout: float = 15.0) -> list[dict[str, str]]:
    """Discover available CityU Banweb schedule terms (public zero-login endpoint)."""
    client = _BanwebClient(timeout=timeout)
    return client.fetch_bwckschd_terms()


def _filter_courses_by_level(
    courses: list[dict[str, Any]],
    level: str | None,
) -> list[dict[str, Any]]:
    if not level or not str(level).strip():
        return courses
    target = _normalize_level(str(level))
    filtered: list[dict[str, Any]] = []
    for c in courses:
        c_lvl = _normalize_level(str(c.get("level", "")))
        secs = c.get("sections", [])
        if secs:
            matching_secs = [
                s for s in secs if _normalize_level(str(s.get("level", c_lvl))) == target
            ]
            if matching_secs:
                copy_c = dict(c)
                copy_c["sections"] = matching_secs
                copy_c["level"] = target
                filtered.append(copy_c)
        elif c_lvl == target:
            filtered.append(c)
    return filtered


def scrape_catalog(
    term: str = DEFAULT_TERM,
    subjects: list[str] | None = None,
    output_path: str | Path | None = None,
    cookie: str | None = None,
    cookie_file: str | Path | None = None,
    cache_dir: str | Path | None = None,
    from_html_dir: str | Path | None = None,
    detail_html_dir: str | Path | None = None,
    semester: str | None = None,
    source: str = DEFAULT_SOURCE,
    level: str | None = None,
    delay: float = 0.5,
    force_refresh: bool = False,
    skip_details: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Scrape CityU Master Class Schedule (live or offline HTML) and optionally save JSON.

    Args:
        term: CityU Banweb term code (e.g. `"202702"`).
        subjects: Optional list of subject codes (e.g. `["CS", "GE"]`).
        output_path: Optional path to write the canonical catalog JSON.
        cookie / cookie_file: Optional Banweb cookie (only required for `source="hwscrssh"`).
        cache_dir: Resumable HTML cache root (`raw_html_<term>` and `detail_html_<term>`).
        from_html_dir: Offline mode directory/file containing saved Banweb HTML.
        detail_html_dir: Optional separate offline directory for detail HTML files.
        semester: Optional semester label override.
        source: `"bwckschd"` (default, zero-login public schedule) or `"hwscrssh"` (legacy AIMS).
        delay: Polite delay in seconds between live HTTP requests.
        force_refresh: Ignore cached HTML and re-fetch.
        skip_details: Skip per-course/per-CRN detail page fetches.
        verbose: Print progress messages.
    """
    out_path = Path(output_path) if output_path is not None else None

    # Offline workflow (auto-detects both bwckschd and hwscrssh)
    if from_html_dir is not None:
        catalog = parse_html_directory(
            from_html_dir,
            term=term,
            semester=semester,
            detail_dir=detail_html_dir,
        )
        if level:
            catalog = build_catalog_payload(
                _filter_courses_by_level(catalog.get("courses", []), level),
                term=catalog["term"],
                semester=catalog["semester"],
            )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return catalog

    if source not in ("bwckschd", "hwscrssh"):
        raise ValueError(f"Unsupported source {source!r}; expected 'bwckschd' or 'hwscrssh'.")

    cache_root = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_ROOT
    raw_dir = cache_root / f"raw_html_{term}"
    detail_cache_dir = cache_root / f"detail_html_{term}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    detail_cache_dir.mkdir(parents=True, exist_ok=True)

    resolved_cookie = resolve_banweb_cookie(cookie=cookie, cookie_file=cookie_file)
    client = _BanwebClient(cookie=resolved_cookie)

    if subjects:
        subject_list = [s.strip().upper() for s in subjects if s.strip()]
    elif source == "bwckschd":
        discovered: list[str] = []
        try:
            discovered = client.fetch_bwckschd_subjects(term=term)
        except Exception:
            discovered = []
        subject_list = discovered if discovered else list(FALLBACK_SUBJECTS)
    else:
        subject_list = list(FALLBACK_SUBJECTS)

    courses_by_code: dict[str, dict[str, Any]] = {}

    if out_path is not None and out_path.exists() and not force_refresh:
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and str(existing.get("term")) == str(term):
                for item in existing.get("courses", []):
                    code = str(item.get("full_code", "")).strip().upper()
                    if code:
                        courses_by_code[code] = item
        except (OSError, ValueError):
            pass

    # Stage 1: Fetch / parse subject overview pages
    for subj in subject_list:
        cache_file = raw_dir / f"{subj}.html"
        if not force_refresh and cache_file.exists() and cache_file.stat().st_size > 200:
            ov_html = cache_file.read_text(encoding="utf-8", errors="replace")
        else:
            if source == "bwckschd":
                ov_html = client.fetch_bwckschd_overview(term=term, subject=subj)
            else:
                ov_html = client.fetch_hwscrssh_overview(term=term, subject=subj)
            cache_file.write_text(ov_html, encoding="utf-8")
            if delay > 0:
                time.sleep(delay)

        for course in parse_overview_html(ov_html, term=term):
            code = course["full_code"]
            if code in courses_by_code and not force_refresh:
                prev = courses_by_code[code]
                if not course.get("sections") and prev.get("sections"):
                    course["sections"] = prev["sections"]
                    course["prerequisites"] = prev.get("prerequisites", "")
                    course["exclusive_courses"] = prev.get("exclusive_courses", "")
                elif course.get("sections") and prev.get("sections"):
                    _merge_detail_into_course(course, {
                        "prerequisites": prev.get("prerequisites", ""),
                        "exclusive_courses": prev.get("exclusive_courses", ""),
                        "sections": prev["sections"],
                    })
            courses_by_code[code] = course

    sorted_courses = sorted(courses_by_code.values(), key=lambda c: c["full_code"])
    if level:
        sorted_courses = _filter_courses_by_level(sorted_courses, level)
    if verbose:
        print(
            f"[{source}] Identified {len(sorted_courses)} courses for term {term}.",
            file=sys.stderr,
        )

    # Stage 2: Fetch / parse detail pages
    session_expired = False
    if not skip_details:
        if source == "bwckschd":
            for idx, course in enumerate(sorted_courses, 1):
                for sec in course.get("sections", []):
                    crn = str(sec.get("crn", "")).strip()
                    if not crn:
                        continue
                    # Skip if already enriched with capacity/seats and not force_refresh
                    if not force_refresh and sec.get("cap", 0) > 0:
                        continue

                    detail_cache = detail_cache_dir / f"{crn}.html"
                    if not force_refresh and detail_cache.exists() and detail_cache.stat().st_size > 200:
                        det_html = detail_cache.read_text(encoding="utf-8", errors="replace")
                    else:
                        det_html = client.fetch_bwckschd_detail(term=term, crn=crn)
                        detail_cache.write_text(det_html, encoding="utf-8")
                        if delay > 0:
                            time.sleep(delay)

                    detail_data = parse_detail_html(det_html)
                    _merge_detail_into_course(course, detail_data)

                if verbose:
                    print(
                        f"[{idx}/{len(sorted_courses)}] {course['full_code']}: "
                        f"{len(course.get('sections', []))} sections",
                        file=sys.stderr,
                    )
                if out_path is not None and idx % 20 == 0:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    payload = build_catalog_payload(sorted_courses, term=term, semester=semester)
                    out_path.write_text(
                        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
        else:
            for idx, course in enumerate(sorted_courses, 1):
                if course.get("sections") and not force_refresh:
                    continue

                code = course["full_code"]
                detail_cache = detail_cache_dir / f"{code}.html"

                if not force_refresh and detail_cache.exists() and detail_cache.stat().st_size > 200:
                    det_html = detail_cache.read_text(encoding="utf-8", errors="replace")
                else:
                    url = course.get("section_detail_url", "")
                    if not url:
                        continue
                    det_html = client.fetch_hwscrssh_detail(url)
                    if is_banweb_session_expired(det_html):
                        if verbose:
                            print(
                                f"[Warning] Banweb session expired while fetching {code}. "
                                f"Refresh your cookie (--cookie / --cookie-file / {COOKIE_ENV_VAR}) "
                                "or use public --source bwckschd.",
                                file=sys.stderr,
                            )
                        session_expired = True
                        break
                    detail_cache.write_text(det_html, encoding="utf-8")
                    if delay > 0:
                        time.sleep(delay)

                detail_data = parse_detail_html(det_html)
                _merge_detail_into_course(course, detail_data)

                if verbose:
                    print(
                        f"[{idx}/{len(sorted_courses)}] {code}: "
                        f"{len(detail_data['sections'])} sections",
                        file=sys.stderr,
                    )
                if out_path is not None and idx % 20 == 0:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    payload = build_catalog_payload(sorted_courses, term=term, semester=semester)
                    out_path.write_text(
                        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )

    catalog = build_catalog_payload(sorted_courses, term=term, semester=semester)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if verbose:
            done_courses = sum(1 for c in sorted_courses if c.get("sections"))
            total_secs = sum(len(c.get("sections", [])) for c in sorted_courses)
            status_msg = "Partial save (session expired)" if session_expired else "Scrape complete"
            print(
                f"{status_msg}: {done_courses}/{len(sorted_courses)} courses with sections, "
                f"{total_secs} total CRNs -> {out_path.resolve()}",
                file=sys.stderr,
            )

    return catalog


def refresh_crn_catalog(
    term: str = DEFAULT_TERM,
    subjects: list[str] | None = None,
    output_path: str | Path | None = None,
    source: str = DEFAULT_SOURCE,
    skip_details: bool = False,
    level: str | None = None,
    cookie: str | None = None,
    cookie_file: str | Path | None = None,
    cache_dir: str | Path | None = None,
    semester: str | None = None,
    delay: float = 0.5,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Programmatic, MCP-safe catalog refresh wrapper returning a compact summary dict.

    Never writes to stdout and never calls `sys.exit`.
    """
    target_out = Path(output_path) if output_path is not None else DEFAULT_CATALOG_PATH
    try:
        catalog = scrape_catalog(
            term=term,
            subjects=subjects,
            output_path=target_out,
            cookie=cookie,
            cookie_file=cookie_file,
            cache_dir=cache_dir,
            semester=semester,
            source=source,
            level=level,
            delay=delay,
            force_refresh=force_refresh,
            skip_details=skip_details,
            verbose=False,
        )
    except Exception as exc:
        return {
            "ok": False,
            "term": str(term),
            "semester": semester or term_to_semester_label(term),
            "source": source,
            "output_path": str(target_out),
            "valid": False,
            "total_courses": 0,
            "courses_with_sections": 0,
            "total_sections": 0,
            "total_meetings": 0,
            "subjects": [],
            "subject_count": 0,
            "errors": [f"Catalog refresh failed: {exc}"],
            "warnings": [],
        }

    report = validate_catalog_data(catalog)
    stats = report["stats"]
    return {
        "ok": True,
        "term": catalog["term"],
        "semester": catalog["semester"],
        "source": source,
        "output_path": str(target_out.resolve()),
        "valid": report["valid"],
        "total_courses": stats["total_courses"],
        "courses_with_sections": stats["courses_with_sections"],
        "total_sections": stats["total_sections"],
        "total_meetings": stats["total_meetings"],
        "subjects": stats["subjects"],
        "subject_count": stats["subject_count"],
        "errors": report["errors"],
        "warnings": report["warnings"],
    }


# ---------------------------------------------------------------------------
# Schema & Catalog Validation + Status Check
# ---------------------------------------------------------------------------


def _is_valid_avail_value(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    if isinstance(val, str):
        s = val.strip()
        if _FULL_STR_RE.fullmatch(s) or re.fullmatch(r"-?\d+", s):
            return True
    return False


def validate_catalog_data(data: Any) -> dict[str, Any]:
    """Validate a catalog dict against the exact `courses_with_crn.json` & `catalog.py` schema.

    Returns:
        {
            "valid": bool,
            "errors": list[str],
            "warnings": list[str],
            "stats": {
                "term": str,
                "semester": str,
                "total_courses": int,
                "courses_with_sections": int,
                "total_sections": int,
                "total_meetings": int,
                "subjects": list[str],
                "subject_count": int,
            },
        }
    """
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {
        "term": "",
        "semester": "",
        "total_courses": 0,
        "courses_with_sections": 0,
        "total_sections": 0,
        "total_meetings": 0,
        "subjects": [],
        "subject_count": 0,
    }

    if not isinstance(data, dict):
        errors.append(f"Top-level catalog must be a JSON object (dict), got {type(data).__name__}.")
        return {"valid": False, "errors": errors, "warnings": warnings, "stats": stats}

    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in data:
            errors.append(f"Missing top-level key: '{key}'.")

    term = data.get("term")
    semester = data.get("semester")
    total_courses = data.get("total_courses")
    courses = data.get("courses")

    if term is not None and not isinstance(term, str):
        errors.append(f"Top-level 'term' must be str, got {type(term).__name__}.")
    else:
        stats["term"] = str(term or "")

    if semester is not None and not isinstance(semester, str):
        errors.append(f"Top-level 'semester' must be str, got {type(semester).__name__}.")
    else:
        stats["semester"] = str(semester or "")

    if not isinstance(courses, list):
        errors.append(f"Top-level 'courses' must be a list, got {type(courses).__name__}.")
        return {"valid": False, "errors": errors, "warnings": warnings, "stats": stats}

    if not isinstance(total_courses, int) or isinstance(total_courses, bool):
        errors.append(f"Top-level 'total_courses' must be int, got {type(total_courses).__name__}.")
    elif total_courses != len(courses):
        errors.append(
            f"Top-level 'total_courses' ({total_courses}) != len(courses) ({len(courses)})."
        )

    if len(courses) == 0:
        errors.append("Catalog 'courses' list is empty.")

    seen_codes: set[str] = set()
    subjects: set[str] = set()
    courses_with_sections = 0
    total_sections = 0
    total_meetings = 0
    zero_sec_count = 0

    for c_idx, course in enumerate(courses):
        if not isinstance(course, dict):
            errors.append(f"courses[{c_idx}] must be dict, got {type(course).__name__}.")
            continue

        code = str(course.get("full_code", f"index:{c_idx}"))
        missing_c = [k for k in REQUIRED_COURSE_KEYS if k not in course]
        if missing_c:
            errors.append(f"Course {code} missing keys: {missing_c}.")
            continue

        full_code = course["full_code"]
        if not isinstance(full_code, str) or not full_code.strip():
            errors.append(f"courses[{c_idx}] has empty/non-str 'full_code'.")
        else:
            norm = full_code.strip().upper()
            if norm in seen_codes:
                errors.append(f"Duplicate course 'full_code': {norm}.")
            seen_codes.add(norm)

        subj = str(course.get("subject", "")).strip().upper()
        if subj:
            subjects.add(subj)

        credit = course["credit"]
        if isinstance(credit, bool) or not isinstance(credit, (int, float)) or credit < 0:
            errors.append(
                f"Course {code} 'credit' must be non-negative int/float, got {credit!r}."
            )

        if course["web_enabled"] not in ("Y", "N"):
            errors.append(
                f"Course {code} 'web_enabled' must be 'Y' or 'N', got {course['web_enabled']!r}."
            )
        if course["waitlist_avail"] not in ("Y", "N"):
            errors.append(
                f"Course {code} 'waitlist_avail' must be 'Y' or 'N', got {course['waitlist_avail']!r}."
            )
        if not _is_valid_avail_value(course["avail"]):
            errors.append(f"Course {code} 'avail' must be int or 'Full', got {course['avail']!r}.")
        if isinstance(course["cap"], bool) or not isinstance(course["cap"], int):
            errors.append(f"Course {code} 'cap' must be int, got {course['cap']!r}.")

        sections = course["sections"]
        if not isinstance(sections, list):
            errors.append(f"Course {code} 'sections' must be list.")
            continue

        if sections:
            courses_with_sections += 1
        else:
            zero_sec_count += 1

        for s_idx, sec in enumerate(sections):
            total_sections += 1
            if not isinstance(sec, dict):
                errors.append(f"Course {code} sections[{s_idx}] must be dict.")
                continue

            missing_s = [k for k in REQUIRED_SECTION_KEYS if k not in sec]
            if missing_s:
                errors.append(f"Course {code} section[{s_idx}] missing keys: {missing_s}.")
                continue

            if not isinstance(sec["crn"], str) or not sec["crn"].strip():
                errors.append(f"Course {code} section[{s_idx}] has invalid 'crn': {sec['crn']!r}.")
            if not _is_valid_avail_value(sec["avail"]):
                errors.append(f"Course {code} CRN {sec['crn']} 'avail' must be int or 'Full'.")
            if isinstance(sec["cap"], bool) or not isinstance(sec["cap"], int):
                errors.append(f"Course {code} CRN {sec['crn']} 'cap' must be int.")
            if not isinstance(sec["restrictions"], list):
                errors.append(f"Course {code} CRN {sec['crn']} 'restrictions' must be list.")

            meetings = sec["meetings"]
            if not isinstance(meetings, list):
                errors.append(f"Course {code} CRN {sec['crn']} 'meetings' must be list.")
                continue

            for m_idx, mtg in enumerate(meetings):
                total_meetings += 1
                if not isinstance(mtg, dict):
                    errors.append(
                        f"Course {code} CRN {sec['crn']} meetings[{m_idx}] must be dict."
                    )
                    continue
                missing_m = [k for k in REQUIRED_MEETING_KEYS if k not in mtg]
                if missing_m:
                    errors.append(
                        f"Course {code} CRN {sec['crn']} meetings[{m_idx}] missing keys: {missing_m}."
                    )
                    continue

                dow = mtg["day_of_week"]
                if isinstance(dow, bool) or not isinstance(dow, int) or not (0 <= dow <= 7):
                    errors.append(
                        f"Course {code} CRN {sec['crn']} meetings[{m_idx}] "
                        f"'day_of_week' must be int 0..7, got {dow!r}."
                    )
                elif dow > 0:
                    st = str(mtg["start_time"])
                    et = str(mtg["end_time"])
                    if not (_HHMM_RE.fullmatch(st) and _HHMM_RE.fullmatch(et)):
                        errors.append(
                            f"Course {code} CRN {sec['crn']} meetings[{m_idx}] "
                            f"invalid time range: {st!r} - {et!r}."
                        )

    if zero_sec_count > 0:
        warnings.append(f"{zero_sec_count} course(s) have 0 sections.")

    sorted_subjects = sorted(subjects)
    stats.update(
        {
            "total_courses": len(courses),
            "courses_with_sections": courses_with_sections,
            "total_sections": total_sections,
            "total_meetings": total_meetings,
            "subjects": sorted_subjects,
            "subject_count": len(sorted_subjects),
        }
    )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


def check_catalog_status(path: str | Path | None = None) -> dict[str, Any]:
    """Check existence, freshness, and schema validity of a CRN catalog JSON file.

    Safe to call from any working directory; never raises on missing/corrupt files.
    """
    target = Path(path) if path is not None else DEFAULT_CATALOG_PATH
    resolved_str = str(target.resolve()) if target.exists() else str(target)

    base_result: dict[str, Any] = {
        "exists": False,
        "path": resolved_str,
        "valid": False,
        "term": None,
        "semester": None,
        "total_courses": 0,
        "courses_with_sections": 0,
        "total_sections": 0,
        "total_meetings": 0,
        "subjects": [],
        "subject_count": 0,
        "file_size_bytes": 0,
        "last_modified": None,
        "errors": [],
        "warnings": [],
    }

    if not target.exists():
        base_result["errors"] = [f"Catalog file not found: {target}"]
        return base_result

    stat = target.stat()
    base_result["exists"] = True
    base_result["file_size_bytes"] = stat.st_size
    base_result["last_modified"] = datetime.fromtimestamp(
        stat.st_mtime, tz=timezone.utc
    ).isoformat()

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        base_result["errors"] = [f"Failed to read/parse JSON: {exc}"]
        return base_result

    report = validate_catalog_data(raw)
    stats = report["stats"]
    base_result.update(
        {
            "valid": report["valid"],
            "term": stats["term"] or None,
            "semester": stats["semester"] or None,
            "total_courses": stats["total_courses"],
            "courses_with_sections": stats["courses_with_sections"],
            "total_sections": stats["total_sections"],
            "total_meetings": stats["total_meetings"],
            "subjects": stats["subjects"],
            "subject_count": stats["subject_count"],
            "errors": report["errors"],
            "warnings": report["warnings"],
        }
    )
    return base_result


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or "python -m data_pipeline crn",
        description=(
            "Scrape or parse CityU Master Class Schedule (CRN) into courses_with_crn.json. "
            "Default live source uses public zero-login Banner Dynamic Schedule (bwckschd)."
        ),
    )
    parser.add_argument(
        "--term",
        default=DEFAULT_TERM,
        help=f"CityU Banweb term code (default: {DEFAULT_TERM}).",
    )
    parser.add_argument(
        "--semester",
        default=None,
        help="Optional semester label override (e.g. 'Semester B 2026/27').",
    )
    parser.add_argument(
        "--source",
        choices=("bwckschd", "hwscrssh"),
        default=DEFAULT_SOURCE,
        help=(
            "Live Banweb endpoint: 'bwckschd' (public zero-login Dynamic Schedule, default) "
            "or 'hwscrssh' (legacy AIMS Master Class Schedule requiring session cookie)."
        ),
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Subject codes to scrape (e.g. --subjects CS GE). Defaults to live subject discovery for bwckschd.",
    )
    parser.add_argument(
        "--level",
        default=None,
        help="Optional level filter (e.g. 'B' for Bachelor/UG only, 'P' for Postgraduate). Defaults to all levels.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=str(DEFAULT_CATALOG_PATH),
        help=f"Output catalog JSON path (default: {DEFAULT_CATALOG_PATH}).",
    )
    parser.add_argument(
        "--cookie",
        default=None,
        help=f"Banweb session cookie string (only needed for --source hwscrssh; or env {COOKIE_ENV_VAR}).",
    )
    parser.add_argument(
        "--cookie-file",
        default=None,
        help="Path to a text file containing the Banweb session cookie.",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE_ROOT),
        help=f"Cache directory root for raw/detail HTML (default: {DEFAULT_CACHE_ROOT}).",
    )
    parser.add_argument(
        "--from-html-dir",
        default=None,
        help="Offline mode: parse saved Banweb HTML files (bwckschd or hwscrssh) from this directory or file.",
    )
    parser.add_argument(
        "--detail-html-dir",
        default=None,
        help="Optional separate directory containing saved Banweb detail HTML files.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay in seconds between live HTTP requests (default: 0.5).",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Ignore cached HTML and re-fetch from Banweb.",
    )
    parser.add_argument(
        "--skip-details",
        action="store_true",
        help="Skip fetching per-course/per-CRN detail pages.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate the generated catalog and exit non-zero on schema errors.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress logs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    catalog = scrape_catalog(
        term=args.term,
        subjects=args.subjects,
        output_path=args.output,
        cookie=args.cookie,
        cookie_file=args.cookie_file,
        cache_dir=args.cache_dir,
        from_html_dir=args.from_html_dir,
        detail_html_dir=args.detail_html_dir,
        semester=args.semester,
        source=args.source,
        level=args.level,
        delay=args.delay,
        force_refresh=args.force_refresh,
        skip_details=args.skip_details,
        verbose=not args.quiet,
    )

    if args.validate:
        report = validate_catalog_data(catalog)
        if not report["valid"]:
            print(
                f"Validation failed with {len(report['errors'])} error(s):",
                file=sys.stderr,
            )
            for err in report["errors"][:20]:
                print(f"  - {err}", file=sys.stderr)
            return 1
        if not args.quiet:
            print(
                f"Validation passed: {report['stats']['total_courses']} courses, "
                f"{report['stats']['total_sections']} sections."
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Self-contained, privacy-safe CityU DegreeWorks audit parser and solver converter.

Parses CityU DegreeWorks audits from HTML, copy-pasted plain text, or JSON using
Python standard library only (zero mandatory third-party dependencies). Strips all
personal identifiers (names, student IDs, EIDs, emails, and academic averages/grades)
and converts remaining degree requirements into solver-ready slots compatible with
both ``attention_scheduler`` and ``csp_solver``.
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

AIMS_LOGIN_URL = "https://banweb.cityu.edu.hk/pls/PROD/twgkpswd_cityu.P_WWWLogin"
DEFAULT_OUTPUT_FILE = Path("degreeworks_audit.json")
DEFAULT_DEBUG_PORT = 9222

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CATALOG_PATH = _REPO_ROOT / "data" / "courses_with_crn.json"

# ---------------------------------------------------------------------------
# Course, requirement, and grade regular expressions
# ---------------------------------------------------------------------------

COURSE_CODE_RE = re.compile(r"\b([A-Z]{2,5})\s*(\d{4}[A-Z]?)\b")
COURSE_HREF_RE = re.compile(r"course\.htm\?([A-Z]{2,5})\s*(\d{4}[A-Z]?)\.htm", re.IGNORECASE)
AREA_RE = re.compile(r"\bArea\s+(\d+)\b", re.IGNORECASE)
CREDITS_RE = re.compile(
    r"(?:Required\s+)?(\d+(?:\.\d+)?)\s*Credit(?:s|\s*Units)?",
    re.IGNORECASE,
)
CLASSES_RE = re.compile(r"(\d+)\s*Class(?:es)?", re.IGNORECASE)
WILDCARD_RE = re.compile(
    r"\b([A-Z]{2,5})\s*(?:(\d)@{2,3}|@+|(\d{4})\s*[:\-]\s*(\d{4}))(?=$|\s|[,;.)])"
)

# Words that can precede a 4-digit number (e.g. "Year 2024", "Sem 2026")
# without being a CityU academic department subject code.
_NON_DEPT_WORDS = frozenset(
    {
        "AREA",
        "YEAR",
        "TERM",
        "SEM",
        "SEMA",
        "SEMB",
        "FALL",
        "SPRING",
        "SUMMER",
        "WINTER",
        "COHORT",
        "CATALOG",
        "TOTAL",
        "CRED",
        "CREDIT",
        "CREDITS",
        "UNIT",
        "UNITS",
        "PAGE",
        "DATE",
        "TIME",
        "FROM",
        "UNTIL",
        "THRU",
        "GRAD",
        "AUDIT",
        "SID",
        "EID",
        "ID",
        "CRN",
        "DEGREE",
        "MAJOR",
        "MINOR",
        "CLASS",
        "LEVEL",
        "HTTP",
        "HTTPS",
        "HTML",
        "UTF",
        "CSS",
        "AND",
        "OR",
        "NOT",
        "IN",
        "OF",
        "TO",
        "AT",
        "FOR",
        "WITH",
        "STILL",
        "NEED",
        "TAKE",
        "CHOOSE",
        "SELECT",
        "COURSE",
        "ELECTIVE",
        "OPTION",
        "BLOCK",
        "RULE",
        "MAX",
        "MIN",
        "OVER",
        "UNDER",
        "PASS",
        "FAIL",
        "NO",
        "YES",
        "THE",
        "ALL",
        "ANY",
        "ONE",
        "TWO",
        "THREE",
        "FOUR",
        "FIVE",
        "SIX",
        "PART",
        "GROUP",
        "ROOM",
        "BLDG",
    }
)

_COMPLETED_GRADES = frozenset(
    {
        "A+",
        "A",
        "A-",
        "B+",
        "B",
        "B-",
        "C+",
        "C",
        "C-",
        "D",
        "P",
        "PASS",
        "TR",
        "CR",
        "EX",
        "EXEMPT",
        "S",
        "SAT",
        "T",
        "TC",
    }
)
_IN_PROGRESS_GRADES = frozenset(
    {
        "IP",
        "REG",
        "INP",
        "IN-PROGRESS",
        "IN PROGRESS",
        "CURR",
        "CURRENT",
        "CUR",
    }
)
_IGNORED_GRADES = frozenset(
    {
        "F",
        "W",
        "WD",
        "WF",
        "WP",
        "X",
        "AU",
        "AUDIT",
        "NP",
        "FAIL",
        "U",
        "I",
        "INC",
        "NR",
    }
)
_ALL_GRADES = _COMPLETED_GRADES | _IN_PROGRESS_GRADES | _IGNORED_GRADES | frozenset({"NA"})

_MAJOR_NAME_TO_CODE: dict[str, str] = {
    "COMPUTER SCIENCE": "CSC",
    "BSC COMPUTER SCIENCE": "CSC",
    "BSC IN COMPUTER SCIENCE": "CSC",
    "BACHELOR OF SCIENCE IN COMPUTER SCIENCE": "CSC",
    "BSCCS": "CSC",
    "BSCCC": "CSC",
    "CSC1": "CSC",
    "CSC": "CSC",
    "DATA SCIENCE": "DSC",
    "BSC DATA SCIENCE": "DSC",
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
    "PUBLIC POLICY": "PIA",
    "SOCIAL WORK": "SW",
    "MEDIA AND COMMUNICATION": "COM",
    "CRIMINOLOGY": "CRM",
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

# Equivalence between canonical CityU college acronyms and Banweb 2-char college codes
_COLLEGE_BANWEB_ALIASES: dict[str, frozenset[str]] = {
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

# ---------------------------------------------------------------------------
# Privacy / PII scrubbing helpers
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_SID_8DIGIT_RE = re.compile(r"(?<!\d)\d{8}(?!\d)")
_AVG_SCORE_RE = re.compile(
    r"\b(?:overall\s+|institutional\s+|degree\s+|term\s+|cumulative\s+)?(?:c|s)?g"
    r"pa\b\s*[:=]?\s*\d*(?:\.\d+)?",
    re.IGNORECASE,
)
_LABELED_PII_RE = re.compile(
    r"\b(?:student\s+name|student\s+id|electronic\s+id|e-?mail|advisor|sid|eid|hkid|phone)"
    r"\s*[:=]\s*[^\n;|]+",
    re.IGNORECASE,
)
_PII_FORBIDDEN_KEYS = frozenset(
    {
        "student_name",
        "student_id",
        "sid",
        "eid",
        "electronic_id",
        "email",
        "advisor",
        "phone",
        "dob",
        "hkid",
        "grades",
        "overall_average",
    }
)


def scrub_pii_text(text: str) -> str:
    """Remove emails, 8-digit student IDs, EIDs, names, and academic averages."""
    if not text:
        return ""
    cleaned = _EMAIL_RE.sub("", text)
    cleaned = _LABELED_PII_RE.sub("", cleaned)
    cleaned = _AVG_SCORE_RE.sub("", cleaned)
    cleaned = _SID_8DIGIT_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip(" :-|,;")


def _is_forbidden_key(key: str) -> bool:
    kl = str(key).strip().lower()
    if kl in _PII_FORBIDDEN_KEYS:
        return True
    if kl in {"grade", "gpa", "cgpa", "sgpa", "overall_gpa", "degree_gpa"}:
        return True
    return False


# ---------------------------------------------------------------------------
# ProfileDict: JSON-serializable dict AND StudentProfile attribute-compatible
# ---------------------------------------------------------------------------


class ProfileDict(dict):
    """Dict matching ``data/student_profiles.json`` schema AND ``catalog.StudentProfile`` attributes.

    Because it subclasses ``dict``, ``json.dumps(profile)`` works natively and
    ``StudentProfile(**profile)`` succeeds cleanly. At the same time, attribute
    access (``profile.completed_courses``, ``profile.requirement_slots``, etc.)
    lets ``catalog.build_problem_slots(profile, catalog)`` consume it directly.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


# ---------------------------------------------------------------------------
# Course code & wildcard extraction
# ---------------------------------------------------------------------------


def _is_valid_dept(dept: str) -> bool:
    return bool(dept) and dept.isalpha() and 2 <= len(dept) <= 5 and dept not in _NON_DEPT_WORDS


def normalize_course_code(code: str) -> str | None:
    """Normalize a single course code like 'cs 4486' -> 'CS4486'."""
    m = COURSE_CODE_RE.search(str(code).upper())
    if not m:
        return None
    dept, num = m.group(1), m.group(2)
    if not _is_valid_dept(dept):
        return None
    return f"{dept}{num}"


def parse_courses_from_text(text: str) -> list[str]:
    """Extract course codes, expanding omitted-department shorthand like 'CS 4486 or 4487'."""
    if not text:
        return []
    target_text = text.split("Still needed:", 1)[1] if "Still needed:" in text else text
    # Strip academic year patterns like 2026/27 or 2023-2024 so years never become courses
    target_text = re.sub(r"\b(?:19|20)\d{2}\s*/\s*\d{2,4}\b", " ", target_text)
    target_text = re.sub(r"\b(?:19|20)\d{2}\s*-\s*(?:19|20)?\d{2,4}\b", " ", target_text)
    # Strip wildcard ranges like 3000:4999 (handled separately by extract_wildcard_patterns)
    target_text = re.sub(r"\b[A-Z]{2,5}\s*\d{4}\s*:\s*\d{4}\b", " ", target_text)

    courses: list[str] = []
    # Tokenize into connectors, full codes, bare 4-digit course numbers, or prose words.
    # Connectors MUST come before full_dept so "or 4487" / "and 4487" are never swallowed
    # as department "OR" / "AND".
    token_re = re.compile(
        r"(\bor\b|\band\b|[,;/&])"
        r"|([A-Z]{2,5})\s*(\d{4}[A-Z]?)"
        r"|(\d{4}[A-Z]?)"
        r"|([A-Za-z]+)",
        re.IGNORECASE,
    )
    current_dept: str | None = None
    allow_shorthand = False

    for m in token_re.finditer(target_text):
        connector, full_dept, full_num, bare_num, word = m.groups()
        if connector:
            # Connectors like 'or', ',', '/' preserve current_dept shorthand
            if current_dept:
                allow_shorthand = True
        elif full_dept and full_num:
            dept_u = full_dept.upper()
            num_u = full_num.upper()
            if _is_valid_dept(dept_u):
                current_dept = dept_u
                allow_shorthand = True
                courses.append(f"{dept_u}{num_u}")
            else:
                current_dept = None
                allow_shorthand = False
        elif bare_num:
            if current_dept and allow_shorthand:
                courses.append(f"{current_dept}{bare_num.upper()}")
                allow_shorthand = True
        elif word:
            wl = word.lower()
            if wl in {"except", "excluding", "not", "without"}:
                # Stop inheriting past exclusion clauses
                current_dept = None
                allow_shorthand = False
            elif wl in {"in", "from", "take", "either"}:
                allow_shorthand = False
            else:
                # Unrelated prose word breaks omitted-prefix chaining
                current_dept = None
                allow_shorthand = False

    return list(dict.fromkeys(courses))


def extract_wildcard_patterns(text: str) -> list[str]:
    """Extract DegreeWorks wildcard patterns like 'CS 3@@@', 'GE @', or 'CS 3000:4999'."""
    if not text:
        return []
    target_text = text.split("Still needed:", 1)[1] if "Still needed:" in text else text
    patterns: list[str] = []
    for m in WILDCARD_RE.finditer(target_text.upper()):
        dept = m.group(1)
        if not _is_valid_dept(dept):
            continue
        level_digit = m.group(2)
        range_lo = m.group(3)
        range_hi = m.group(4)
        if level_digit:
            patterns.append(f"{dept}{level_digit}*")
        elif range_lo and range_hi:
            patterns.append(f"{dept}{range_lo}:{range_hi}")
        else:
            patterns.append(f"{dept}*")
    return list(dict.fromkeys(patterns))


# ---------------------------------------------------------------------------
# Pure-stdlib HTML table & block extractor
# ---------------------------------------------------------------------------


def _clean_row_header_text(raw_text: str, p_texts: list[str] | None = None) -> str:
    """Clean a DegreeWorks <th scope='row'> label, preferring visible <p> text."""
    candidate = " ".join(p.strip() for p in (p_texts or []) if p.strip())
    if not candidate:
        candidate = raw_text
    # Strip Ellucian DegreeWorks visually-hidden screen-reader status phrases
    # (which may sit inside <p> directly glued onto the repeated visible title with no space).
    candidate = re.sub(
        r"When the in-progress classes are completed[^.\n]*\.?",
        " ",
        candidate,
        flags=re.IGNORECASE,
    )
    candidate = re.sub(
        r"\bRequirement is (?:not )?complete\.?(?=\s|[A-Z]|$)",
        " ",
        candidate,
        flags=re.IGNORECASE,
    )
    candidate = re.sub(
        r"\bNot complete(?=\s|[A-Z]|$)",
        " ",
        candidate,
        flags=re.IGNORECASE,
    )
    candidate = re.sub(
        r"\b(?:In[- ]?progress|Complete)\b\s*$",
        "",
        candidate,
        flags=re.IGNORECASE,
    )
    candidate = scrub_pii_text(re.sub(r"\s+", " ", candidate).strip(" :-|"))
    # Deduplicate immediately repeated phrase (e.g. "Choose 18 Credits... Choose 18 Credits...")
    words = candidate.split()
    if len(words) >= 2 and len(words) % 2 == 0:
        half = len(words) // 2
        if [w.lower() for w in words[:half]] == [w.lower() for w in words[half:]]:
            candidate = " ".join(words[:half])
    return candidate


class _DegreeWorksHTMLParser(HTMLParser):
    """Stdlib HTMLParser for both classic DegreeWorks tables and Ellucian React/MUI DOM.

    Extracts:
    - ``kv_pairs`` from ``<dt>``/``<dd>`` and ``<input id="degree|major|programme">``
    - ``rows`` with structured cell metadata, ``rowspan``-inherited ``row_header``,
      enclosing accordion ``block_title``, and ``course.htm?<CODE>.htm`` hrefs
    - ``lines`` (all block text) and ``non_table_lines`` (text outside tables)
    """

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
    _HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4"})
    _BLOCK_TAGS = frozenset(
        {
            "div",
            "p",
            "li",
            "tr",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "section",
            "article",
            "dt",
            "dd",
            "br",
            "header",
            "footer",
            "blockquote",
            "pre",
            "table",
            "thead",
            "tbody",
            "tfoot",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._table_stack: list[dict[str, Any]] = []
        self._in_row_stack: list[dict[str, Any]] = []
        self._current_cell: dict[str, Any] | None = None
        self._in_cell_p = False
        self._cell_p_buf: list[str] = []
        self._line_buf: list[str] = []

        # Accordion / block heading tracking (<h3 id="block-...">TITLE <span id="..._statusLabel">...)
        self._in_heading_tag: str | None = None
        self._heading_buf: list[str] = []
        self._status_span_depth = 0
        self._current_block_title = ""

        # <dt>/<dd> key-value header metadata tracking
        self._in_dt = False
        self._dt_buf: list[str] = []
        self._last_dt: str | None = None
        self._in_dd = False
        self._dd_buf: list[str] = []

        self.kv_pairs: list[tuple[str, str]] = []
        self.rows: list[dict[str, Any]] = []
        self.lines: list[str] = []
        self.non_table_lines: list[str] = []

    def _flush_line(self) -> None:
        if self._line_buf:
            text = re.sub(r"\s+", " ", "".join(self._line_buf)).strip()
            if text:
                self.lines.append(text)
                if not self._table_stack and not self._in_row_stack:
                    self.non_table_lines.append(text)
            self._line_buf.clear()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        attr_map = {k.lower(): (v or "") for k, v in attrs}
        role = attr_map.get("role", "").lower()
        cls = attr_map.get("class", "").lower()
        elem_id = attr_map.get("id", "")
        aria_label = attr_map.get("aria-label", "") or attr_map.get("title", "") or attr_map.get("alt", "")

        # <input id="degree" value="..."> metadata capture
        if t == "input":
            id_l = elem_id.lower()
            val = attr_map.get("value", "").strip()
            if val and id_l in {"degree", "major", "programme", "program", "college", "cohort"}:
                self.kv_pairs.append((id_l, val))

        # Course code hrefs inside <a href="...course.htm?CS3342.htm">
        if t == "a" and self._in_row_stack:
            href = attr_map.get("href", "")
            if href:
                for m_href in COURSE_HREF_RE.finditer(href):
                    dept_u, num_u = m_href.group(1).upper(), m_href.group(2).upper()
                    if _is_valid_dept(dept_u):
                        code = f"{dept_u}{num_u}"
                        self._in_row_stack[-1]["course_hrefs"].append(code)
                        if self._current_cell is not None:
                            self._current_cell["course_hrefs"].append(code)

        if t in self._BLOCK_TAGS:
            self._flush_line()

        # Heading / accordion block title capture
        if t in self._HEADING_TAGS and not self._in_row_stack:
            self._in_heading_tag = t
            self._heading_buf = []
        elif self._in_heading_tag and t == "span" and elem_id.lower().endswith("_statuslabel"):
            self._status_span_depth += 1

        # <dt> / <dd> metadata capture
        if t == "dt":
            self._in_dt = True
            self._dt_buf = []
        elif t == "dd":
            self._in_dd = True
            self._dd_buf = []

        # Table & rowspan state stack
        if t == "table" or role == "table":
            self._table_stack.append(
                {
                    "tag": t,
                    "block_title": self._current_block_title,
                    "rowspan_label": None,
                    "rowspan_remaining": 0,
                }
            )

        is_row = t == "tr" or role == "row"
        is_cell = t in {"td", "th"} or role in {"cell", "gridcell", "columnheader", "rowheader"}

        if is_row:
            block_title = (
                self._table_stack[-1]["block_title"]
                if self._table_stack
                else self._current_block_title
            )
            self._in_row_stack.append(
                {
                    "tag": t,
                    "cells": [],
                    "cell_objs": [],
                    "status_hints": [],
                    "raw_parts": [],
                    "course_hrefs": [],
                    "block_title": block_title,
                }
            )
        elif is_cell and self._in_row_stack:
            if self._current_cell is not None:
                self._finish_cell()
            scope = attr_map.get("scope", "").lower()
            if role == "rowheader" and not scope:
                scope = "row"
            try:
                rowspan = max(1, int(attr_map.get("rowspan") or "1"))
            except ValueError:
                rowspan = 1
            try:
                colspan = max(1, int(attr_map.get("colspan") or "1"))
            except ValueError:
                colspan = 1
            self._current_cell = {
                "tag": t,
                "scope": scope,
                "rowspan": rowspan,
                "colspan": colspan,
                "buf": [],
                "p_texts": [],
                "course_hrefs": [],
            }
            self._in_cell_p = False
            self._cell_p_buf = []
        elif t == "p" and self._current_cell is not None:
            self._in_cell_p = True
            self._cell_p_buf = []

        # Capture accessibility status hints (common in DegreeWorks Responsive UI icons)
        if aria_label:
            al_l = aria_label.lower()
            if any(k in al_l for k in ("in-progress", "in progress", "complete", "not complete")):
                if self._in_row_stack:
                    self._in_row_stack[-1]["status_hints"].append(aria_label.strip())
        if cls and self._in_row_stack:
            if "in-progress" in cls or "inprogress" in cls:
                self._in_row_stack[-1]["status_hints"].append("in-progress")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return

        if t == "span" and self._status_span_depth > 0:
            self._status_span_depth -= 1
        elif self._in_heading_tag and t == self._in_heading_tag:
            heading_text = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            if heading_text:
                self._current_block_title = heading_text
            self._in_heading_tag = None
            self._heading_buf = []
            self._status_span_depth = 0

        if t == "dt" and self._in_dt:
            dt_text = re.sub(r"\s+", " ", "".join(self._dt_buf)).strip()
            self._last_dt = dt_text or None
            self._in_dt = False
            self._dt_buf = []
        elif t == "dd" and self._in_dd:
            dd_text = re.sub(r"\s+", " ", "".join(self._dd_buf)).strip()
            if self._last_dt and dd_text:
                self.kv_pairs.append((self._last_dt, dd_text))
                self._last_dt = None
            self._in_dd = False
            self._dd_buf = []

        if t == "p" and self._in_cell_p and self._current_cell is not None:
            p_text = re.sub(r"\s+", " ", "".join(self._cell_p_buf)).strip()
            if p_text:
                self._current_cell["p_texts"].append(p_text)
            self._in_cell_p = False
            self._cell_p_buf = []

        if t in {"td", "th"} and self._current_cell is not None:
            self._finish_cell()
        elif self._current_cell is not None and self._current_cell["tag"] == t and t not in {"td", "th"}:
            self._finish_cell()

        if t == "tr" and self._in_row_stack:
            if self._current_cell is not None:
                self._finish_cell()
            row = self._in_row_stack.pop()
            self._record_row(row)
        elif self._in_row_stack and self._in_row_stack[-1]["tag"] == t and t != "tr":
            if self._current_cell is not None:
                self._finish_cell()
            row = self._in_row_stack.pop()
            self._record_row(row)

        if self._table_stack and self._table_stack[-1]["tag"] == t:
            self._table_stack.pop()

        if t in self._BLOCK_TAGS:
            self._flush_line()

    def _finish_cell(self) -> None:
        if self._current_cell is None:
            return
        if self._in_cell_p:
            p_text = re.sub(r"\s+", " ", "".join(self._cell_p_buf)).strip()
            if p_text:
                self._current_cell["p_texts"].append(p_text)
            self._in_cell_p = False
            self._cell_p_buf = []

        cell_text = re.sub(r"\s+", " ", "".join(self._current_cell["buf"])).strip()
        cell_obj = {
            "tag": self._current_cell["tag"],
            "scope": self._current_cell["scope"],
            "rowspan": self._current_cell["rowspan"],
            "colspan": self._current_cell["colspan"],
            "text": cell_text,
            "p_texts": list(self._current_cell["p_texts"]),
            "course_hrefs": list(dict.fromkeys(self._current_cell["course_hrefs"])),
        }
        if self._in_row_stack:
            self._in_row_stack[-1]["cells"].append(cell_text)
            self._in_row_stack[-1]["cell_objs"].append(cell_obj)
        self._current_cell = None

    def _record_row(self, row: dict[str, Any]) -> None:
        cell_objs: list[dict[str, Any]] = row["cell_objs"]
        row_header = ""

        # Check for <th scope="row"> (with optional rowspan) in this row
        th_row_cell = next(
            (c for c in cell_objs if c["tag"] == "th" and c["scope"] == "row"),
            None,
        )
        if th_row_cell is not None:
            row_header = _clean_row_header_text(th_row_cell["text"], th_row_cell["p_texts"])
            if self._table_stack:
                tbl = self._table_stack[-1]
                if th_row_cell["rowspan"] > 1:
                    tbl["rowspan_label"] = row_header
                    tbl["rowspan_remaining"] = th_row_cell["rowspan"] - 1
                else:
                    tbl["rowspan_label"] = None
                    tbl["rowspan_remaining"] = 0
        elif self._table_stack:
            tbl = self._table_stack[-1]
            # Inherit active rowspan requirement label onto continuation rows (e.g. Still needed:)
            if tbl["rowspan_remaining"] > 0:
                row_header = tbl["rowspan_label"] or ""
                tbl["rowspan_remaining"] -= 1
                if tbl["rowspan_remaining"] == 0:
                    tbl["rowspan_label"] = None

        cells = [c for c in row["cells"] if c]
        full_text = " ".join(cells) if cells else re.sub(r"\s+", " ", "".join(row["raw_parts"])).strip()
        if full_text:
            self.rows.append(
                {
                    "cells": cells,
                    "cell_objs": cell_objs,
                    "text": full_text,
                    "status_hints": row["status_hints"],
                    "row_header": row_header,
                    "block_title": row.get("block_title", ""),
                    "course_hrefs": list(dict.fromkeys(row.get("course_hrefs", []))),
                }
            )
            self.lines.append(full_text)

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        cleaned = data.replace("\xa0", " ")
        if not cleaned.strip():
            if self._current_cell is not None:
                self._current_cell["buf"].append(" ")
                if self._in_cell_p:
                    self._cell_p_buf.append(" ")
            if self._line_buf:
                self._line_buf.append(" ")
            if self._in_heading_tag and self._status_span_depth == 0:
                self._heading_buf.append(" ")
            if self._in_dt:
                self._dt_buf.append(" ")
            if self._in_dd:
                self._dd_buf.append(" ")
            return

        if self._in_heading_tag and self._status_span_depth == 0:
            self._heading_buf.append(cleaned)
        if self._in_dt:
            self._dt_buf.append(cleaned)
        if self._in_dd:
            self._dd_buf.append(cleaned)

        if self._current_cell is not None:
            self._current_cell["buf"].append(cleaned)
            if self._in_cell_p:
                self._cell_p_buf.append(cleaned)
        elif self._in_row_stack:
            self._in_row_stack[-1]["raw_parts"].append(cleaned)
        self._line_buf.append(cleaned)

    def close(self) -> None:
        super().close()
        if self._current_cell is not None:
            self._finish_cell()
        while self._in_row_stack:
            self._record_row(self._in_row_stack.pop())
        self._flush_line()


# ---------------------------------------------------------------------------
# Metadata & course/requirement parsing helpers
# ---------------------------------------------------------------------------


def normalize_major(raw_major: str | None) -> str | None:
    """Normalize a CityU major name/code (mapping known names, passing through codes & unknown majors)."""
    if not raw_major:
        return None
    cleaned = scrub_pii_text(str(raw_major))
    # Trim trailing metadata labels that may sit on the same line
    cleaned = re.split(
        r"\b(?:cohort|catalog(?:ue)?|credits?|minor|college|degree|level|standing|term|classification)\b",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    # Capture an explicit parenthetical code like "(CSC)" or "(AC)" before expanding parens
    paren_codes = [
        m.group(1).strip().upper()
        for m in re.finditer(r"\(([A-Za-z]{2,5}\d?)\)", cleaned)
        if m.group(1).strip().upper() not in {"HONS", "HON", "BSC", "BENG", "BBA", "BA", "LLB", "BVM"}
    ]
    cleaned_no_parens = re.sub(r"\([^)]*\)", " ", cleaned)
    cleaned_no_parens = re.sub(r"\s+", " ", cleaned_no_parens).strip(" :-|,;/")
    cleaned_full = re.sub(r"\([^)]*\)", lambda m: f" {m.group(0)[1:-1]} ", cleaned)
    cleaned_full = re.sub(r"\s+", " ", cleaned_full).strip(" :-|,;/")

    if not cleaned_full:
        return None

    upper_full = cleaned_full.upper()
    upper_core = cleaned_no_parens.upper() if cleaned_no_parens else upper_full

    # 1. Exact known name or code match
    if upper_core in _MAJOR_NAME_TO_CODE:
        return _MAJOR_NAME_TO_CODE[upper_core]
    if upper_full in _MAJOR_NAME_TO_CODE:
        return _MAJOR_NAME_TO_CODE[upper_full]

    # 2. Already a short uppercase major code (e.g. AC, EE, IS, MKT, PHY, LW, FIN2, D005)
    if re.fullmatch(r"[A-Z]{2,5}\d?", upper_full) or re.fullmatch(r"[A-Z]\d{3}", upper_full):
        return upper_full

    # 3. Known full CityU major name inside a degree phrase (e.g. "BEng in Electrical Engineering")
    for name, code in sorted(_MAJOR_NAME_TO_CODE.items(), key=lambda kv: -len(kv[0])):
        if len(name) >= 4 or name == "LAW":
            if re.search(rf"\b{re.escape(name)}\b", upper_core):
                return code

    # 4. Explicit parenthetical code like "Some Custom Programme (ABC)"
    if paren_codes:
        return _MAJOR_NAME_TO_CODE.get(paren_codes[-1], paren_codes[-1])

    # 5. Unknown major passthrough (never reject or coerce to CSC!)
    return cleaned_no_parens or cleaned_full


_normalize_major = normalize_major


def normalize_college(raw_college: str | None) -> str | None:
    """Normalize a CityU college/school name or code (passing through short codes & unknown names)."""
    if not raw_college:
        return None
    cleaned = scrub_pii_text(str(raw_college))
    cleaned = re.split(
        r"\b(?:cohort|catalog(?:ue)?|credits?|major|minor|degree|level|standing|term|classification)\b",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cleaned = re.sub(r"\([^)]*\)", lambda m: f" {m.group(0)[1:-1]} ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" :-|,;/")
    if not cleaned:
        return None

    upper = cleaned.upper()
    if upper in _COLLEGE_NAME_TO_CODE:
        return _COLLEGE_NAME_TO_CODE[upper]

    # Already a short uppercase college code (e.g. CC, CB, CENG, CLASS, CSCI, SLW, SCM, SEE, JCC, EG)
    if re.fullmatch(r"[A-Z]{2,5}\d?", upper) or re.fullmatch(r"[A-Z]\d", upper):
        return upper

    for name, code in sorted(_COLLEGE_NAME_TO_CODE.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(name)}\b", upper):
            return code

    return cleaned


_normalize_college = normalize_college


def _extract_metadata(
    lines: list[str],
    rows: list[dict[str, Any]] | None = None,
    kv_pairs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Extract academic-only header metadata (major, college, cohort, credit totals)."""
    major: str | None = None
    college: str | None = None
    cohort: int | None = None
    credits_applied: float | None = None
    credits_required: float | None = None
    max_credits: float | None = None
    degree_fallback: str | None = None

    def _consume_kv(raw_label: str, raw_val: str) -> None:
        nonlocal major, college, cohort, credits_applied, credits_required, max_credits, degree_fallback
        label = raw_label.strip().lower().rstrip(":")
        val = raw_val.strip()
        if not val:
            return
        # Explicitly skip PII labels (never read into any academic field)
        if label in {
            "student id",
            "id",
            "sid",
            "name",
            "student name",
            "email",
            "e-mail",
            "eid",
            "electronic id",
            "advisor",
            "advisors",
            "cgpa",
            "gpa",
            "sgpa",
            "overall gpa",
        }:
            return
        if major is None and label in {"major", "major 1", "programme", "program", "major / programme"}:
            major = _normalize_major(val)
        elif label == "degree" and degree_fallback is None:
            degree_fallback = val
        elif college is None and label in {"college", "college / school", "school"}:
            college = normalize_college(val)
        elif cohort is None and label in {
            "cohort",
            "catalog year",
            "catalogue year",
            "catalog term",
            "admission year",
            "entry year",
        }:
            m_yr = re.search(r"\b(20\d{2})\b", val)
            if m_yr:
                cohort = int(m_yr.group(1))
        elif credits_applied is None and label in {
            "credits applied",
            "credit units applied",
            "applied credits",
            "earned credits",
        }:
            m_num = re.search(r"(\d+(?:\.\d+)?)", val)
            if m_num:
                credits_applied = float(m_num.group(1))
        elif credits_required is None and label in {
            "credits required",
            "credit units required",
            "minimum credits required",
            "required credits",
        }:
            m_num = re.search(r"(\d+(?:\.\d+)?)", val)
            if m_num:
                credits_required = float(m_num.group(1))
        elif max_credits is None and label in {
            "max credits",
            "maximum credits",
            "max credits permitted",
            "maximum credits permitted",
            "maximum credit units",
        }:
            m_num = re.search(r"(\d+(?:\.\d+)?)", val)
            if m_num:
                max_credits = float(m_num.group(1))

    # 1a. Inspect <dt>/<dd> and <input id="degree"> pairs first (Ellucian React/MUI DOM)
    for k, v in kv_pairs or []:
        _consume_kv(k, v)

    # 1b. Inspect structured key-value table cells (e.g. <th>Major</th><td>CSC</td>)
    for row in rows or []:
        cells = row.get("cells") or []
        for idx in range(len(cells) - 1):
            _consume_kv(cells[idx], cells[idx + 1])

    full_text = "\n".join(lines)

    # 2. Fallback regexes over full text
    if major is None:
        m_maj = re.search(
            r"\b(?:Major(?:\s+1)?|Programme|Program)\s*[:\-]\s*([^\n;|]+)",
            full_text,
            re.IGNORECASE,
        )
        if m_maj:
            major = _normalize_major(m_maj.group(1))
    if major is None and degree_fallback:
        cand_maj = _normalize_major(degree_fallback)
        if cand_maj and cand_maj in _MAJOR_NAME_TO_CODE.values():
            major = cand_maj
    if major is None:
        m_deg = re.search(
            r"\b(?:BSc|BEng|BBA|BA|LLB|BVM)\s+(?:in\s+)?([A-Za-z &/]+)",
            full_text,
            re.IGNORECASE,
        )
        if m_deg:
            major = _normalize_major(m_deg.group(1))

    if college is None:
        m_col = re.search(r"\b(?:College(?:\s*/\s*School)?|School)\s*[:\-]\s*([^\n;|]+)", full_text, re.IGNORECASE)
        if m_col:
            college = normalize_college(m_col.group(1))

    if cohort is None:
        m_coh = re.search(
            r"\b(?:Cohort|Catalog(?:ue)?\s*(?:Year|Term)|Admission\s*Year|Entry\s*Year)\s*[:\-]?\s*"
            r"(?:Sem(?:ester)?\s*[ABST]\s*)?(20\d{2})\b",
            full_text,
            re.IGNORECASE,
        )
        if m_coh:
            cohort = int(m_coh.group(1))

    if credits_applied is None:
        m_app = re.search(
            r"\b(?:Credit(?:s|\s*Units)?\s*Applied|Applied\s*Credit(?:s|\s*Units)?|Earned\s*Credits?)"
            r"\s*[:\-]?\s*(\d+(?:\.\d+)?)",
            full_text,
            re.IGNORECASE,
        )
        if m_app:
            credits_applied = float(m_app.group(1))

    if credits_required is None:
        m_req = re.search(
            r"\b(?:(?:Minimum\s+)?Credit(?:s|\s*Units)?\s*Required|Required\s*Credit(?:s|\s*Units)?)"
            r"\s*[:\-]?\s*(\d+(?:\.\d+)?)",
            full_text,
            re.IGNORECASE,
        )
        if m_req:
            credits_required = float(m_req.group(1))

    # Handle "Credits: 117 / 120" or "117 of 120 Credits"
    if credits_applied is None or credits_required is None:
        m_pair = re.search(
            r"(?:Credit(?:s|\s*Units)?\s*[:\-]?\s*)?(\d+(?:\.\d+)?)\s*(?:/|of)\s*(\d+(?:\.\d+)?)\s*Credit(?:s|\s*Units)?",
            full_text,
            re.IGNORECASE,
        )
        if m_pair:
            if credits_applied is None:
                credits_applied = float(m_pair.group(1))
            if credits_required is None:
                credits_required = float(m_pair.group(2))

    if max_credits is None:
        m_max = re.search(
            r"\bMax(?:imum)?\s*Credit(?:s|\s*Units)?(?:\s*Permitted)?\s*[:\-]?\s*(\d+(?:\.\d+)?)",
            full_text,
            re.IGNORECASE,
        )
        if m_max:
            max_credits = float(m_max.group(1))

    return {
        "major": major,
        "college": college,
        "cohort": cohort,
        "credits_applied": credits_applied,
        "credits_required": credits_required if credits_required is not None else 120.0,
        "max_credits": max_credits if max_credits is not None else 144.0,
    }


def _classify_grade(
    grade_token: str,
    *,
    has_paren_credits: bool = False,
    in_ip_section: bool = False,
) -> str | None:
    """Classify a DegreeWorks grade token (handling CityU 'NA' + '(3)' IP and 'B*' grades)."""
    g = grade_token.strip().upper()
    if not g:
        return None
    if g == "NA":
        return "in_progress" if (has_paren_credits or in_ip_section) else "ignored"
    # CityU DegreeWorks uses trailing '*' for 0-credit / adjusted grades (e.g. 'B*')
    g_base = g.rstrip("*")
    if g_base in _COMPLETED_GRADES:
        return "completed"
    if g_base in _IN_PROGRESS_GRADES:
        return "in_progress"
    if g_base in _IGNORED_GRADES:
        return "ignored"
    return None


def _is_excluded_section_name(name: str) -> bool:
    nl = name.strip().lower()
    return any(
        k in nl
        for k in ("excluded", "insufficient", "withdrawn", "failed", "not counted")
    )


def _is_in_progress_section_name(name: str) -> bool:
    nl = name.strip().lower()
    return any(
        k in nl
        for k in ("in-progress", "in progress", "currently registered", "courses in progress")
    )


def _extract_courses_from_html_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[str], list[str], float]:
    """Extract completed and in-progress course codes from structured HTML rows."""
    completed: list[str] = []
    in_progress: list[str] = []
    ignored: set[str] = set()
    summed_credits = 0.0
    seen_credit_codes: set[str] = set()

    current_section = "normal"

    for row in rows:
        text = row["text"]
        tl = text.lower()
        cells = row["cells"]
        cell_objs: list[dict[str, Any]] = row.get("cell_objs") or []
        hints = " ".join(row.get("status_hints", [])).lower()
        block_title = str(row.get("block_title") or "")

        if "still needed:" in tl:
            continue

        # Skip TR transfer-credit sub-rows ("Satisfied by: ...")
        if tl.startswith("satisfied by:") or any(
            c.strip().lower().startswith("satisfied by:") for c in cells[:2]
        ):
            continue

        # Respect enclosing accordion block title (e.g. <h3 id="block-...">Excluded</h3>)
        if block_title:
            if _is_excluded_section_name(block_title):
                continue
            row_in_ip_block = _is_in_progress_section_name(block_title)
        else:
            row_in_ip_block = False

        # Track inline section headings inside tables without accordion headers
        if len(cells) <= 2 and not COURSE_CODE_RE.search(text):
            if _is_excluded_section_name(tl):
                current_section = "ignored"
                continue
            if _is_in_progress_section_name(tl):
                current_section = "in_progress"
                continue
            if any(
                k in tl
                for k in (
                    "major requirements",
                    "gateway education",
                    "college requirements",
                    "core courses",
                    "elective",
                    "fallthrough",
                    "free electives",
                    "exceptions",
                )
            ):
                current_section = "normal"
                continue

        if current_section == "ignored" and not block_title:
            continue

        # Prefer non-row-header cells (<td>) so 6-col tables skip <th scope="row">
        # and read the actual Course column, while 5-col tables start at td[0].
        if cell_objs:
            data_cells = [
                c["text"]
                for c in cell_objs
                if not (c["tag"] == "th" and c["scope"] == "row") and c["text"]
            ]
            if not data_cells:
                data_cells = cells
        else:
            data_cells = cells

        # Skip column header rows (Course | Title | Grade | Credits | Term)
        if data_cells and data_cells[0].strip().lower() in {"course", "course code"}:
            continue

        # Find a course code in the first 1-2 data cells
        code: str | None = None
        code_cell_idx = -1
        for idx, cell in enumerate(data_cells[:2]):
            m_code = COURSE_CODE_RE.search(cell.upper())
            if m_code and _is_valid_dept(m_code.group(1)):
                if len(cell) <= 120:
                    code = f"{m_code.group(1)}{m_code.group(2)}"
                    code_cell_idx = idx
                    break

        if not code:
            continue

        # Inspect remaining cells for grade token and credits (order-independent)
        raw_grade: str | None = None
        row_credits: float | None = None
        has_paren_credits = False

        for cell in data_cells[code_cell_idx + 1 :]:
            c_strip = cell.strip()
            c_up = c_strip.upper()
            c_base = c_up.rstrip("*")
            if (c_up in _ALL_GRADES or c_base in _COMPLETED_GRADES or c_base in _IGNORED_GRADES) and raw_grade is None:
                raw_grade = c_up
                continue
            m_pcred = re.fullmatch(r"\((\d+(?:\.\d+)?)\)", c_strip)
            if m_pcred:
                has_paren_credits = True
                row_credits = float(m_pcred.group(1))
                continue
            m_cred = re.fullmatch(r"(\d+(?:\.\d+)?)(?:\s*cr(?:edits?)?)?", c_strip, re.IGNORECASE)
            if m_cred and row_credits is None:
                val = float(m_cred.group(1))
                if 0.0 <= val <= 18.0:
                    row_credits = val

        in_ip_ctx = row_in_ip_block or current_section == "in_progress"
        status: str | None = None
        if raw_grade is not None:
            status = _classify_grade(
                raw_grade,
                has_paren_credits=has_paren_credits,
                in_ip_section=in_ip_ctx,
            )

        if status is None:
            if "in-progress" in hints or "in progress" in hints or has_paren_credits:
                status = "in_progress"
            elif in_ip_ctx:
                status = "in_progress"
            elif "complete" in hints and "not complete" not in hints:
                status = "completed"

        if status == "completed":
            completed.append(code)
            if row_credits is not None and code not in seen_credit_codes:
                seen_credit_codes.add(code)
                summed_credits += row_credits
        elif status == "in_progress":
            in_progress.append(code)
        elif status == "ignored":
            ignored.add(code)

    completed_dedup = sorted(set(completed))
    completed_set = set(completed_dedup)
    in_progress_dedup = sorted(set(in_progress) - completed_set)
    return completed_dedup, in_progress_dedup, summed_credits


_INLINE_COURSE_GRADE_RE = re.compile(
    r"^(?:(?:Complete|In[- ]?Progress|Satisfied|✓|✔|●|•|-|\*)\s+)?"
    r"([A-Z]{2,5})\s*(\d{4}[A-Z]?)\b"
    r"(?P<rest>.*)$",
    re.IGNORECASE,
)

# Match a grade followed by credit value (e.g., "A- 3 Sem A 2023/24", "B* 0 Sem A", "NA (3) Sem B 2026/27")
_REST_GRADE_CRED_RE = re.compile(
    r"(?:^|\s)(?P<grade>(?:A\+|A-|A|B\+|B-|B|C\+|C-|C|D|P|S|F)\*?|PASS|TR|CR|EXEMPT|EX|SAT|TC|IP|REG|INP|IN-PROGRESS|NA|WD|WF|WP|AUDIT|AU|NP|FAIL|INC|NR|W|X)"
    r"\s+(?P<cred>\(\d+(?:\.\d+)?\)|\d+(?:\.\d+)?)"
    r"(?:\s+(?:Sem(?:ester)?|20\d{2}|Fall|Spring|Summer|Winter|Term|Credit|Cr|\d{6})|\s*$)",
    re.IGNORECASE,
)

# Match a standalone trailing grade token not preceded by Sem/Area/Part/etc.
_REST_TRAILING_GRADE_RE = re.compile(
    r"(?<!\bSem\s)(?<!\bSemester\s)(?<!\bArea\s)(?<!\bPart\s)(?<!\bGroup\s)(?<!\bStream\s)"
    r"\b(?P<grade>(?:A\+|A-|B\+|B-|C\+|C-)\*?|[ABCDPF]\*|PASS|TR|CR|EXEMPT|EX|IP|REG|INP|IN-PROGRESS|WD|WF|AU|NP|FAIL)\s*$",
    re.IGNORECASE,
)


def _extract_courses_from_lines(
    lines: list[str],
) -> tuple[list[str], list[str], float]:
    """Extract completed and in-progress courses from plain text / copy-pasted lines."""
    completed: list[str] = []
    in_progress: list[str] = []
    summed_credits = 0.0
    seen_credit_codes: set[str] = set()

    current_section = "normal"
    in_still_needed_continuation = False
    n = len(lines)
    i = 0

    while i < n:
        line = lines[i].strip()
        ll = line.lower()

        if not line:
            in_still_needed_continuation = False
            i += 1
            continue

        # Skip TR transfer-credit sub-rows ("Satisfied by: ...")
        if ll.startswith("satisfied by:"):
            i += 1
            continue

        # Never treat Still needed lines (or their 'or ...' continuations) as completed courses
        if "still needed:" in ll or ll.startswith("still needed"):
            in_still_needed_continuation = True
            i += 1
            continue
        if in_still_needed_continuation:
            if re.match(r"^(?:or|and)\b", ll) or re.match(r"^\d+\s*(?:credits?|class)", ll):
                i += 1
                continue
            in_still_needed_continuation = False

        # Explicit labeled summary lines (e.g. "Completed Courses: CS1302, MA1200")
        m_comp_list = re.match(
            r"^(?:completed(?:\s+courses?)?|courses?\s+completed)\s*[:\-]\s*(.+)$",
            line,
            re.IGNORECASE,
        )
        if m_comp_list:
            for code in parse_courses_from_text(m_comp_list.group(1)):
                completed.append(code)
            i += 1
            continue

        m_ip_list = re.match(
            r"^(?:in[- ]?progress(?:\s+courses?)?|currently\s+registered(?:\s+courses?)?|registered\s+courses?)\s*[:\-]\s*(.+)$",
            line,
            re.IGNORECASE,
        )
        if m_ip_list:
            for code in parse_courses_from_text(m_ip_list.group(1)):
                in_progress.append(code)
            i += 1
            continue

        # Section headers
        if len(line) <= 80 and not COURSE_CODE_RE.search(line):
            if _is_excluded_section_name(ll):
                current_section = "ignored"
                i += 1
                continue
            if _is_in_progress_section_name(ll):
                current_section = "in_progress"
                i += 1
                continue
            if any(
                k in ll
                for k in (
                    "completed courses",
                    "courses completed",
                )
            ):
                current_section = "completed"
                i += 1
                continue
            if any(
                k in ll
                for k in (
                    "major requirements",
                    "gateway education",
                    "college requirements",
                    "core requirements",
                    "electives",
                    "exceptions",
                    "fallthrough",
                )
            ):
                current_section = "normal"
                i += 1
                continue

        if current_section == "ignored":
            i += 1
            continue

        m_line = _INLINE_COURSE_GRADE_RE.match(line)
        if m_line:
            dept = m_line.group(1).upper()
            num = m_line.group(2).upper()
            if _is_valid_dept(dept):
                code = f"{dept}{num}"
                rest = m_line.group("rest").strip()

                # Skip lines that are clearly requirement rules (e.g. "CS 4486 or 4487")
                if re.search(r"\bor\s+(?:[A-Z]{2,5}\s*)?\d{4}", rest, re.IGNORECASE):
                    i += 1
                    continue

                status: str | None = None
                row_credits: float | None = None
                in_ip_ctx = current_section == "in_progress"

                # Case A: grade + credit on the same line
                m_gc = _REST_GRADE_CRED_RE.search(rest)
                if m_gc:
                    cred_s = m_gc.group("cred")
                    has_paren = cred_s.startswith("(")
                    status = _classify_grade(
                        m_gc.group("grade"),
                        has_paren_credits=has_paren,
                        in_ip_section=in_ip_ctx,
                    )
                    cred_val = float(cred_s.strip("()"))
                    if 0.0 <= cred_val <= 18.0:
                        row_credits = cred_val
                    if has_paren and status is None:
                        status = "in_progress"
                else:
                    # Case B: parenthesized credit like "(3)" on same line -> IP
                    m_paren = re.search(r"\((\d+(?:\.\d+)?)\)", rest)
                    if m_paren and any(
                        tok in rest.upper() for tok in ("IP", "REG", "NA", "SEM", "202")
                    ):
                        status = "in_progress"
                        row_credits = float(m_paren.group(1))
                    else:
                        # Case C: explicit trailing grade on same line
                        m_tg = _REST_TRAILING_GRADE_RE.search(rest)
                        if m_tg:
                            status = _classify_grade(m_tg.group("grade"), in_ip_section=in_ip_ctx)

                # Case D: Multi-line copy-paste (course code on line i, title/grade/credits on lines i+1..i+4)
                if status is None and len(rest) <= 100:
                    lookahead_limit = min(n, i + 5)
                    for j in range(i + 1, lookahead_limit):
                        nxt = lines[j].strip()
                        if not nxt or "still needed:" in nxt.lower() or nxt.lower().startswith("satisfied by:"):
                            break
                        if _INLINE_COURSE_GRADE_RE.match(nxt):
                            m_nxt = _INLINE_COURSE_GRADE_RE.match(nxt)
                            if m_nxt and _is_valid_dept(m_nxt.group(1).upper()):
                                break
                        nxt_up = nxt.upper()
                        nxt_base = nxt_up.rstrip("*")
                        if nxt_up in _ALL_GRADES or nxt_base in _COMPLETED_GRADES or nxt_base in _IGNORED_GRADES:
                            next_has_paren = False
                            if j + 1 < n:
                                nxt_cred_s = lines[j + 1].strip()
                                next_has_paren = bool(re.fullmatch(r"\(\d+(?:\.\d+)?\)", nxt_cred_s))
                                m_nc = re.fullmatch(r"\(?(\d+(?:\.\d+)?)\)?", nxt_cred_s)
                                if m_nc:
                                    val = float(m_nc.group(1))
                                    if 0.0 <= val <= 18.0:
                                        row_credits = val
                            status = _classify_grade(
                                nxt_up,
                                has_paren_credits=next_has_paren,
                                in_ip_section=in_ip_ctx,
                            )
                            break
                        m_pcred = re.fullmatch(r"\((\d+(?:\.\d+)?)\)", nxt)
                        if m_pcred:
                            status = "in_progress"
                            row_credits = float(m_pcred.group(1))
                            break

                # Case E: explicit section context ("In-progress" / "Completed Courses")
                if status is None:
                    if current_section == "in_progress":
                        status = "in_progress"
                    elif current_section == "completed":
                        status = "completed"

                if status == "completed":
                    completed.append(code)
                    if row_credits is not None and code not in seen_credit_codes:
                        seen_credit_codes.add(code)
                        summed_credits += row_credits
                elif status == "in_progress":
                    in_progress.append(code)

        i += 1

    completed_dedup = sorted(set(completed))
    completed_set = set(completed_dedup)
    in_progress_dedup = sorted(set(in_progress) - completed_set)
    return completed_dedup, in_progress_dedup, summed_credits


def _detect_ge_area(req_name: str, condition_text: str) -> str | None:
    combined = f"{req_name} {condition_text}"
    m_area = AREA_RE.search(combined)
    if m_area:
        return f"Area {m_area.group(1)}"
    cl = combined.lower()
    if "chinese civilisation" in cl or "chinese civilization" in cl:
        return "Chinese Civilisation"
    if "ge english" in cl or "english for" in cl or "university english" in cl:
        return "GE English"
    if "gateway education" in cl or re.search(r"\bge\s+(?:elective|distributional|course|credit)", cl):
        return "GE General"
    return None


def _build_requirement_item(
    before_part: str,
    after_part: str,
    ge_area_courses: dict[str, list[str]] | None = None,
    extra_courses: list[str] | None = None,
) -> dict[str, Any] | None:
    """Build one sanitized structured requirement dict from a 'Still needed:' pair."""
    after_clean = scrub_pii_text(re.sub(r"\s+", " ", after_part).strip())
    if not after_clean:
        return None

    # 1. Filter out pure section-redirect hints (e.g. "See Gateway Education section")
    al = after_clean.lower().rstrip(".")
    if al.startswith("see ") and al.endswith("section"):
        return None

    # 2. Clean requirement name (strip DegreeWorks noise and PII)
    clean_before = _clean_row_header_text(before_part)

    # 3. Extract required credits / classes
    m_cred = CREDITS_RE.search(after_clean)
    required_credits: int | float | None = float(m_cred.group(1)) if m_cred else None
    if required_credits is not None and float(required_credits).is_integer():
        required_credits = int(required_credits)

    m_cls = CLASSES_RE.search(after_clean)
    required_classes: int | None = int(m_cls.group(1)) if m_cls else None

    # 4. Extract course codes (text + course.htm hrefs), wildcards, and GE Area info
    ge_map = ge_area_courses or {}
    ge_area = _detect_ge_area(clean_before, after_clean)
    text_courses = parse_courses_from_text(after_clean)
    href_courses = [c.upper() for c in (extra_courses or []) if c]
    explicit_courses = list(dict.fromkeys(text_courses + href_courses))
    wildcards = extract_wildcard_patterns(after_clean)

    if ge_area and (ge_area.startswith("Area ") or not explicit_courses):
        courses = list(dict.fromkeys(explicit_courses + [c.upper() for c in ge_map.get(ge_area, [])]))
        req_name = clean_before if clean_before else f"Gateway Education - {ge_area}"
        req_type = "ge_area"
    else:
        courses = explicit_courses
        if not clean_before or re.match(r"^Sem\s+[AB]\s+\d{4}/\d{2}$", clean_before, re.IGNORECASE):
            if (required_credits is not None and required_credits >= 15) or len(courses) >= 10:
                req_name = "Major Electives"
            elif courses:
                req_name = f"Course Requirement ({courses[0]})" if len(courses) == 1 else f"Elective ({courses[0]} etc.)"
            elif wildcards:
                req_name = f"Elective ({', '.join(wildcards)})"
            else:
                req_name = "Unspecified Requirement"
        else:
            req_name = clean_before

        name_l = req_name.lower()
        if "internship" in name_l or "industrial attachment" in name_l:
            req_type = "internship"
        elif ge_area is not None and len(courses) != 1:
            req_type = "ge_area"
        elif len(courses) == 1 and not wildcards:
            req_type = "core_course"
        else:
            req_type = "elective_pool"

    item: dict[str, Any] = {
        "requirement_name": req_name,
        "type": req_type,
        "ge_area": ge_area,
        "required_credits": required_credits,
        "required_classes": required_classes,
        "available_courses_count": len(courses),
        "available_courses": courses,
        "wildcard_patterns": wildcards,
        "raw_condition": f"Still needed: {after_clean}",
    }
    return item


def _dedupe_requirements(requirements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for req in requirements:
        key = (
            req["requirement_name"].lower(),
            req["type"],
            req.get("ge_area"),
            req.get("required_credits"),
            req.get("required_classes"),
            tuple(req.get("available_courses", [])),
            tuple(req.get("wildcard_patterns", [])),
        )
        if key not in seen:
            seen.add(key)
            out.append(req)
    return out


def _extract_requirements_from_rows(
    rows: list[dict[str, Any]],
    ge_area_courses: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    requirements: list[dict[str, Any]] = []
    prev_heading = ""

    for row in rows:
        full_text = row["text"]
        if "still needed:" not in full_text.lower():
            # Track short non-course row labels as fallback parent heading
            row_header = str(row.get("row_header") or "").strip()
            if row_header:
                prev_heading = row_header
            elif len(full_text) <= 90 and not COURSE_CODE_RE.search(full_text):
                cleaned_h = _clean_row_header_text(full_text)
                if cleaned_h and not re.match(r"^(course|title|credits?|term|status)\b", cleaned_h, re.IGNORECASE):
                    prev_heading = cleaned_h
            continue

        m_split = re.split(r"Still needed\s*:", full_text, maxsplit=1, flags=re.IGNORECASE)
        raw_before, after_part = m_split[0], m_split[1]

        # Prefer clean <th scope="row"> / rowspan-inherited row_header over raw cell concat
        row_header = str(row.get("row_header") or "").strip()
        if row_header:
            before_part = row_header
        elif raw_before.strip():
            before_part = raw_before
        else:
            before_part = prev_heading

        # Extract course.htm?<CODE>.htm hrefs from cells after/containing Still needed:
        extra_courses: list[str] = list(row.get("course_hrefs") or [])
        item = _build_requirement_item(
            before_part,
            after_part,
            ge_area_courses=ge_area_courses,
            extra_courses=extra_courses,
        )
        if item is not None:
            requirements.append(item)

    return _dedupe_requirements(requirements)


def _extract_requirements_from_lines(
    lines: list[str],
    ge_area_courses: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    requirements: list[dict[str, Any]] = []
    n = len(lines)
    i = 0
    prev_label = ""

    while i < n:
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        m_sn = re.search(r"Still needed\s*:", line, flags=re.IGNORECASE)
        if not m_sn:
            # Track plausible requirement heading right above a "Still needed:" line
            if len(line) <= 100 and not _REST_GRADE_CRED_RE.search(line):
                cleaned_l = re.sub(r"\bNot complete\b.*", "", line, flags=re.IGNORECASE).strip(" :-|")
                if cleaned_l and not re.match(
                    r"^(course|title|credits?|term|status|completed|in[- ]?progress)\b",
                    cleaned_l,
                    re.IGNORECASE,
                ):
                    prev_label = cleaned_l
            i += 1
            continue

        before_part = line[: m_sn.start()].strip()
        after_parts = [line[m_sn.end() :].strip()]

        # If requirement name was on the immediately preceding line
        if not before_part and prev_label:
            before_part = prev_label

        # Collect continuation lines (e.g. "Still needed:\n21 Credits in CS 4486 or\nCS 4487 or 4489")
        j = i + 1
        while j < n:
            nxt = lines[j].strip()
            if not nxt:
                break
            if re.search(r"Still needed\s*:", nxt, re.IGNORECASE):
                break
            prev_tail = after_parts[-1].lower() if after_parts else ""
            # Continue if after_parts is empty (value on next line) OR ends with connector OR next starts with connector/credits
            if (
                not after_parts[0]
                and j == i + 1
            ) or (
                prev_tail.endswith((" or", " and", ",", "/", " in"))
            ) or re.match(r"^(?:or|and)\b", nxt, re.IGNORECASE) or (
                re.match(r"^\d{4}[A-Z]?\b", nxt) and COURSE_CODE_RE.search(" ".join(after_parts))
            ):
                after_parts.append(nxt)
                j += 1
            else:
                break

        after_combined = " ".join(p for p in after_parts if p).strip()
        item = _build_requirement_item(before_part, after_combined, ge_area_courses)
        if item is not None:
            requirements.append(item)
        prev_label = ""
        i = j

    return _dedupe_requirements(requirements)


def _extract_exceptions(lines: list[str]) -> list[str]:
    """Extract PII-scrubbed academic exceptions (substitutions, waivers, force-completes)."""
    exceptions: list[str] = []
    in_exceptions = False
    exc_keywords = ("substitute", "waive", "also allow", "force complete", "apply here", "credit adjustment")

    for raw_line in lines:
        line = raw_line.strip()
        ll = line.lower()
        if not line:
            continue
        if re.fullmatch(r"exceptions?(?:\s+applied)?\s*:?", ll):
            in_exceptions = True
            continue
        if in_exceptions and any(
            ll.startswith(h)
            for h in ("legend", "disclaimer", "notes", "still needed", "gateway education", "major requirements")
        ):
            in_exceptions = False
            continue

        if in_exceptions or any(k in ll for k in exc_keywords):
            # Ignore generic boilerplate sentences
            if "disclaimer" in ll or "official transcript" in ll:
                continue
            cleaned = scrub_pii_text(line)
            # Strip trailing "by <staff name> on <date>" attribution if present
            cleaned = re.sub(r"\s+by\s+[A-Za-z.,\s]+\bon\s+\d{1,2}[/-]\d{1,2}[/-]\d{2,4}.*$", "", cleaned, flags=re.IGNORECASE)
            cleaned = cleaned.strip(" :-|")
            if cleaned and cleaned.lower() not in {"exceptions", "none", "no exceptions"}:
                exceptions.append(cleaned)

    return list(dict.fromkeys(exceptions))


def _assemble_audit(
    metadata: dict[str, Any],
    completed_courses: list[str],
    in_progress_courses: list[str],
    requirements: list[dict[str, Any]],
    exceptions: list[str],
    summed_course_credits: float = 0.0,
) -> dict[str, Any]:
    credits_applied = metadata.get("credits_applied")
    if credits_applied is None:
        credits_applied = float(summed_course_credits) if summed_course_credits > 0 else 0.0

    explicit_remaining = sum(
        float(r["required_credits"])
        for r in requirements
        if isinstance(r.get("required_credits"), (int, float))
    )
    if explicit_remaining.is_integer():
        explicit_remaining_out: int | float = int(explicit_remaining)
    else:
        explicit_remaining_out = round(explicit_remaining, 2)

    completed_sorted = sorted({c.upper() for c in completed_courses})
    in_progress_sorted = sorted({c.upper() for c in in_progress_courses} - set(completed_sorted))

    audit_dict: dict[str, Any] = {
        "major": metadata.get("major"),
        "college": metadata.get("college"),
        "cohort": metadata.get("cohort"),
        "credits_applied": float(credits_applied),
        "credits_required": float(metadata.get("credits_required", 120.0)),
        "max_credits": float(metadata.get("max_credits", 144.0)),
        "completed_courses": completed_sorted,
        "in_progress_courses": in_progress_sorted,
        "still_needed_requirements": requirements,
        "exceptions": exceptions,
        "audit_overview": {
            "completed_courses_count": len(completed_sorted),
            "in_progress_courses_count": len(in_progress_sorted),
            "remaining_requirements_count": len(requirements),
            "explicit_remaining_credits": explicit_remaining_out,
        },
    }
    return audit_dict


# ---------------------------------------------------------------------------
# Public parsers: HTML, plain text, and JSON sanitizer
# ---------------------------------------------------------------------------


def parse_degreeworks_html(
    html: str,
    ge_area_courses: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Parse a CityU DegreeWorks HTML page into a strictly PII-free structured audit dict.

    Uses Python stdlib ``html.parser`` + ``re`` only (no ``bs4`` or ``playwright``).
    Supports both classic DegreeWorks tables and Ellucian React/MUI DOM (``<dt>``/``<dd>``,
    ``rowspan`` requirement groups, ``NA`` + ``(3)`` in-progress rows, ``Excluded`` accordions,
    ``TR`` + ``Satisfied by:`` sub-rows, and ``course.htm?<CODE>.htm`` links).
    """
    if not html or not isinstance(html, str):
        return _assemble_audit({}, [], [], [], [])

    parser = _DegreeWorksHTMLParser()
    parser.feed(html)
    parser.close()

    rows = parser.rows
    lines = parser.lines
    non_table_lines = parser.non_table_lines

    metadata = _extract_metadata(lines, rows=rows, kv_pairs=parser.kv_pairs)

    comp_rows, ip_rows, cred_rows = _extract_courses_from_html_rows(rows)
    # Only scan non-table text for courses so Excluded tables / Satisfied-by sub-rows never leak
    comp_lines, ip_lines, cred_lines = _extract_courses_from_lines(non_table_lines)

    completed = sorted(set(comp_rows) | set(comp_lines))
    in_progress = sorted((set(ip_rows) | set(ip_lines)) - set(completed))
    summed_credits = max(cred_rows, cred_lines)

    reqs_rows = _extract_requirements_from_rows(rows, ge_area_courses=ge_area_courses)
    if reqs_rows:
        requirements = reqs_rows
    else:
        requirements = _extract_requirements_from_lines(lines, ge_area_courses=ge_area_courses)

    exceptions = _extract_exceptions(lines)

    return _assemble_audit(
        metadata=metadata,
        completed_courses=completed,
        in_progress_courses=in_progress,
        requirements=requirements,
        exceptions=exceptions,
        summed_course_credits=summed_credits,
    )


def parse_degreeworks_text(
    text: str,
    ge_area_courses: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Parse copy-pasted CityU DegreeWorks plain text (or PDF text) into a PII-free audit dict."""
    if not text or not isinstance(text, str):
        return _assemble_audit({}, [], [], [], [])

    normalized = html_lib.unescape(text).replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in normalized.split("\n")]
    non_empty = [ln for ln in lines if ln]

    metadata = _extract_metadata(non_empty, rows=None)
    completed, in_progress, summed_credits = _extract_courses_from_lines(lines)
    requirements = _extract_requirements_from_lines(lines, ge_area_courses=ge_area_courses)
    exceptions = _extract_exceptions(non_empty)

    return _assemble_audit(
        metadata=metadata,
        completed_courses=completed,
        in_progress_courses=in_progress,
        requirements=requirements,
        exceptions=exceptions,
        summed_course_credits=summed_credits,
    )


def sanitize_audit_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize and strip any PII fields from an already-parsed audit JSON dict."""
    if not isinstance(raw, dict):
        raise ValueError("Audit JSON must be a JSON object")

    completed: list[str] = []
    in_progress: list[str] = []

    for c in raw.get("completed_courses", []) or []:
        code = normalize_course_code(str(c))
        if code:
            completed.append(code)

    for c in raw.get("in_progress_courses", []) or []:
        code = normalize_course_code(str(c))
        if code:
            in_progress.append(code)

    # Backwards compatibility with legacy fetch_degreeworksE.py "completed_or_in_progress"
    for entry in raw.get("completed_or_in_progress", []) or []:
        if isinstance(entry, str):
            code = normalize_course_code(entry)
            if code:
                completed.append(code)
        elif isinstance(entry, dict):
            raw_code = entry.get("course_code") or entry.get("code") or entry.get("full_code") or ""
            code = normalize_course_code(str(raw_code))
            if not code:
                continue
            status_val = str(entry.get("status") or entry.get("grade") or "").strip().upper()
            cls = _classify_grade(status_val)
            if cls == "in_progress":
                in_progress.append(code)
            elif cls != "ignored":
                completed.append(code)

    requirements: list[dict[str, Any]] = []
    for req in raw.get("still_needed_requirements", []) or []:
        if not isinstance(req, dict):
            continue
        req_name = scrub_pii_text(str(req.get("requirement_name") or "Requirement")) or "Requirement"
        raw_cond = scrub_pii_text(str(req.get("raw_condition") or ""))
        courses: list[str] = []
        for c in req.get("available_courses", []) or []:
            code = normalize_course_code(str(c))
            if code:
                courses.append(code)
        courses = list(dict.fromkeys(courses))
        wildcards = [str(w).upper() for w in (req.get("wildcard_patterns") or []) if str(w).strip()]
        ge_area = req.get("ge_area") or _detect_ge_area(req_name, raw_cond)
        req_type = str(req.get("type") or "").strip().lower()
        if req_type not in {"core_course", "elective_pool", "internship", "ge_area"}:
            if "internship" in req_name.lower():
                req_type = "internship"
            elif ge_area and len(courses) != 1:
                req_type = "ge_area"
            elif len(courses) == 1:
                req_type = "core_course"
            else:
                req_type = "elective_pool"

        req_credits = req.get("required_credits")
        if req_credits is not None:
            try:
                f_val = float(req_credits)
                req_credits = int(f_val) if f_val.is_integer() else f_val
            except (TypeError, ValueError):
                req_credits = None

        req_classes = req.get("required_classes")
        if req_classes is not None:
            try:
                req_classes = int(req_classes)
            except (TypeError, ValueError):
                req_classes = None

        requirements.append(
            {
                "requirement_name": req_name,
                "type": req_type,
                "ge_area": ge_area,
                "required_credits": req_credits,
                "required_classes": req_classes,
                "available_courses_count": len(courses),
                "available_courses": courses,
                "wildcard_patterns": wildcards,
                "raw_condition": raw_cond,
            }
        )

    exceptions: list[str] = []
    for exc in raw.get("exceptions", []) or []:
        if isinstance(exc, dict):
            # Drop any PII keys inside dict exceptions
            parts = [
                scrub_pii_text(str(v))
                for k, v in exc.items()
                if not _is_forbidden_key(k) and v is not None
            ]
            joined = " - ".join(p for p in parts if p)
            if joined:
                exceptions.append(joined)
        else:
            cleaned = scrub_pii_text(str(exc))
            if cleaned:
                exceptions.append(cleaned)

    raw_cohort = raw.get("cohort")
    cohort_val: int | None = None
    if raw_cohort is not None:
        try:
            cohort_val = int(raw_cohort)
        except (TypeError, ValueError):
            cohort_val = None

    metadata = {
        "major": normalize_major(raw.get("major")),
        "college": normalize_college(raw.get("college")),
        "cohort": cohort_val,
        "credits_applied": float(raw["credits_applied"]) if raw.get("credits_applied") is not None else None,
        "credits_required": float(raw["credits_required"]) if raw.get("credits_required") is not None else 120.0,
        "max_credits": float(raw["max_credits"]) if raw.get("max_credits") is not None else 144.0,
    }
    return _assemble_audit(
        metadata=metadata,
        completed_courses=completed,
        in_progress_courses=in_progress,
        requirements=_dedupe_requirements(requirements),
        exceptions=list(dict.fromkeys(exceptions)),
    )


# ---------------------------------------------------------------------------
# Pure-stdlib catalog eligibility helpers (mirrors attention_scheduler/src/catalog.py)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\(|\)|[A-Za-z0-9_]+")
_EXCHANGE_PROGS = frozenset({"EXFB", "EXGB", "VSTB"})


def _clean_catalog_text(text: str | None) -> str:
    if not text or not isinstance(text, str):
        return ""
    cleaned = text.replace("&nbsp;", " ").replace("&nbsp", " ")
    return html_lib.unescape(cleaned).replace("\xa0", " ").strip()


def _coerce_catalog(
    catalog: dict[str, dict[str, Any]] | str | Path | None,
) -> dict[str, dict[str, Any]] | None:
    """Normalize a catalog path, raw catalog JSON, or keyed catalog dict."""
    if catalog is None:
        return None
    raw: Any = catalog
    if isinstance(catalog, (str, Path)):
        p = Path(catalog)
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)

    if isinstance(raw, dict) and "courses" in raw and isinstance(raw["courses"], list):
        return {str(c["full_code"]).strip().upper(): c for c in raw["courses"] if "full_code" in c}
    if isinstance(raw, list):
        return {str(c["full_code"]).strip().upper(): c for c in raw if isinstance(c, dict) and "full_code" in c}
    if isinstance(raw, dict):
        return {str(k).strip().upper(): v for k, v in raw.items() if isinstance(v, dict)}
    return None


def _check_prerequisites_stdlib(prereq_str: str, taken_courses: set[str]) -> bool:
    """Pure-stdlib boolean prerequisite evaluator matching catalog.check_prerequisites."""
    cleaned = _clean_catalog_text(prereq_str)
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
        if tok is None or tok == ")":
            return True
        if tok == "(":
            consume()
            val = parse_or()
            if peek() == ")":
                consume()
            return val
        consume()
        return tok.upper() in taken

    result = parse_or()
    while pos < n:
        if peek() == ")":
            consume()
            continue
        if peek() is not None and peek().lower() == "or":
            consume()
            rhs = parse_and()
            result = result or rhs
        elif peek() is not None and peek().lower() == "and":
            consume()
            rhs = parse_factor()
            result = result and rhs
        else:
            rhs = parse_or()
            result = result and rhs
    return bool(result)


def _check_exclusive_stdlib(exclusive_str: str, taken_courses: set[str]) -> bool:
    cleaned = _clean_catalog_text(exclusive_str)
    if not cleaned or cleaned.lower() in {"nil", "none", "n/a", "-"}:
        return True
    taken = {str(c).strip().upper() for c in taken_courses}
    for m in COURSE_CODE_RE.finditer(cleaned.upper()):
        if f"{m.group(1)}{m.group(2)}" in taken:
            return False
    return True


def _check_restrictions_stdlib(
    restrictions: list[str],
    major: str | None = None,
    minor: str | None = None,
    college: str | None = None,
) -> bool:
    if not restrictions:
        return True
    major_u = major.strip().upper() if major else None
    minor_u = minor.strip().upper() if minor else None
    college_u = normalize_college(college) if college else None
    college_u = college_u.strip().upper() if college_u else None
    college_equiv = _COLLEGE_BANWEB_ALIASES.get(college_u, frozenset({college_u})) if college_u else frozenset()

    for raw_r in restrictions:
        r = _clean_catalog_text(raw_r)
        if not r:
            continue
        if "administrative use only" in r.lower():
            return False
        if ":" not in r:
            continue
        prefix, body = r.split(":", 1)
        prefix_l = prefix.strip().lower()
        items = {tok.strip().upper() for tok in body.split(",") if tok.strip()}
        if not items:
            continue
        if prefix_l == "only for major":
            if major_u is not None and major_u not in items:
                return False
        elif prefix_l == "not for major":
            if major_u is not None and major_u in items:
                return False
        elif prefix_l == "only for minor":
            if minor_u is not None:
                if minor_u not in items:
                    return False
            elif major_u is not None:
                return False
        elif prefix_l == "not for minor":
            if minor_u is not None and minor_u in items:
                return False
        elif prefix_l == "only for college":
            if college_u is not None and not (college_equiv & items):
                return False
        elif prefix_l == "not for college":
            if college_u is not None and bool(college_equiv & items):
                return False
        elif prefix_l == "only for programme":
            if items.issubset(_EXCHANGE_PROGS):
                return False
            if major_u in {"CSC", "CSC1"} and not any(
                p.startswith(("BSCCC", "BENGCC", "DBSC")) for p in items
            ):
                return False
    return True


def _has_schedulable_section(
    course: dict[str, Any],
    major: str | None = None,
    college: str | None = None,
) -> bool:
    """Return True if the course has at least one non-TBA, restriction-compatible section."""
    for sec in course.get("sections", []) or []:
        meetings = sec.get("meetings") or []
        has_time = False
        for mt in meetings:
            day = mt.get("day_of_week")
            st = mt.get("start_time")
            et = mt.get("end_time")
            if day is None or not st or not et:
                continue
            try:
                day_i = int(day)
                if not (1 <= day_i <= 6):
                    continue
                sh, sm = [int(x) for x in str(st).split(":")]
                eh, em = [int(x) for x in str(et).split(":")]
                if eh * 60 + em > sh * 60 + sm:
                    has_time = True
                    break
            except (TypeError, ValueError):
                continue
        if not has_time:
            continue
        if (major is not None or college is not None) and not _check_restrictions_stdlib(
            sec.get("restrictions", []) or [],
            major=major,
            college=college,
        ):
            continue
        return True
    return False


def _course_credit(course: dict[str, Any]) -> float:
    raw = course.get("credit")
    if raw is not None:
        try:
            val = float(raw)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    for sec in course.get("sections", []) or []:
        try:
            val = float(sec.get("credit") or 0.0)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    return 3.0


def _resolve_ge_from_catalog(
    ge_area: str | None,
    catalog: dict[str, dict[str, Any]],
) -> list[str]:
    """Find catalog GE* courses matching a specific GE Area (or general GE)."""
    area_num: str | None = None
    if ge_area:
        m = AREA_RE.search(ge_area)
        if m:
            area_num = m.group(1)

    matched: list[str] = []
    for code, course in sorted(catalog.items()):
        if not code.startswith("GE"):
            continue
        cat = str(course.get("category", "")).lower()

        if area_num:
            if f"(area {area_num})" in cat or f"area {area_num}" in cat:
                matched.append(code)
            elif not cat and re.match(rf"^GE[1-3]{area_num}\d{{2}}", code):
                matched.append(code)
        elif ge_area == "Chinese Civilisation":
            if "chinese civilisation" in cat or "chinese civilization" in cat or code.startswith("GE15"):
                matched.append(code)
        elif ge_area == "GE English":
            if "ge english" in cat or re.match(r"^GE[12]4\d{2}", code):
                matched.append(code)
        else:
            # General GE fallback: prefer distributional Area 1-3 courses first
            if any(f"area {a}" in cat for a in ("1", "2", "3")) or re.match(r"^GE[1-3][1-3]\d{2}", code):
                matched.append(code)

    if not matched:
        matched = sorted(code for code in catalog if code.startswith("GE"))
    return matched


def _expand_wildcards_from_catalog(
    patterns: list[str],
    catalog: dict[str, dict[str, Any]],
) -> list[str]:
    matched: list[str] = []
    for pat in patterns:
        pat_u = pat.upper()
        m_range = re.fullmatch(r"([A-Z]{2,5})(\d{4}):(\d{4})", pat_u)
        if m_range:
            dept, lo, hi = m_range.group(1), int(m_range.group(2)), int(m_range.group(3))
            for code in sorted(catalog):
                mc = re.fullmatch(rf"{re.escape(dept)}(\d{{4}})[A-Z]?", code)
                if mc and lo <= int(mc.group(1)) <= hi:
                    matched.append(code)
            continue
        if pat_u.endswith("*"):
            prefix = pat_u[:-1]
            for code in sorted(catalog):
                if code.startswith(prefix):
                    matched.append(code)
    return list(dict.fromkeys(matched))


def _assign_registration_round(req: dict[str, Any], courses: list[str]) -> int:
    """Assign CityU 3-round registration priority: 1=Core/Major, 2=Major Electives, 3=GE/Free/CHIN/EN."""
    req_type = str(req.get("type", "")).lower()
    req_name_l = str(req.get("requirement_name", "")).lower()
    ge_prefixes = ("GE", "CHIN", "EN", "LC")

    if req_type == "ge_area" or req.get("ge_area"):
        return 3
    if any(
        kw in req_name_l
        for kw in (
            "gateway education",
            "free elective",
            "chinese",
            "english",
            "ge area",
            "area 1",
            "area 2",
            "area 3",
            "language",
        )
    ):
        return 3
    if courses and all(c.upper().startswith(ge_prefixes) for c in courses):
        return 3
    if req_type == "core_course" or len(courses) == 1:
        return 1
    return 2


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:36] or "req"


# ---------------------------------------------------------------------------
# Solver-ready conversions: audit -> custom_slots & StudentProfile dict
# ---------------------------------------------------------------------------


def audit_to_custom_slots(
    audit: dict[str, Any],
    catalog: dict[str, dict[str, Any]] | str | Path | None = None,
    major: str | None = None,
    target_credits: float = 15.0,
    max_courses: int | None = None,
    include_optional_slots: bool = False,
    college: str | None = None,
) -> list[dict[str, Any]]:
    """Convert DegreeWorks ``still_needed_requirements`` into solver-ready single-course slots.

    Each returned slot has keys ``slot_id``, ``name``, ``courses``, ``required``,
    and ``registration_round`` — compatible with both ``catalog.build_problem_slots``
    (``csp_solver`` & ``attention_scheduler``) and ``agent_tools.schedule_with_attention``.
    """
    cat_map = _coerce_catalog(catalog)
    eff_major = normalize_major(major) or normalize_major(audit.get("major"))
    filter_major = None if (not eff_major or eff_major.upper() == "UNDECLARED") else eff_major
    eff_college = normalize_college(college) or normalize_college(audit.get("college"))
    taken = {str(c).strip().upper() for c in (audit.get("completed_courses") or [])} | {
        str(c).strip().upper() for c in (audit.get("in_progress_courses") or [])
    }

    target_cr = max(0.0, float(target_credits))
    course_cap = int(max_courses) if max_courses is not None else None
    if course_cap is not None and course_cap <= 0:
        return []

    # Step 1: Prepare each requirement's eligible candidates, credit cost, and slot count
    prepared: list[dict[str, Any]] = []
    for orig_idx, req in enumerate(audit.get("still_needed_requirements") or []):
        candidates = [str(c).strip().upper() for c in (req.get("available_courses") or []) if str(c).strip()]

        if cat_map is not None:
            wildcards = req.get("wildcard_patterns") or []
            if wildcards:
                candidates = list(dict.fromkeys(candidates + _expand_wildcards_from_catalog(wildcards, cat_map)))

            if not candidates and (req.get("type") == "ge_area" or req.get("ge_area")):
                candidates = _resolve_ge_from_catalog(req.get("ge_area"), cat_map)

        # Remove already completed or in-progress courses
        candidates = [c for c in dict.fromkeys(candidates) if c not in taken]

        # Filter against catalog (offered, non-TBA, prerequisites, exclusive, restrictions)
        if cat_map is not None:
            eligible: list[str] = []
            for code in candidates:
                course = cat_map.get(code)
                if course is None:
                    continue
                if not _check_prerequisites_stdlib(str(course.get("prerequisites", "")), taken):
                    continue
                if not _check_exclusive_stdlib(str(course.get("exclusive_courses", "")), taken):
                    continue
                if not _has_schedulable_section(course, major=filter_major, college=eff_college):
                    continue
                eligible.append(code)
            candidates = eligible

        if not candidates:
            continue

        # Estimate typical credit per course for this requirement
        if cat_map is not None:
            crs = [_course_credit(cat_map[c]) for c in candidates if c in cat_map]
            avg_credit = sum(crs) / len(crs) if crs else 3.0
        else:
            avg_credit = 3.0

        req_classes = req.get("required_classes")
        req_credits = req.get("required_credits")
        if isinstance(req_classes, int) and req_classes > 0:
            needed_slots = req_classes
        elif isinstance(req_credits, (int, float)) and req_credits > 0:
            needed_slots = max(1, int(math.ceil(float(req_credits) / max(avg_credit, 1.0))))
        else:
            needed_slots = 1

        needed_slots = min(needed_slots, len(candidates))
        reg_round = _assign_registration_round(req, candidates)

        prepared.append(
            {
                "orig_idx": orig_idx,
                "name": str(req.get("requirement_name") or f"Requirement {orig_idx + 1}"),
                "slug": _slugify(str(req.get("requirement_name") or f"req_{orig_idx + 1}")),
                "courses": candidates,
                "needed_slots": needed_slots,
                "avg_credit": avg_credit,
                "registration_round": reg_round,
                "is_single": len(candidates) == 1,
                "allocated": 0,
            }
        )

    if not prepared:
        return []

    # Priority order: Round 1 (Core) -> Round 2 (Major Electives) -> Round 3 (GE/Free),
    # single-course requirements before broad pools, preserving audit order within ties.
    prepared.sort(key=lambda item: (item["registration_round"], 0 if item["is_single"] else 1, item["orig_idx"]))

    # Step 2: Allocate slots up to target_credits / max_courses
    # Pass 1 gives 1 slot to each distinct requirement in priority order so students get
    # a balanced semester (Core + Major Elective + GE) before Pass 2 expands large pools.
    allocated_credits = 0.0
    allocated_count = 0

    def _can_add(item_credit: float) -> bool:
        if course_cap is not None and allocated_count >= course_cap:
            return False
        if target_cr > 0 and allocated_count > 0:
            if allocated_credits >= target_cr:
                return False
            # Avoid blowing well past target_credits unless we have not added anything yet
            if allocated_credits + item_credit > target_cr + 1.5:
                return False
        return True

    # Pass 1: one slot per requirement
    for item in prepared:
        if item["allocated"] < item["needed_slots"] and _can_add(item["avg_credit"]):
            item["allocated"] += 1
            allocated_credits += item["avg_credit"]
            allocated_count += 1

    # Pass 2: expand remaining multi-credit pools (e.g. 21-credit Major Electives)
    progressed = True
    while progressed:
        progressed = False
        for item in prepared:
            while item["allocated"] < item["needed_slots"] and _can_add(item["avg_credit"]):
                item["allocated"] += 1
                allocated_credits += item["avg_credit"]
                allocated_count += 1
                progressed = True
                # Round-robin across same-priority pools or keep expanding by round
                break

    # Step 3: Materialize slot dicts with unique slot_ids
    slots: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    def _unique_slot_id(base: str) -> str:
        if base not in used_ids:
            used_ids.add(base)
            return base
        k = 2
        while f"{base}_{k}" in used_ids:
            k += 1
        uid = f"{base}_{k}"
        used_ids.add(uid)
        return uid

    for item in prepared:
        alloc = item["allocated"]
        if alloc <= 0:
            continue
        for idx in range(1, alloc + 1):
            if alloc == 1:
                sid = _unique_slot_id(item["slug"])
                sname = item["name"]
            else:
                sid = _unique_slot_id(f"{item['slug']}_{idx}")
                sname = f"{item['name']} {idx}"
            slots.append(
                {
                    "slot_id": sid,
                    "name": sname,
                    "courses": list(item["courses"]),
                    "required": True,
                    "registration_round": int(item["registration_round"]),
                }
            )

    # Optional extra slots if explicitly requested and below target_credits
    if include_optional_slots and cat_map is not None:
        while _can_add(3.0):
            ge_pool = [
                c
                for c in _resolve_ge_from_catalog("GE General", cat_map)
                if c not in taken
                and _check_prerequisites_stdlib(str(cat_map[c].get("prerequisites", "")), taken)
                and _check_exclusive_stdlib(str(cat_map[c].get("exclusive_courses", "")), taken)
                and _has_schedulable_section(cat_map[c], major=filter_major, college=eff_college)
            ]
            if not ge_pool:
                break
            slots.append(
                {
                    "slot_id": _unique_slot_id("optional_ge_free"),
                    "name": "GE / Free Elective (Optional)",
                    "courses": ge_pool[:25],
                    "required": False,
                    "registration_round": 3,
                }
            )
            allocated_credits += 3.0
            allocated_count += 1
            break

    return slots


def audit_to_student_profile(
    audit: dict[str, Any],
    catalog: dict[str, dict[str, Any]] | str | Path | None = None,
    profile_id: str = "live_student_anon",
    label: str | None = None,
    major: str | None = None,
    cohort: int | None = None,
    target_credits: float = 15.0,
    max_courses: int | None = None,
    include_optional_slots: bool = False,
    college: str | None = None,
) -> ProfileDict:
    """Convert an anonymized DegreeWorks audit into a solver-ready StudentProfile dict.

    Returns a ``ProfileDict`` (a JSON-serializable ``dict`` that also supports
    attribute access for ``catalog.build_problem_slots(profile, catalog)``).
    Never forces ``"CSC"`` when no major is present — falls back to ``"UNDECLARED"``.
    """
    raw_major = normalize_major(major) or normalize_major(audit.get("major"))
    eff_major = raw_major or "UNDECLARED"
    eff_college = normalize_college(college) or normalize_college(audit.get("college"))
    eff_cohort = int(cohort) if cohort is not None else int(audit.get("cohort") or 2024)
    eff_label = (
        scrub_pii_text(label)
        if label
        else f"Anonymized {eff_major} DegreeWorks Audit (Cohort {eff_cohort})"
    )

    requirement_slots = audit_to_custom_slots(
        audit,
        catalog=catalog,
        major=raw_major,
        target_credits=target_credits,
        max_courses=max_courses,
        include_optional_slots=include_optional_slots,
        college=eff_college,
    )

    return ProfileDict(
        {
            "profile_id": str(profile_id),
            "label": eff_label,
            "major": eff_major,
            "college": eff_college,
            "cohort": eff_cohort,
            "credits_applied": float(audit.get("credits_applied") or 0.0),
            "credits_required": float(audit.get("credits_required") or 120.0),
            "max_credits": float(audit.get("max_credits") or 144.0),
            "completed_courses": sorted({str(c).upper() for c in (audit.get("completed_courses") or [])}),
            "in_progress_courses": sorted({str(c).upper() for c in (audit.get("in_progress_courses") or [])}),
            "requirement_slots": requirement_slots,
        }
    )


# ---------------------------------------------------------------------------
# High-level ingestion entry point for agents, MCP tools, and CLI
# ---------------------------------------------------------------------------


def _looks_like_html(text: str) -> bool:
    sample = text[:4096].lower()
    return bool(re.search(r"<!doctype\s+html|<html\b|<table\b|<tr\b|<td\b|<div\b|<body\b", sample))


def ingest_degreeworks(
    content: str | Path | dict[str, Any],
    content_type: str = "auto",
    major: str | None = None,
    target_credits: float = 15.0,
    profile_id: str = "live_student_anon",
    catalog: dict[str, dict[str, Any]] | str | Path | None = None,
    *,
    college: str | None = None,
    cohort: int | None = None,
    label: str | None = None,
    max_courses: int | None = None,
    ge_area_courses: dict[str, list[str]] | None = None,
    include_optional_slots: bool = False,
) -> dict[str, Any]:
    """Ingest a CityU DegreeWorks audit from HTML, plain text, JSON, or a file path.

    Strips all PII, optionally filters against the CityU CRN catalog, and returns
    a pure-JSON dict containing ``audit``, ``profile``, ``custom_slots``,
    ``completed_courses``, ``in_progress_courses``, ``still_needed_requirements``,
    ``exceptions``, and ``summary``.
    """
    ctype = str(content_type or "auto").strip().lower()
    source_format = ctype

    # Handle dict input directly
    if isinstance(content, dict):
        audit = sanitize_audit_dict(content)
        source_format = "json"
    else:
        raw_str: str
        is_path = False
        file_suffix = ""

        if isinstance(content, Path):
            is_path = True
            file_suffix = content.suffix.lower()
            raw_str = content.read_text(encoding="utf-8", errors="replace")
        elif ctype == "file":
            p = Path(content)
            is_path = True
            file_suffix = p.suffix.lower()
            raw_str = p.read_text(encoding="utf-8", errors="replace")
        elif (
            ctype == "auto"
            and isinstance(content, str)
            and "\n" not in content
            and len(content) < 512
            and Path(content).is_file()
        ):
            p = Path(content)
            is_path = True
            file_suffix = p.suffix.lower()
            raw_str = p.read_text(encoding="utf-8", errors="replace")
        else:
            raw_str = str(content)

        # Infer format if auto/file
        if ctype in {"auto", "file"}:
            stripped = raw_str.lstrip()
            if file_suffix == ".json" or stripped.startswith("{"):
                try:
                    parsed_json = json.loads(raw_str)
                    if isinstance(parsed_json, dict):
                        source_format = "json"
                        audit = sanitize_audit_dict(parsed_json)
                    else:
                        source_format = "text"
                        audit = parse_degreeworks_text(raw_str, ge_area_courses=ge_area_courses)
                except json.JSONDecodeError:
                    if _looks_like_html(raw_str):
                        source_format = "html"
                        audit = parse_degreeworks_html(raw_str, ge_area_courses=ge_area_courses)
                    else:
                        source_format = "text"
                        audit = parse_degreeworks_text(raw_str, ge_area_courses=ge_area_courses)
            elif file_suffix in {".html", ".htm"} or _looks_like_html(raw_str):
                source_format = "html"
                audit = parse_degreeworks_html(raw_str, ge_area_courses=ge_area_courses)
            else:
                source_format = "text"
                audit = parse_degreeworks_text(raw_str, ge_area_courses=ge_area_courses)
        elif ctype == "html":
            source_format = "html"
            audit = parse_degreeworks_html(raw_str, ge_area_courses=ge_area_courses)
        elif ctype == "text":
            source_format = "text"
            audit = parse_degreeworks_text(raw_str, ge_area_courses=ge_area_courses)
        elif ctype == "json":
            source_format = "json"
            parsed_json = json.loads(raw_str)
            audit = sanitize_audit_dict(parsed_json)
        else:
            raise ValueError(
                f"Unsupported content_type {content_type!r}. Choose 'auto', 'html', 'text', 'json', or 'file'."
            )

    profile = audit_to_student_profile(
        audit,
        catalog=catalog,
        profile_id=profile_id,
        label=label,
        major=major,
        college=college,
        cohort=cohort,
        target_credits=target_credits,
        max_courses=max_courses,
        include_optional_slots=include_optional_slots,
    )
    custom_slots = list(profile["requirement_slots"])

    credits_applied = float(profile["credits_applied"])
    credits_required = float(profile["credits_required"])
    summary = {
        "major": profile["major"],
        "college": profile["college"],
        "cohort": profile["cohort"],
        "credits_applied": credits_applied,
        "credits_required": credits_required,
        "credits_remaining": max(0.0, round(credits_required - credits_applied, 2)),
        "max_credits": float(profile["max_credits"]),
        "completed_courses_count": len(profile["completed_courses"]),
        "in_progress_courses_count": len(profile["in_progress_courses"]),
        "remaining_requirements_count": len(audit["still_needed_requirements"]),
        "explicit_remaining_credits": audit["audit_overview"]["explicit_remaining_credits"],
        "generated_slots_count": len(custom_slots),
        "target_credits": float(target_credits),
        "source_format": source_format,
        "pii_scrubbed": True,
    }

    return {
        "ok": True,
        "source_format": source_format,
        "audit": audit,
        "profile": profile,
        "custom_slots": custom_slots,
        "completed_courses": list(profile["completed_courses"]),
        "in_progress_courses": list(profile["in_progress_courses"]),
        "still_needed_requirements": list(audit["still_needed_requirements"]),
        "exceptions": list(audit["exceptions"]),
        "summary": summary,
    }


def load_degreeworks_file(
    path: str | Path,
    *,
    major: str | None = None,
    college: str | None = None,
    target_credits: float = 15.0,
    profile_id: str = "live_student_anon",
    catalog: dict[str, dict[str, Any]] | str | Path | None = None,
    cohort: int | None = None,
    max_courses: int | None = None,
    include_optional_slots: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper to ingest a DegreeWorks HTML, text, or JSON file."""
    return ingest_degreeworks(
        Path(path),
        content_type="file",
        major=major,
        college=college,
        target_credits=target_credits,
        profile_id=profile_id,
        catalog=catalog,
        cohort=cohort,
        max_courses=max_courses,
        include_optional_slots=include_optional_slots,
    )


# ---------------------------------------------------------------------------
# Cross-platform optional live browser capture (--browser)
# ---------------------------------------------------------------------------


def get_default_browser_profile_dir() -> Path:
    """Return a cross-platform user cache directory for temporary DegreeWorks browser sessions."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    candidate = base / "cityu_degreeworks_browser"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "cityu_degreeworks_browser"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def find_browser_executable(preferred: str | Path | None = None) -> str | None:
    """Discover a Chromium-based browser executable across Linux, macOS, and Windows."""
    if preferred:
        pref_str = str(preferred)
        if Path(pref_str).exists():
            return pref_str
        found = shutil.which(pref_str)
        if found:
            return found

    if sys.platform == "win32":
        candidates = [
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        ]
        names = ["msedge", "chrome", "chromium"]
    elif sys.platform == "darwin":
        candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        ]
        names = ["google-chrome", "chromium", "microsoft-edge"]
    else:
        candidates = [
            "/usr/bin/google-chrome",
            "/usr/bin/google-chrome-stable",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
            "/usr/bin/microsoft-edge",
            "/usr/bin/microsoft-edge-stable",
            "/snap/bin/chromium",
        ]
        names = [
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "microsoft-edge",
            "microsoft-edge-stable",
            "brave-browser",
        ]

    for name in names:
        hit = shutil.which(name)
        if hit:
            return hit
    for path_str in candidates:
        if Path(path_str).exists():
            return path_str
    return None


def _fetch_ge_area_courses_playwright(target_page: Any, context: Any) -> dict[str, list[str]]:
    """Follow GE Area course option links inside an active Playwright DegreeWorks session."""
    ge_area_courses: dict[str, list[str]] = {}
    option_links = target_page.locator("a", has_text=re.compile(r"Click here|course options", re.IGNORECASE))
    count = option_links.count()
    if count == 0:
        return ge_area_courses

    for i in range(count):
        link = option_links.nth(i)
        ancestor_tr = link.locator("xpath=ancestor::tr[1]")
        row_text = ancestor_tr.inner_text() if ancestor_tr.count() > 0 else link.inner_text()
        m_area = AREA_RE.search(row_text)
        area_num = m_area.group(1) if m_area else None
        area_name = f"Area {area_num}" if area_num else f"GE_Option_{i + 1}"
        href = link.get_attribute("href")
        extracted: set[str] = set()

        try:
            if href and href.startswith("http"):
                popup = context.new_page()
                popup.goto(href, wait_until="domcontentloaded", timeout=20000)
                popup.wait_for_timeout(1500)
                all_texts = [popup.inner_text("body")]
                for frame in popup.frames:
                    try:
                        all_texts.append(frame.inner_text("body"))
                    except Exception:
                        pass
                full_text = "\n".join(all_texts)
                if area_num:
                    pat = re.compile(
                        rf"Area\s*{area_num}\b(.*?)(?:Area\s*{int(area_num) + 1}\b|$)",
                        re.IGNORECASE | re.DOTALL,
                    )
                    m_sec = pat.search(full_text)
                    section_text = m_sec.group(1) if m_sec else full_text
                else:
                    section_text = full_text

                for dept, num in COURSE_CODE_RE.findall(section_text.upper()):
                    if dept == "GE":
                        extracted.add(f"{dept}{num}")
                if not extracted:
                    for dept, num in COURSE_CODE_RE.findall(section_text.upper()):
                        if _is_valid_dept(dept):
                            extracted.add(f"{dept}{num}")
                popup.close()
                target_page.bring_to_front()
            else:
                link.evaluate("el => el.click()")
                target_page.wait_for_timeout(1500)
                dialog = target_page.locator('[role="dialog"]').last
                if dialog.is_visible():
                    for dept, num in COURSE_CODE_RE.findall(dialog.inner_text().upper()):
                        if _is_valid_dept(dept):
                            extracted.add(f"{dept}{num}")
                    target_page.keyboard.press("Escape")
        except Exception as exc:
            print(f"[warn] Failed to extract {area_name} options: {exc}", file=sys.stderr)

        ge_area_courses[area_name] = sorted(extracted)
    return ge_area_courses


def capture_degreeworks_browser(
    *,
    debug_port: int = DEFAULT_DEBUG_PORT,
    profile_dir: str | Path | None = None,
    browser_path: str | Path | None = None,
    login_url: str = AIMS_LOGIN_URL,
) -> tuple[str, dict[str, list[str]]]:
    """Launch a clean Chromium/Chrome/Edge session over CDP and capture DegreeWorks HTML.

    Requires optional ``playwright`` package. For zero-dependency operation, save the
    DegreeWorks page as HTML or copy-paste its text and use ``--from-html`` / ``--from-text``.
    """
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Live browser capture (--browser) requires the optional 'playwright' package.\n"
            "Install it with:  pip install playwright\n"
            "Or use the zero-dependency offline alternatives:\n"
            "  python -m data_pipeline degreeworks --from-html <saved_degreeworks.html>\n"
            "  python -m data_pipeline degreeworks --from-text <pasted_degreeworks.txt>"
        ) from exc

    exe = find_browser_executable(browser_path)
    if not exe:
        raise RuntimeError(
            "Could not locate Chrome, Chromium, or Microsoft Edge on this system.\n"
            "Pass --browser-path /path/to/browser, or use zero-dependency offline mode:\n"
            "  python -m data_pipeline degreeworks --from-html <saved_degreeworks.html>\n"
            "  python -m data_pipeline degreeworks --from-text <pasted_degreeworks.txt>"
        )

    user_data_dir = Path(profile_dir) if profile_dir else get_default_browser_profile_dir()
    user_data_dir.mkdir(parents=True, exist_ok=True)

    proc = subprocess.Popen(
        [
            exe,
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={user_data_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            login_url,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    cdp_ready = False
    for _ in range(30):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json/version", timeout=1) as resp:
                if resp.status == 200:
                    cdp_ready = True
                    break
        except Exception:
            time.sleep(0.5)

    if not cdp_ready:
        proc.terminate()
        raise RuntimeError(
            f"Browser remote debugging port {debug_port} did not open in time. "
            "Try another --debug-port or use --from-html / --from-text."
        )

    input(
        "Log into CityU AIMS in the opened browser window and navigate to your DegreeWorks "
        "worksheet. Once it finishes loading, press Enter to capture and anonymize..."
    )

    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{debug_port}")
        try:
            context = browser.contexts[0]
            target_page = None
            for pg in context.pages:
                if any(
                    k in pg.url.lower()
                    for k in (
                        "degreeaudit.cityu.edu.hk",
                        "dashboard/worksheets",
                        "degreeaudit",
                        "degreeworks",
                        "worksheets",
                    )
                ):
                    target_page = pg
                    break
            if target_page is None:
                non_blank = [pg for pg in context.pages if pg.url != "about:blank"]
                target_page = non_blank[-1] if non_blank else context.pages[0]

            target_page.bring_to_front()
            # Expand collapsed React/MUI accordions (up to 2 passes for nested accordions)
            for _ in range(2):
                expanded = target_page.evaluate(
                    """() => {
                        const els = Array.from(document.querySelectorAll('[aria-expanded="false"]'));
                        els.forEach(el => el.click());
                        return els.length;
                    }"""
                )
                if not expanded:
                    break
                target_page.wait_for_timeout(1000)
            target_page.wait_for_timeout(500)
            html_content = target_page.content()
            ge_courses = _fetch_ge_area_courses_playwright(target_page, context)
            return html_content, ge_courses
        finally:
            browser.close()


# ---------------------------------------------------------------------------
# CLI entry point (shared by `python -m data_pipeline degreeworks` & `fetch_degreeworksE.py`)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="degreeworks",
        description=(
            "Parse and anonymize a CityU DegreeWorks audit (HTML, text, JSON, or optional "
            "live browser capture) into solver-ready requirement slots."
        ),
    )
    src_group = parser.add_mutually_exclusive_group()
    src_group.add_argument(
        "--from-html",
        metavar="PATH",
        help="Parse a saved DegreeWorks HTML file (zero third-party dependencies).",
    )
    src_group.add_argument(
        "--from-text",
        metavar="PATH",
        help="Parse a saved copy-pasted DegreeWorks text file (or '-' for stdin).",
    )
    src_group.add_argument(
        "--from-json",
        metavar="PATH",
        help="Load and sanitize an existing audit JSON file and generate solver slots.",
    )
    src_group.add_argument(
        "--browser",
        action="store_true",
        help="Launch a clean local Chrome/Chromium/Edge session (requires playwright) to capture live DegreeWorks.",
    )

    parser.add_argument(
        "--output",
        "-o",
        default=str(DEFAULT_OUTPUT_FILE),
        help=f"Output path for anonymized audit JSON (default: {DEFAULT_OUTPUT_FILE}; use '-' for stdout only).",
    )
    parser.add_argument(
        "--profile-out",
        metavar="PATH",
        help="Optional output path for a student_profiles.json-compatible profile JSON.",
    )
    parser.add_argument(
        "--catalog",
        metavar="PATH",
        default=None,
        help="Path to CityU courses_with_crn.json for catalog filtering & GE Area lookup (auto-detected if present).",
    )
    parser.add_argument(
        "--no-catalog",
        action="store_true",
        help="Skip catalog filtering even if data/courses_with_crn.json exists.",
    )
    parser.add_argument("--major", default=None, help="Override detected major code (e.g. CSC, AC, EE).")
    parser.add_argument("--college", default=None, help="Override detected college code (e.g. CC, CB, CENG).")
    parser.add_argument("--cohort", type=int, default=None, help="Override detected cohort year (e.g. 2023).")
    parser.add_argument(
        "--profile-id",
        default="live_student_anon",
        help="Anonymized profile_id for generated profile (default: live_student_anon).",
    )
    parser.add_argument(
        "--target-credits",
        type=float,
        default=15.0,
        help="Target semester credit load when expanding multi-credit pools (default: 15.0).",
    )
    parser.add_argument(
        "--max-courses",
        type=int,
        default=None,
        help="Optional maximum number of target-semester course slots.",
    )
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="Append optional GE/Free elective slot(s) if required slots are below --target-credits.",
    )
    parser.add_argument(
        "--debug-port",
        type=int,
        default=DEFAULT_DEBUG_PORT,
        help=f"CDP port for --browser mode (default: {DEFAULT_DEBUG_PORT}).",
    )
    parser.add_argument(
        "--profile-dir",
        default=None,
        help="Browser user-data directory for --browser mode (defaults to cross-platform cache dir).",
    )
    parser.add_argument(
        "--browser-path",
        default=None,
        help="Explicit Chrome/Chromium/Edge binary path for --browser mode.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON result (audit + profile + custom_slots) to stdout.",
    )
    return parser


def cli_main(argv: list[str] | None = None) -> int:
    """CLI entry point invoked by ``data_pipeline/__main__.py`` and ``fetch_degreeworksE.py``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not any([args.from_html, args.from_text, args.from_json, args.browser]):
        parser.print_help()
        print(
            "\nTip: Pass --from-html <file.html>, --from-text <file.txt>, --from-json <audit.json>, "
            "or --browser for live capture.",
            file=sys.stderr,
        )
        return 2

    catalog_arg: Path | None = None
    if not args.no_catalog:
        if args.catalog:
            catalog_arg = Path(args.catalog)
        elif _DEFAULT_CATALOG_PATH.exists():
            catalog_arg = _DEFAULT_CATALOG_PATH

    try:
        if args.browser:
            html_content, ge_courses = capture_degreeworks_browser(
                debug_port=args.debug_port,
                profile_dir=args.profile_dir,
                browser_path=args.browser_path,
            )
            result = ingest_degreeworks(
                html_content,
                content_type="html",
                major=args.major,
                college=args.college,
                target_credits=args.target_credits,
                profile_id=args.profile_id,
                catalog=catalog_arg,
                cohort=args.cohort,
                max_courses=args.max_courses,
                ge_area_courses=ge_courses,
                include_optional_slots=args.include_optional,
            )
        elif args.from_html:
            result = ingest_degreeworks(
                Path(args.from_html),
                content_type="html",
                major=args.major,
                college=args.college,
                target_credits=args.target_credits,
                profile_id=args.profile_id,
                catalog=catalog_arg,
                cohort=args.cohort,
                max_courses=args.max_courses,
                include_optional_slots=args.include_optional,
            )
        elif args.from_text:
            if args.from_text == "-":
                text_data = sys.stdin.read()
                src: str | Path = text_data
            else:
                src = Path(args.from_text)
            result = ingest_degreeworks(
                src,
                content_type="text",
                major=args.major,
                college=args.college,
                target_credits=args.target_credits,
                profile_id=args.profile_id,
                catalog=catalog_arg,
                cohort=args.cohort,
                max_courses=args.max_courses,
                include_optional_slots=args.include_optional,
            )
        else:
            result = ingest_degreeworks(
                Path(args.from_json),
                content_type="json",
                major=args.major,
                college=args.college,
                target_credits=args.target_credits,
                profile_id=args.profile_id,
                catalog=catalog_arg,
                cohort=args.cohort,
                max_courses=args.max_courses,
                include_optional_slots=args.include_optional,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.output and args.output != "-":
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(result["audit"], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if args.profile_out:
        prof_path = Path(args.profile_out)
        prof_path.parent.mkdir(parents=True, exist_ok=True)
        prof_path.write_text(
            json.dumps({"profiles": [result["profile"]]}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if args.json or args.output == "-":
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    summary = result["summary"]
    print("================ DegreeWorks Anonymized Audit ================")
    print(f"Major / Cohort      : {summary['major']} / {summary['cohort']}")
    print(
        f"Credits             : {summary['credits_applied']:.1f} applied / "
        f"{summary['credits_required']:.1f} required (max {summary['max_credits']:.1f})"
    )
    print(
        f"Courses             : {summary['completed_courses_count']} completed, "
        f"{summary['in_progress_courses_count']} in-progress"
    )
    print(
        f"Still Needed        : {summary['remaining_requirements_count']} requirement(s) "
        f"-> {summary['generated_slots_count']} target-semester slot(s)"
    )
    for idx, slot in enumerate(result["custom_slots"], 1):
        sample = ", ".join(slot["courses"][:6])
        if len(slot["courses"]) > 6:
            sample += f" ... ({len(slot['courses'])} total)"
        print(f"  {idx}. [R{slot['registration_round']}] {slot['name']} -> {sample}")
    if args.output and args.output != "-":
        print(f"\nSaved anonymized audit to: {Path(args.output).resolve()}")
    if args.profile_out:
        print(f"Saved solver profile to  : {Path(args.profile_out).resolve()}")
    return 0


__all__ = [
    "AIMS_LOGIN_URL",
    "DEFAULT_DEBUG_PORT",
    "DEFAULT_OUTPUT_FILE",
    "ProfileDict",
    "audit_to_custom_slots",
    "audit_to_student_profile",
    "capture_degreeworks_browser",
    "cli_main",
    "extract_wildcard_patterns",
    "find_browser_executable",
    "get_default_browser_profile_dir",
    "ingest_degreeworks",
    "load_degreeworks_file",
    "normalize_college",
    "normalize_course_code",
    "normalize_major",
    "parse_courses_from_text",
    "parse_degreeworks_html",
    "parse_degreeworks_text",
    "sanitize_audit_dict",
    "scrub_pii_text",
]


if __name__ == "__main__":
    raise SystemExit(cli_main())

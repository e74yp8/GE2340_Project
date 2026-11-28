"""Comprehensive tests for data_pipeline (CRN scraper, DegreeWorks parser, CLI, and solver integration).

Runs cleanly under BOTH stdlib unittest and pytest:
    python3 -m unittest tests/test_data_pipeline.py -v
    pytest tests/test_data_pipeline.py -v
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ATTENTION_DIR = REPO_ROOT / "attention_scheduler"
DEFAULT_CATALOG_PATH = REPO_ROOT / "data" / "courses_with_crn.json"
DEFAULT_PROFILES_PATH = REPO_ROOT / "data" / "student_profiles.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.crn_scraper import (  # noqa: E402
    COOKIE_ENV_VAR,
    FALLBACK_SUBJECTS,
    build_catalog_from_html,
    check_catalog_status,
    parse_available_subjects_html,
    parse_available_terms_html,
    parse_detail_html,
    parse_html_directory,
    parse_overview_html,
    parse_time_range,
    refresh_crn_catalog,
    resolve_banweb_cookie,
    scrape_catalog,
    term_to_semester_label,
    validate_catalog_data,
)
from data_pipeline.degreeworks import (  # noqa: E402
    ProfileDict,
    _check_restrictions_stdlib,
    audit_to_custom_slots,
    audit_to_student_profile,
    ingest_degreeworks,
    load_degreeworks_file,
    normalize_college,
    normalize_major,
    parse_courses_from_text,
    parse_degreeworks_html,
    parse_degreeworks_text,
    sanitize_audit_dict,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
HAS_ATTENTION_RUNTIME = HAS_NUMPY and HAS_TORCH and HAS_MATPLOTLIB


# ---------------------------------------------------------------------------
# Realistic HTML & Text Fixtures
# ---------------------------------------------------------------------------

HWSCRSSH_OVERVIEW_HTML = """<!DOCTYPE html>
<html>
<head><title>Master Class Schedule</title></head>
<body>
<h2>Computer Science</h2>
<table border="1">
  <tr>
    <th>Offering Academic Unit</th><th>Subject</th><th>Course</th><th>Title</th>
    <th>Credit</th><th>Web</th><th>Level</th><th>Avail</th><th>Cap</th><th>Waitlist</th><th>Medium</th>
  </tr>
  <tr>
    <td>Computer Science</td>
    <td>CS</td>
    <td><a href="hwscrssh_cityu.P_DispOneSection?term=202702&amp;subj=CS&amp;crse=3103&amp;camp=C&amp;web_avail=">3103</a></td>
    <td>Operating Systems</td>
    <td>3</td>
    <td>Y</td>
    <td>B</td>
    <td>45</td>
    <td>120</td>
    <td>N</td>
    <td>English</td>
  </tr>
  <tr>
    <td>Computer Science</td>
    <td>CS</td>
    <td><a href="hwscrssh_cityu.P_DispOneSection?term=202702&amp;subj=CS&amp;crse=4493&amp;camp=C&amp;web_avail=">4493</a></td>
    <td>Natural Language Processing</td>
    <td>3</td>
    <td>Y</td>
    <td>B</td>
    <td>Full</td>
    <td>60</td>
    <td>Y</td>
    <td>English</td>
  </tr>
</table>
</body>
</html>
"""

HWSCRSSH_DETAIL_CS3103_HTML = """<!DOCTYPE html>
<html>
<body>
<h3>Course : CS3103 - Operating Systems</h3>
<table>
  <tr><td>Pre-requisites/precursors:</td><td>&nbsp;(CS2115 and CS2310) or (EE2004 and CS2360)</td></tr>
  <tr><td>Exclusive Courses:</td><td>&nbsp;CS3104</td></tr>
</table>
<table border="1">
  <tr>
    <th>CRN</th><th>Section</th><th>Credit</th><th>Campus</th><th>Web</th>
    <th>Level</th><th>Avail</th><th>Cap</th><th>Waitlist</th>
    <th>Date</th><th>Day</th><th>Time</th><th>Bldg</th><th>Room</th><th>Instructor</th><th>Medium</th>
  </tr>
  <tr>
    <td>20101</td><td>CA1</td><td>3</td><td>Main Campus</td><td>Y</td>
    <td>B</td><td>30</td><td>60</td><td>N</td>
    <td>11/01/2027 - 17/04/2027</td><td>M</td><td>14:00 - 15:50</td><td>YEUNG</td><td>LT-1</td><td>CHAN Kin</td><td>English</td>
  </tr>
  <tr>
    <td colspan="16">only for Major: CSC, CSC1</td>
  </tr>
  <tr>
    <td>20102</td><td>TA1</td><td>0</td><td>Main Campus</td><td>Y</td>
    <td>B</td><td>15</td><td>30</td><td>N</td>
    <td>11/01/2027 - 17/04/2027</td><td>W</td><td>14:00 - 14:50</td><td>YEUNG</td><td>G4701</td><td>CHAN Kin</td><td>English</td>
  </tr>
  <tr>
    <td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td>
    <td>11/01/2027 - 17/04/2027</td><td>F</td><td>15:00 - 15:50</td><td>YEUNG</td><td>G4701</td><td>CHAN Kin</td><td></td>
  </tr>
  <tr>
    <td colspan="16">only for Major: CSC, CSC1</td>
  </tr>
  <tr>
    <td>20103</td><td>TA2</td><td>0</td><td>Main Campus</td><td>Y</td>
    <td>B</td><td>5</td><td>20</td><td>N</td>
    <td>11/01/2027 - 17/04/2027</td><td>TBA</td><td>TBA</td><td></td><td></td><td>Staff</td><td>English</td>
  </tr>
  <tr>
    <td>20104</td><td>CB1</td><td>3</td><td>Main Campus</td><td>Y</td>
    <td>B</td><td>10</td><td>20</td><td>N</td>
    <td>11/01/2027 - 17/04/2027</td><td>T</td><td>09:00 - 10:50</td><td>LI</td><td>3601</td><td>WONG Mei</td><td>English</td>
  </tr>
  <tr>
    <td colspan="16">only for Minor: COMP</td>
  </tr>
</table>
</body>
</html>
"""

HWSCRSSH_DETAIL_CS4493_HTML = """<!DOCTYPE html>
<html>
<body>
<h3>Course : CS4493 - Natural Language Processing</h3>
<table>
  <tr><td>Pre-requisites:</td><td>&nbsp;CS4487</td></tr>
  <tr><td>Exclusive Courses:</td><td>&nbsp;Nil</td></tr>
</table>
<table border="1">
  <tr>
    <th>CRN</th><th>Section</th><th>Credit</th><th>Campus</th><th>Web</th>
    <th>Level</th><th>Avail</th><th>Cap</th><th>Waitlist</th>
    <th>Date</th><th>Day</th><th>Time</th><th>Bldg</th><th>Room</th><th>Instructor</th><th>Medium</th>
  </tr>
  <tr>
    <td>20201</td><td>C01</td><td>3</td><td>Main Campus</td><td>Y</td>
    <td>B</td><td>12</td><td>60</td><td>Y</td>
    <td>11/01/2027 - 17/04/2027</td><td>R</td><td>13:00 - 15:50</td><td>YEUNG</td><td>LT-7</td><td>LAM Ho</td><td>English</td>
  </tr>
</table>
</body>
</html>
"""

BWCKSCHD_OVERVIEW_HTML = """<!DOCTYPE html>
<html>
<body>
<table class="datadisplaytable" summary="This layout table is used to present the sections found">
  <tr>
    <th class="ddtitle" scope="colgroup">
      <a href="/pls/PROD/bwckschd.p_disp_detail_sched?term_in=202702&amp;crn_in=30101">Machine Learning - 30101 - CS 4487 - C01</a>
    </th>
  </tr>
  <tr>
    <td class="dddefault">
      <span>Associated Term:</span> Semester B 2026/27<br>
      <span>Levels:</span> Bachelor's Degree<br>
      Main Campus<br>
      3.000 Credits<br>
      <table class="datadisplaytable" summary="This table lists the scheduled meeting times and assigned instructors for this class.">
        <caption class="captiontext">Scheduled Meeting Times</caption>
        <tr>
          <th class="ddheader">Type</th>
          <th class="ddheader">Time</th>
          <th class="ddheader">Days</th>
          <th class="ddheader">Where</th>
          <th class="ddheader">Date Range</th>
          <th class="ddheader">Schedule Type</th>
          <th class="ddheader">Instructors</th>
        </tr>
        <tr>
          <td class="dddefault">Class</td>
          <td class="dddefault">2:00 pm - 4:50 pm</td>
          <td class="dddefault">T</td>
          <td class="dddefault">YEUNG LT-12</td>
          <td class="dddefault">Jan 11, 2027 - Apr 17, 2027</td>
          <td class="dddefault">Lecture</td>
          <td class="dddefault">CHAN Antoni (P)</td>
        </tr>
      </table>
    </td>
  </tr>
  <tr>
    <th class="ddtitle" scope="colgroup">
      <a href="/pls/PROD/bwckschd.p_disp_detail_sched?term_in=202702&amp;crn_in=30102">Machine Learning - 30102 - CS 4487 - T01</a>
    </th>
  </tr>
  <tr>
    <td class="dddefault">
      <span>Associated Term:</span> Semester B 2026/27<br>
      <span>Levels:</span> Bachelor's Degree<br>
      Main Campus<br>
      0.000 Credits<br>
      <table class="datadisplaytable">
        <caption class="captiontext">Scheduled Meeting Times</caption>
        <tr>
          <th class="ddheader">Type</th><th class="ddheader">Time</th><th class="ddheader">Days</th>
          <th class="ddheader">Where</th><th class="ddheader">Date Range</th>
          <th class="ddheader">Schedule Type</th><th class="ddheader">Instructors</th>
        </tr>
        <tr>
          <td class="dddefault">Class</td>
          <td class="dddefault">TBA</td>
          <td class="dddefault">TBA</td>
          <td class="dddefault">TBA</td>
          <td class="dddefault">Jan 11, 2027 - Apr 17, 2027</td>
          <td class="dddefault">Tutorial</td>
          <td class="dddefault">TBA</td>
        </tr>
      </table>
    </td>
  </tr>
</table>
</body>
</html>
"""

BWCKSCHD_DETAIL_30101_HTML = """<!DOCTYPE html>
<html>
<body>
<table class="datadisplaytable" summary="This table is used to present the detailed class information.">
  <caption class="captiontext">Detailed Class Information</caption>
  <tr>
    <th class="ddlabel" scope="row">Machine Learning - 30101 - CS 4487 - C01</th>
  </tr>
  <tr>
    <td class="dddefault">
      <span class="fieldlabeltext">Associated Term:</span> Semester B 2026/27<br>
      <span class="fieldlabeltext">Levels:</span> Bachelor's Degree<br>
      Main Campus<br>
      3.000 Credits<br>
      <table class="datadisplaytable" summary="This layout table is used to present the seating numbers.">
        <caption class="captiontext">Registration Availability</caption>
        <tr>
          <th class="ddheader"></th>
          <th class="ddheader">Capacity</th>
          <th class="ddheader">Actual</th>
          <th class="ddheader">Remaining</th>
        </tr>
        <tr>
          <th class="ddlabel">Seats</th>
          <td class="dddefault">80</td>
          <td class="dddefault">62</td>
          <td class="dddefault">18</td>
        </tr>
        <tr>
          <th class="ddlabel">Waitlist Seats</th>
          <td class="dddefault">10</td>
          <td class="dddefault">0</td>
          <td class="dddefault">10</td>
        </tr>
      </table>
      <span class="fieldlabeltext">Restrictions:</span><br>
      Must be enrolled in one of the following Majors:<br>
      Computer Science (CSC)<br>
      <span class="fieldlabeltext">Mutual Exclusion:</span><br>
      CS 5487<br>
      <span class="fieldlabeltext">Prerequisites:</span><br>
      ( Undergraduate level CS 3334 Minimum Grade of D and Undergraduate level MA 2185 Minimum Grade of D )
    </td>
  </tr>
</table>
</body>
</html>
"""

FAKE_PII_NAME = "CHAN Tai Man"
FAKE_PII_SID = "55987654"
FAKE_PII_EID = "taimchan2"
FAKE_PII_EMAIL = "taimchan2-c@my.cityu.edu.hk"
FAKE_PII_GPA_VAL = "3.87"

DEGREEWORKS_HTML_FIXTURE = f"""<!DOCTYPE html>
<html>
<head><title>DegreeWorks Audit</title></head>
<body>
<table>
  <tr><th>Student Name</th><td>{FAKE_PII_NAME}</td><th>Student ID</th><td>{FAKE_PII_SID}</td></tr>
  <tr><th>Electronic ID</th><td>{FAKE_PII_EID}</td><th>Email</th><td>{FAKE_PII_EMAIL}</td></tr>
  <tr><th>Overall GPA</th><td>{FAKE_PII_GPA_VAL}</td><th>CGPA</th><td>3.91</td></tr>
  <tr><th>Major</th><td>BSc in Computer Science (CSC)</td><th>Cohort</th><td>2023</td></tr>
  <tr><th>Credits Applied</th><td>99.0</td><th>Credits Required</th><td>120.0</td></tr>
</table>

<h2>Core Courses</h2>
<table>
  <tr><th>Course</th><th>Title</th><th>Grade</th><th>Credits</th><th>Term</th></tr>
  <tr><td>CS 1302</td><td>Introduction to Computer Programming</td><td>A+</td><td>3</td><td>Sem A 2023/24</td></tr>
  <tr><td>CS 2115</td><td>Computer Organization</td><td>A-</td><td>3</td><td>Sem A 2023/24</td></tr>
  <tr><td>CS 2310</td><td>Computer Programming</td><td>B+</td><td>3</td><td>Sem B 2023/24</td></tr>
  <tr><td>CS 2312</td><td>Problem Solving and Programming</td><td>A</td><td>3</td><td>Sem A 2024/25</td></tr>
  <tr><td>CS 2402</td><td>Introduction to Computational Probability Modeling</td><td>B</td><td>3</td><td>Sem B 2024/25</td></tr>
  <tr><td>CS 3103</td><td>Operating Systems</td><td>B+</td><td>3</td><td>Sem A 2025/26</td></tr>
  <tr><td>CS 3201</td><td>Computer Networks</td><td>A-</td><td>3</td><td>Sem A 2025/26</td></tr>
  <tr><td>CS 3334</td><td>Data Structures</td><td>A</td><td>3</td><td>Sem B 2024/25</td></tr>
  <tr><td>CS 3342</td><td>Software Design</td><td>B</td><td>3</td><td>Sem A 2025/26</td></tr>
  <tr><td>CS 3343</td><td>Software Engineering Practice</td><td>B+</td><td>3</td><td>Sem B 2025/26</td></tr>
  <tr><td>CS 3402</td><td>Database Systems</td><td>A-</td><td>3</td><td>Sem B 2025/26</td></tr>
  <tr><td>MA 1200</td><td>Calculus and Basic Linear Algebra I</td><td>A</td><td>3</td><td>Sem A 2023/24</td></tr>
  <tr><td>MA 1201</td><td>Calculus and Basic Linear Algebra II</td><td>B+</td><td>3</td><td>Sem B 2023/24</td></tr>
  <tr><td>MA 2185</td><td>Discrete Mathematics</td><td>A</td><td>3</td><td>Sem A 2024/25</td></tr>
  <tr><td>CS 4487</td><td>Machine Learning</td><td>IP</td><td>(3)</td><td>Sem B 2026/27</td></tr>
  <tr><td>GE 1501</td><td>Chinese Civilisation - History and Philosophy</td><td>IP</td><td>(3)</td><td>Sem B 2026/27</td></tr>
</table>

<h2>Insufficient / Withdrawn</h2>
<table>
  <tr><td>CS 4280</td><td>Information Security</td><td>W</td><td>0</td><td>Sem A 2025/26</td></tr>
</table>

<h2>Remaining Requirements</h2>
<table>
  <tr><td>Major Electives</td><td>Still needed: 9 Credits in CS 4486 or 4487 or 4491 or 4493 or 4296 or 4386 or 4280</td></tr>
  <tr><td>Gateway Education Area 2</td><td>Still needed: 3 Credits in Area 2</td></tr>
  <tr><td>Core Requirement</td><td>Still needed: 1 Class in CS 4335</td></tr>
</table>

<h2>Exceptions</h2>
<table>
  <tr><td>Also Allow CS 4493 in Major Electives by Dr. Smith on 12/01/2026 ({FAKE_PII_EMAIL})</td></tr>
</table>
</body>
</html>
"""

DEGREEWORKS_TEXT_FIXTURE = f"""
Student Name: {FAKE_PII_NAME}
Student ID: {FAKE_PII_SID}
EID: {FAKE_PII_EID}
Email: {FAKE_PII_EMAIL}
Overall GPA: {FAKE_PII_GPA_VAL}   SGPA: 3.95
Major: Computer Science (CSC)
Cohort: 2023
Credits Applied: 99
Credits Required: 120

Completed Courses
CS 1302 Introduction to Computer Programming A+ 3 Sem A 2023/24
CS 2115 Computer Organization A- 3 Sem A 2023/24
CS 2310 Computer Programming B+ 3 Sem B 2023/24
CS 3334 Data Structures A 3 Sem B 2024/25
MA 2185 Discrete Mathematics A 3 Sem A 2024/25
CS 3103 Operating Systems B 3 Sem A 2025/26
CS 3402 Database Systems A- 3 Sem B 2025/26

In-Progress
CS 4487 Machine Learning IP (3) Sem B 2026/27
GE 2340 Artificial Intelligence IP (3) Sem B 2026/27

Major Electives
Still needed: 6 Credits in CS 4486 or 4487 or
4491 or 4493 or 4296 or 4386

Gateway Education Distributional Area 1
Still needed: 3 Credits in Area 1

Upper-Level CS Pool
Still needed: 3 Credits in CS 4@@@
"""


def _assert_zero_pii(test_case: unittest.TestCase, payload: Any) -> None:
    """Assert that none of our synthetic PII strings or forbidden JSON keys appear."""
    serialized = json.dumps(payload, ensure_ascii=False)
    for token in (FAKE_PII_NAME, FAKE_PII_SID, FAKE_PII_EID, FAKE_PII_EMAIL, FAKE_PII_GPA_VAL, "3.91", "3.95"):
        test_case.assertNotIn(token, serialized, f"Leaked PII token {token!r} in output")
    test_case.assertIsNone(
        re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", serialized),
        "Email address leaked into output",
    )
    test_case.assertIsNone(
        re.search(r"(?<!\d)\d{8}(?!\d)", serialized),
        "8-digit student ID leaked into output",
    )
    test_case.assertIsNone(
        re.search(r'"(?:student_name|student_id|grade|gpa|cgpa|sgpa|email)"\s*:', serialized, re.IGNORECASE),
        "Forbidden PII key leaked into output",
    )


# ---------------------------------------------------------------------------
# 1. CRN Scraper & Catalog Schema Tests
# ---------------------------------------------------------------------------


class TestCRNScraperAndCatalog(unittest.TestCase):
    def test_existing_catalog_passes_validation_and_cwd_independent_status(self) -> None:
        self.assertTrue(DEFAULT_CATALOG_PATH.is_file(), f"Missing {DEFAULT_CATALOG_PATH}")
        raw = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
        report = validate_catalog_data(raw)
        self.assertTrue(report["valid"], f"Existing catalog failed validation: {report['errors'][:10]}")
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["stats"]["term"], "202702")
        self.assertEqual(report["stats"]["total_courses"], 900)
        self.assertGreater(report["stats"]["total_sections"], 2000)

        # CWD-independent check_catalog_status from /tmp
        old_cwd = os.getcwd()
        try:
            os.chdir("/tmp")
            status = check_catalog_status()
        finally:
            os.chdir(old_cwd)
        self.assertTrue(status["exists"])
        self.assertTrue(status["valid"])
        self.assertEqual(status["total_courses"], 900)
        self.assertEqual(status["term"], "202702")

    def test_check_catalog_status_missing_and_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.json"
            st_missing = check_catalog_status(missing)
            self.assertFalse(st_missing["exists"])
            self.assertFalse(st_missing["valid"])
            self.assertTrue(st_missing["errors"])

            corrupt = Path(tmp) / "corrupt.json"
            corrupt.write_text("{not valid json", encoding="utf-8")
            st_corrupt = check_catalog_status(corrupt)
            self.assertTrue(st_corrupt["exists"])
            self.assertFalse(st_corrupt["valid"])
            self.assertTrue(st_corrupt["errors"])

    def test_validate_catalog_data_catches_schema_errors(self) -> None:
        bad = validate_catalog_data({"term": "202702", "courses": []})
        self.assertFalse(bad["valid"])
        self.assertTrue(any("semester" in e for e in bad["errors"]))
        self.assertTrue(any("total_courses" in e for e in bad["errors"]))
        self.assertTrue(any("empty" in e for e in bad["errors"]))

    def test_parse_hwscrssh_overview_and_detail_html(self) -> None:
        courses = parse_overview_html(HWSCRSSH_OVERVIEW_HTML, term="202702")
        self.assertEqual({c["full_code"] for c in courses}, {"CS3103", "CS4493"})
        cs3103 = next(c for c in courses if c["full_code"] == "CS3103")
        self.assertEqual(cs3103["subject"], "CS")
        self.assertEqual(cs3103["course_code"], "3103")
        self.assertEqual(cs3103["credit"], 3)
        self.assertEqual(cs3103["web_enabled"], "Y")
        self.assertEqual(cs3103["avail"], 45)
        self.assertEqual(cs3103["cap"], 120)

        det3103 = parse_detail_html(HWSCRSSH_DETAIL_CS3103_HTML)
        self.assertIn("CS2115", det3103["prerequisites"])
        self.assertIn("CS3104", det3103["exclusive_courses"])
        self.assertEqual(len(det3103["sections"]), 4)

        ta1 = next(s for s in det3103["sections"] if s["section"] == "TA1")
        self.assertEqual(len(ta1["meetings"]), 2)
        self.assertEqual([m["day_of_week"] for m in ta1["meetings"]], [3, 5])
        self.assertEqual(ta1["restrictions"], ["only for Major: CSC, CSC1"])

        ta2 = next(s for s in det3103["sections"] if s["section"] == "TA2")
        self.assertEqual(len(ta2["meetings"]), 1)
        self.assertEqual(ta2["meetings"][0]["day_of_week"], 0)
        self.assertEqual(ta2["meetings"][0]["start_time"], "TBA")

        catalog_payload = build_catalog_from_html(
            overview_html=HWSCRSSH_OVERVIEW_HTML,
            detail_html_by_code={
                "CS3103": HWSCRSSH_DETAIL_CS3103_HTML,
                "CS4493": HWSCRSSH_DETAIL_CS4493_HTML,
            },
            term="202702",
        )
        val = validate_catalog_data(catalog_payload)
        self.assertTrue(val["valid"], f"Generated hwscrssh catalog invalid: {val['errors']}")
        self.assertEqual(catalog_payload["total_courses"], 2)
        self.assertEqual(catalog_payload["semester"], "Semester B 2026/27")

    def test_parse_bwckschd_overview_and_detail_html(self) -> None:
        courses = parse_overview_html(BWCKSCHD_OVERVIEW_HTML, term="202702")
        self.assertEqual(len(courses), 1)
        cs4487 = courses[0]
        self.assertEqual(cs4487["full_code"], "CS4487")
        self.assertEqual(cs4487["credit"], 3)
        self.assertEqual(len(cs4487["sections"]), 2)

        c01 = next(s for s in cs4487["sections"] if s["section"] == "C01")
        self.assertEqual(c01["crn"], "30101")
        self.assertEqual(len(c01["meetings"]), 1)
        mtg = c01["meetings"][0]
        self.assertEqual(mtg["day_code"], "T")
        self.assertEqual(mtg["day_of_week"], 2)
        self.assertEqual(mtg["start_time"], "14:00")
        self.assertEqual(mtg["end_time"], "16:50")
        self.assertEqual(mtg["building"], "YEUNG")
        self.assertEqual(mtg["room"], "LT-12")
        self.assertEqual(mtg["date_range"], "11/01/2027 - 17/04/2027")
        self.assertEqual(mtg["instructor"], "CHAN Antoni")

        t01 = next(s for s in cs4487["sections"] if s["section"] == "T01")
        self.assertEqual(t01["meetings"][0]["day_of_week"], 0)
        self.assertEqual(t01["meetings"][0]["start_time"], "TBA")

        # Merge detail HTML (seats, waitlist, verbose prereqs, mutual exclusion, restrictions)
        catalog_payload = build_catalog_from_html(
            overview_html=BWCKSCHD_OVERVIEW_HTML,
            detail_html_by_code=[BWCKSCHD_DETAIL_30101_HTML],
            term="202702",
        )
        val = validate_catalog_data(catalog_payload)
        self.assertTrue(val["valid"], f"Generated bwckschd catalog invalid: {val['errors']}")
        merged = catalog_payload["courses"][0]
        self.assertEqual(merged["prerequisites"], "(CS3334 and MA2185)")
        self.assertEqual(merged["exclusive_courses"], "CS5487")
        merged_c01 = next(s for s in merged["sections"] if s["crn"] == "30101")
        self.assertEqual(merged_c01["cap"], 80)
        self.assertEqual(merged_c01["avail"], 18)
        self.assertEqual(merged_c01["waitlist_avail"], "Y")
        self.assertIn("only for Major: CSC", merged_c01["restrictions"])

    def test_parse_html_directory_and_scrape_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            html_dir = Path(tmp) / "raw"
            detail_dir = Path(tmp) / "detail"
            out_json = Path(tmp) / "out_catalog.json"
            html_dir.mkdir()
            detail_dir.mkdir()

            (html_dir / "CS.html").write_text(HWSCRSSH_OVERVIEW_HTML, encoding="utf-8")
            (detail_dir / "CS3103.html").write_text(HWSCRSSH_DETAIL_CS3103_HTML, encoding="utf-8")
            (detail_dir / "CS4493.html").write_text(HWSCRSSH_DETAIL_CS4493_HTML, encoding="utf-8")

            parsed = parse_html_directory(html_dir, term="202702", detail_dir=detail_dir)
            self.assertTrue(validate_catalog_data(parsed)["valid"])
            self.assertEqual(parsed["total_courses"], 2)

            scraped = scrape_catalog(
                term="202702",
                from_html_dir=html_dir,
                detail_html_dir=detail_dir,
                output_path=out_json,
                verbose=False,
            )
            self.assertTrue(out_json.is_file())
            self.assertEqual(scraped["total_courses"], 2)

    def test_helpers_term_time_and_cookie_resolution(self) -> None:
        self.assertEqual(term_to_semester_label("202702"), "Semester B 2026/27")
        self.assertEqual(term_to_semester_label("202609"), "Semester A 2026/27")
        self.assertEqual(term_to_semester_label("202606"), "Summer Term 2025/26")

        tr = parse_time_range("2:30 pm - 5:20 pm")
        self.assertIsNotNone(tr)
        assert tr is not None
        self.assertEqual(tr["start_time"], "14:30")
        self.assertEqual(tr["end_time"], "17:20")

        with tempfile.TemporaryDirectory() as tmp:
            cfile = Path(tmp) / "cookie.txt"
            cfile.write_text("SESSID=from_file\n", encoding="utf-8")
            self.assertEqual(resolve_banweb_cookie(cookie="SESSID=explicit"), "SESSID=explicit")
            self.assertEqual(resolve_banweb_cookie(cookie_file=cfile), "SESSID=from_file")

            old_env = os.environ.get(COOKIE_ENV_VAR)
            try:
                os.environ[COOKIE_ENV_VAR] = "SESSID=from_env"
                self.assertEqual(resolve_banweb_cookie(), "SESSID=from_env")
            finally:
                if old_env is None:
                    os.environ.pop(COOKIE_ENV_VAR, None)
                else:
                    os.environ[COOKIE_ENV_VAR] = old_env

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed in current Python interpreter")
    def test_generated_catalog_loads_via_attention_catalog_and_builds_combos(self) -> None:
        if str(ATTENTION_DIR) not in sys.path:
            sys.path.insert(0, str(ATTENTION_DIR))
        from src.catalog import (
            build_course_combos,
            check_exclusive,
            check_prerequisites,
            load_catalog,
        )

        payload = build_catalog_from_html(
            overview_html=[HWSCRSSH_OVERVIEW_HTML, BWCKSCHD_OVERVIEW_HTML],
            detail_html_by_code=[
                HWSCRSSH_DETAIL_CS3103_HTML,
                HWSCRSSH_DETAIL_CS4493_HTML,
                BWCKSCHD_DETAIL_30101_HTML,
            ],
            term="202702",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cat_file = Path(tmp) / "generated_catalog.json"
            cat_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            loaded = load_catalog(cat_file)

        self.assertEqual(set(loaded.keys()), {"CS3103", "CS4493", "CS4487"})

        # CS3103: CA1 + TA1 paired for CSC; TA2 (TBA) and CB1 (Minor: COMP) excluded
        combos_3103 = build_course_combos(loaded["CS3103"], major="CSC")
        self.assertEqual([tuple(c.sections) for c in combos_3103], [("CA1", "TA1")])
        self.assertEqual(combos_3103[0].credit, 3.0)
        self.assertTrue(check_prerequisites(loaded["CS3103"]["prerequisites"], {"CS2115", "CS2310"}))
        self.assertFalse(check_prerequisites(loaded["CS3103"]["prerequisites"], {"CS2115"}))
        self.assertFalse(check_exclusive(loaded["CS3103"]["exclusive_courses"], {"CS3104"}))
        self.assertTrue(check_exclusive(loaded["CS3103"]["exclusive_courses"], {"CS2115"}))

        # CS4487 (from bwckschd): C01 has valid meeting, T01 is TBA -> only C01 combo
        combos_4487 = build_course_combos(loaded["CS4487"], major="CSC")
        self.assertEqual(len(combos_4487), 1)
        self.assertEqual(combos_4487[0].crns, ["30101"])
        self.assertTrue(check_prerequisites(loaded["CS4487"]["prerequisites"], {"CS3334", "MA2185"}))
        self.assertFalse(check_exclusive(loaded["CS4487"]["exclusive_courses"], {"CS5487"}))


# ---------------------------------------------------------------------------
# 2. DegreeWorks Parser, PII Scrubbing, and Solver Integration Tests
# ---------------------------------------------------------------------------


class TestDegreeWorksPipeline(unittest.TestCase):
    def test_parse_courses_omitted_dept_shorthand_and_non_dept_filtering(self) -> None:
        self.assertEqual(
            parse_courses_from_text("Still needed: 3 Credits in CS 4486 or 4487 or 4493"),
            ["CS4486", "CS4487", "CS4493"],
        )
        self.assertEqual(
            parse_courses_from_text("CS 4486, 4487, MA 2172 or 2185"),
            ["CS4486", "CS4487", "MA2172", "MA2185"],
        )
        # Academic years and non-department words must NOT produce fake course codes
        self.assertEqual(
            parse_courses_from_text("Cohort 2023 Year 2024 Sem 2026/27 Area 1001"),
            [],
        )

    def test_parse_html_audit_courses_requirements_ge_and_pii_stripping(self) -> None:
        audit = parse_degreeworks_html(DEGREEWORKS_HTML_FIXTURE)
        _assert_zero_pii(self, audit)

        self.assertEqual(audit["major"], "CSC")
        self.assertEqual(audit["cohort"], 2023)
        self.assertEqual(audit["credits_applied"], 99.0)
        self.assertEqual(audit["credits_required"], 120.0)

        self.assertIn("CS1302", audit["completed_courses"])
        self.assertIn("CS3334", audit["completed_courses"])
        self.assertIn("MA2185", audit["completed_courses"])
        self.assertIn("CS4487", audit["in_progress_courses"])
        self.assertIn("GE1501", audit["in_progress_courses"])
        # Withdrawn course in Insufficient section must NOT be marked completed or IP
        self.assertNotIn("CS4280", audit["completed_courses"])
        self.assertNotIn("CS4280", audit["in_progress_courses"])

        reqs = audit["still_needed_requirements"]
        self.assertEqual(len(reqs), 3)
        elec_req = next(r for r in reqs if r["type"] == "elective_pool")
        self.assertEqual(elec_req["required_credits"], 9)
        self.assertIn("CS4486", elec_req["available_courses"])
        self.assertIn("CS4487", elec_req["available_courses"])
        self.assertIn("CS4493", elec_req["available_courses"])

        ge_req = next(r for r in reqs if r["type"] == "ge_area")
        self.assertEqual(ge_req["ge_area"], "Area 2")

        core_req = next(r for r in reqs if r["type"] == "core_course")
        self.assertEqual(core_req["available_courses"], ["CS4335"])

        # Exceptions scrubbed of PII & staff attribution
        self.assertTrue(audit["exceptions"])
        self.assertNotIn("Dr. Smith", " ".join(audit["exceptions"]))

    def test_parse_text_audit_shorthand_wildcards_and_pii_stripping(self) -> None:
        audit = parse_degreeworks_text(DEGREEWORKS_TEXT_FIXTURE)
        _assert_zero_pii(self, audit)

        self.assertEqual(audit["major"], "CSC")
        self.assertEqual(audit["cohort"], 2023)
        self.assertIn("CS3334", audit["completed_courses"])
        self.assertIn("MA2185", audit["completed_courses"])
        self.assertIn("CS4487", audit["in_progress_courses"])
        self.assertIn("GE2340", audit["in_progress_courses"])

        reqs = audit["still_needed_requirements"]
        elec = next(r for r in reqs if "4486" in " ".join(r["available_courses"]))
        self.assertEqual(elec["required_credits"], 6)
        self.assertIn("CS4491", elec["available_courses"])
        self.assertIn("CS4493", elec["available_courses"])

        ge_req = next(r for r in reqs if r["ge_area"] == "Area 1")
        self.assertEqual(ge_req["type"], "ge_area")

        wc_req = next(r for r in reqs if r["wildcard_patterns"])
        self.assertIn("CS4*", wc_req["wildcard_patterns"])

    def test_sanitize_audit_dict_strips_forbidden_keys_and_pii(self) -> None:
        dirty = {
            "student_name": FAKE_PII_NAME,
            "student_id": FAKE_PII_SID,
            "email": FAKE_PII_EMAIL,
            "gpa": 3.87,
            "cgpa": 3.91,
            "major": "Computer Science",
            "cohort": 2023,
            "completed_or_in_progress": [
                {"course_code": "CS 3334", "grade": "A+", "status": "A+"},
                {"course_code": "CS 4487", "grade": "IP", "status": "IP"},
            ],
            "still_needed_requirements": [
                {
                    "requirement_name": f"Major Electives {FAKE_PII_EMAIL}",
                    "required_credits": 6,
                    "available_courses": ["CS 4493", "CS 4296", "CS 4386"],
                }
            ],
            "exceptions": [
                {"note": f"Waive prereq for {FAKE_PII_SID}", "student_name": FAKE_PII_NAME}
            ],
        }
        cleaned = sanitize_audit_dict(dirty)
        _assert_zero_pii(self, cleaned)
        self.assertEqual(cleaned["completed_courses"], ["CS3334"])
        self.assertEqual(cleaned["in_progress_courses"], ["CS4487"])

    def test_parse_responsive_degreeworks_dom_and_keyed_catalog_dict(self) -> None:
        responsive_html = f"""<!DOCTYPE html>
        <html><body>
          <div role="row"><div role="cell">Student Name</div><div role="cell">{FAKE_PII_NAME}</div></div>
          <div role="row"><div role="cell">Major</div><div role="cell">CSC</div></div>
          <div role="row"><div role="cell">Cohort</div><div role="cell">2024</div></div>
          <div role="row" aria-label="Complete">
            <div role="cell">CS 3334</div><div role="cell">Data Structures</div><div role="cell">A</div><div role="cell">3</div>
          </div>
          <div role="row" class="in-progress-row" aria-label="In-progress">
            <div role="cell">CS 4487</div><div role="cell">Machine Learning</div><div role="cell">IP</div><div role="cell">(3)</div>
          </div>
          <div role="row">
            <div role="cell">Major Electives</div>
            <div role="cell">Still needed: 3 Credits in CS 4493 or 4296</div>
          </div>
        </body></html>
        """
        raw_cat = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
        keyed_cat = {c["full_code"].upper(): c for c in raw_cat["courses"]}

        with tempfile.TemporaryDirectory() as tmp:
            html_file = Path(tmp) / "dw_responsive.html"
            html_file.write_text(responsive_html, encoding="utf-8")
            res = load_degreeworks_file(html_file, major="CSC", target_credits=9.0, catalog=keyed_cat)

        _assert_zero_pii(self, res)
        self.assertIn("CS3334", res["completed_courses"])
        self.assertIn("CS4487", res["in_progress_courses"])
        self.assertTrue(res["custom_slots"])
        self.assertIn("CS4493", res["custom_slots"][0]["courses"])

    def test_parse_live_ellucian_mui_degreeworks_dom_patterns(self) -> None:
        """Regression test for real CityU DegreeWorks Ellucian React/MUI DOM patterns (#15)."""
        ellucian_html = f"""<!DOCTYPE html>
        <html>
        <body>
          <input id="degree" value="BSc in Computer Science" />
          <dl class="student-header">
            <div><dt>Student ID</dt><dd>{FAKE_PII_SID}</dd></div>
            <div><dt>Name</dt><dd>{FAKE_PII_NAME}</dd></div>
            <div><dt>Email</dt><dd>{FAKE_PII_EMAIL}</dd></div>
            <div><dt>CGPA</dt><dd>3.91</dd></div>
            <div><dt>Advisor</dt><dd>Dr. Academic Advisor</dd></div>
            <div><dt>College</dt><dd>College of Computing</dd></div>
            <div><dt>Major</dt><dd>Computer Science</dd></div>
            <div><dt>Cohort</dt><dd>Sem A 2023</dd></div>
            <div><dt>Max Credits Permitted</dt><dd>144</dd></div>
          </dl>

          <div class="MuiAccordion-root">
            <div class="MuiAccordionSummary-root">
              <h3 id="block-degree">Degree in Bachelor of Science <span id="block-degree_statusLabel">INCOMPLETE</span></h3>
              <span>Credits required:</span> 120
              <span>Credits applied: </span> 108
            </div>
            <table class="MuiTable-root">
              <tr>
                <th scope="row"><span>Not complete</span><p>Gateway Education</p></th>
                <td><p>Still needed:</p></td>
                <td colspan="4">See Gateway Education section</td>
              </tr>
            </table>
          </div>

          <div class="MuiAccordion-root">
            <div class="MuiAccordionSummary-root">
              <h3 id="block-major">Major in Computer Science <span id="block-major_statusLabel">INCOMPLETE</span></h3>
              <span>Credits required:</span> 75
              <span>Credits applied: </span> 66
            </div>
            <table class="MuiTable-root">
              <thead>
                <tr><th>Requirement</th><th>Course</th><th>Title</th><th>Grade</th><th>Credits</th><th>Term</th></tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row" rowspan="4">
                    <span>When the in-progress classes are completed, this requirement will be complete.</span>
                    <p>Core Courses</p>
                  </th>
                  <td>CS 2115</td><td>Computer Organization</td><td>TR</td><td>3</td><td>Sem A 2023/24</td>
                </tr>
                <tr>
                  <td colspan="5">Satisfied by: EXT 1001 - External Transfer Architecture</td>
                </tr>
                <tr>
                  <td>CS 2310</td><td>Computer Programming</td><td>B*</td><td>0</td><td>Sem B 2023/24</td>
                </tr>
                <tr>
                  <td>CS 4182</td><td>Final Year Project</td><td>NA</td><td>(6)</td><td>Sem B 2026/27</td>
                </tr>
                <tr>
                  <th scope="row" rowspan="3">
                    <p><span>Choose 18 Credit Units From the Elective List Not complete</span>Choose 18 Credit Units From the Elective List</p>
                  </th>
                  <td>CS 3334</td><td>Data Structures</td><td>A-</td><td>3</td><td>Sem B 2024/25</td>
                </tr>
                <tr>
                  <td>CS 4487</td><td>Machine Learning</td><td>NA</td><td>(3)</td><td>Sem B 2026/27</td>
                </tr>
                <tr>
                  <td><p>Still needed:</p></td>
                  <td colspan="4">
                    6 Credits in
                    <a href="https://banweb.cityu.edu.hk/cityu/stu/common/dw/course.htm?CS4493.htm">CS 4493</a> or
                    <a href="https://banweb.cityu.edu.hk/cityu/stu/common/dw/course.htm?CS4296.htm">4296</a> or
                    <a href="https://banweb.cityu.edu.hk/cityu/stu/common/dw/course.htm?CS4386.htm">Game AI Elective</a>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <div class="MuiAccordion-root">
            <div class="MuiAccordionSummary-root">
              <h3 id="block-ip">In-progress <span id="block-ip_statusLabel">IN-PROGRESS</span></h3>
            </div>
            <table class="MuiTable-root">
              <tr><th>Course</th><th>Title</th><th>Grade</th><th>Credits</th><th>Term</th></tr>
              <tr><td>CS 4182</td><td>Final Year Project</td><td>NA</td><td>(6)</td><td>Sem B 2026/27</td></tr>
              <tr><td>GE 2340</td><td>Artificial Intelligence</td><td>NA</td><td>(3)</td><td>Sem B 2026/27</td></tr>
            </table>
          </div>

          <div class="MuiAccordion-root">
            <div class="MuiAccordionSummary-root">
              <h3 id="block-excluded">Excluded <span id="block-excluded_statusLabel">COMPLETE</span></h3>
            </div>
            <table class="MuiTable-root">
              <tr><th>Course</th><th>Title</th><th>Grade</th><th>Credits</th><th>Term</th></tr>
              <tr><td>CS 9999</td><td>Excluded Dummy Course</td><td>IP</td><td>0</td><td>Sem B 2026/27</td></tr>
              <tr><td>GE 9998</td><td>Excluded NA Course</td><td>NA</td><td>0</td><td>Sem B 2026/27</td></tr>
            </table>
          </div>
        </body>
        </html>
        """

        audit = parse_degreeworks_html(ellucian_html)
        _assert_zero_pii(self, audit)
        self.assertNotIn("Dr. Academic Advisor", json.dumps(audit))

        # 1. Header metadata from <dt>/<dd> and top-level Degree accordion
        self.assertEqual(audit["major"], "CSC")
        self.assertEqual(audit.get("college"), "CC")
        self.assertEqual(audit["cohort"], 2023)
        self.assertEqual(audit["max_credits"], 144.0)
        self.assertEqual(audit["credits_required"], 120.0)
        self.assertEqual(audit["credits_applied"], 108.0)

        # 2. Course status classification: TR, B*, NA+(N), Satisfied-by skip, Excluded skip
        self.assertIn("CS2115", audit["completed_courses"])
        self.assertIn("CS2310", audit["completed_courses"])
        self.assertIn("CS3334", audit["completed_courses"])
        self.assertNotIn("EXT1001", audit["completed_courses"])
        self.assertNotIn("EXT1001", audit["in_progress_courses"])

        self.assertIn("CS4182", audit["in_progress_courses"])
        self.assertIn("CS4487", audit["in_progress_courses"])
        self.assertIn("GE2340", audit["in_progress_courses"])
        self.assertNotIn("CS4182", audit["completed_courses"])
        self.assertNotIn("CS4487", audit["completed_courses"])

        # Excluded block courses must NOT leak into completed or in_progress
        self.assertNotIn("CS9999", audit["completed_courses"])
        self.assertNotIn("CS9999", audit["in_progress_courses"])
        self.assertNotIn("GE9998", audit["completed_courses"])
        self.assertNotIn("GE9998", audit["in_progress_courses"])

        # 3. rowspan-inherited requirement name (nested screen-reader span deduped!) + course.htm href + See-section filtered
        reqs = audit["still_needed_requirements"]
        self.assertEqual(len(reqs), 1, f"Expected 1 requirement (See section filtered), got: {reqs}")
        elec = reqs[0]
        self.assertEqual(elec["requirement_name"], "Choose 18 Credit Units From the Elective List")
        self.assertNotIn("Not complete", elec["requirement_name"])
        self.assertEqual(elec["required_credits"], 6)
        # CS4493 (full text + href), CS4296 (omitted prefix + href), CS4386 (href-only!)
        self.assertEqual(set(elec["available_courses"]), {"CS4493", "CS4296", "CS4386"})

        # 4. Plain-text NA + (3) and B* 0 and Excluded section regression
        plain_cityu = "\n".join(
            [
                "Major: Computer Science",
                "Cohort: 2023",
                "Max Credits Permitted: 144",
                "CS 2310 Computer Programming B* 0 Sem B 2023/24",
                "CS 2115 Computer Organization TR 3 Sem A 2023/24",
                "Satisfied by: EXT 1001 Transfer Course",
                "CS 4487 Machine Learning NA (3) Sem B 2026/27",
                "Excluded",
                "CS 9999 Excluded Course IP 0 Sem B 2026/27",
            ]
        )
        txt_audit = parse_degreeworks_text(plain_cityu)
        self.assertEqual(txt_audit["completed_courses"], ["CS2115", "CS2310"])
        self.assertEqual(txt_audit["in_progress_courses"], ["CS4487"])
        self.assertNotIn("CS9999", txt_audit["in_progress_courses"])
        self.assertNotIn("EXT1001", txt_audit["completed_courses"])

        # 5. End-to-end ingestion against real catalog
        ing = ingest_degreeworks(
            ellucian_html,
            content_type="html",
            major="CSC",
            target_credits=6.0,
            catalog=DEFAULT_CATALOG_PATH,
        )
        _assert_zero_pii(self, ing)
        self.assertTrue(ing["ok"])
        self.assertEqual(len(ing["custom_slots"]), 2)
        self.assertIn("CS4493", ing["custom_slots"][0]["courses"])

    def test_multi_major_multi_college_normalization_and_zero_forced_csc(self) -> None:
        # Major normalizer
        self.assertEqual(normalize_major("Computer Science"), "CSC")
        self.assertEqual(normalize_major("Accountancy"), "AC")
        self.assertEqual(normalize_major("Electrical Engineering"), "EE")
        self.assertEqual(normalize_major("Electronic and Electrical Engineering"), "EE")
        self.assertEqual(normalize_major("Information Systems"), "IS")
        self.assertEqual(normalize_major("Marketing"), "MKT")
        self.assertEqual(normalize_major("Laws"), "LW")
        self.assertEqual(normalize_major("AC"), "AC")
        self.assertEqual(normalize_major("PHY"), "PHY")
        # Unknown major passes through unchanged (never coerced to CSC)
        self.assertEqual(normalize_major("Quantum Underwater Basketry"), "Quantum Underwater Basketry")

        # College normalizer
        self.assertEqual(normalize_college("College of Computing"), "CC")
        self.assertEqual(normalize_college("College of Business"), "CB")
        self.assertEqual(normalize_college("College of Engineering"), "CENG")
        self.assertEqual(normalize_college("College of Liberal Arts and Social Sciences"), "CLASS")
        self.assertEqual(normalize_college("College of Science"), "CSCI")
        self.assertEqual(normalize_college("School of Law"), "SLW")
        self.assertEqual(normalize_college("School of Creative Media"), "SCM")
        self.assertEqual(normalize_college("School of Energy and Environment"), "SEE")
        self.assertEqual(normalize_college("Jockey Club College of Veterinary Medicine and Life Sciences"), "JCC")
        self.assertEqual(normalize_college("CB"), "CB")

        # Business / Accountancy audit auto-detects AC + CB and resolves AC3202
        ac_text = """
        Major: Accountancy
        College: College of Business
        Cohort: 2024
        Completed Courses: CB2100
        Still needed: 3 Credits in AC 3202
        """
        ing_ac = ingest_degreeworks(ac_text, content_type="text", catalog=DEFAULT_CATALOG_PATH)
        self.assertEqual(ing_ac["audit"]["major"], "AC")
        self.assertEqual(ing_ac["audit"]["college"], "CB")
        self.assertEqual(ing_ac["profile"]["major"], "AC")
        self.assertEqual(ing_ac["profile"]["college"], "CB")
        self.assertTrue(ing_ac["custom_slots"])
        self.assertIn("AC3202", ing_ac["custom_slots"][0]["courses"])

        # Audit with NO major/college must NOT force "CSC" or "CC"
        undeclared_text = """
        Cohort: 2025
        Completed Courses: CB2100
        Still needed: 3 Credits in AC 3202
        """
        ing_un = ingest_degreeworks(undeclared_text, content_type="text", catalog=DEFAULT_CATALOG_PATH)
        self.assertIsNone(ing_un["audit"]["major"])
        self.assertIsNone(ing_un["audit"].get("college"))
        self.assertEqual(ing_un["profile"]["major"], "UNDECLARED")
        self.assertIsNone(ing_un["profile"]["college"])
        self.assertTrue(ing_un["custom_slots"])
        self.assertIn("AC3202", ing_un["custom_slots"][0]["courses"])

    def test_restrictions_college_filtering_and_crn_term_helpers(self) -> None:
        # Pure-stdlib restriction check (mirrors catalog.check_restrictions)
        self.assertTrue(_check_restrictions_stdlib(["only for College: CB"], major="AC", college=None))
        self.assertTrue(_check_restrictions_stdlib(["only for College: CB"], major="AC", college="CB"))
        self.assertFalse(_check_restrictions_stdlib(["only for College: CB"], major="CSC", college="CC"))
        self.assertFalse(_check_restrictions_stdlib(["not for College: CB"], major="AC", college="CB"))
        self.assertTrue(_check_restrictions_stdlib(["not for College: CB"], major="CSC", college="CC"))

        # Term discovery HTML parsing & MCP-safe refresh_crn_catalog error handling
        term_html = (
            '<select name="p_term">'
            '<option value="202702">Semester B 2026/27</option>'
            '<option value="202609">Semester A 2026/27</option>'
            "</select>"
        )
        terms = parse_available_terms_html(term_html)
        self.assertEqual(
            terms,
            [
                {"term": "202702", "semester": "Semester B 2026/27"},
                {"term": "202609", "semester": "Semester A 2026/27"},
            ],
        )
        bad_refresh = refresh_crn_catalog(term="202702", source="invalid_source")
        self.assertFalse(bad_refresh["ok"])
        self.assertTrue(bad_refresh["errors"])

    def test_live_banweb_subject_discovery_restriction_cleanup_and_level_filter(self) -> None:
        """Regression test for #28: live bwckschd subjects, restriction normalization, and level filter."""
        # 1. Subject discovery + BIOS/VCS in FALLBACK_SUBJECTS
        self.assertIn("BIOS", FALLBACK_SUBJECTS)
        self.assertIn("VCS", FALLBACK_SUBJECTS)
        subj_html = (
            '<select name="sel_subj" multiple>'
            '<option value="AC">Accountancy</option>'
            '<option value="BIOS">Biomedical Sciences</option>'
            '<option value="CS">Computer Science</option>'
            '<option value="VCS">Veterinary Clinical Sciences</option>'
            "</select>"
        )
        self.assertEqual(parse_available_subjects_html(subj_html), ["AC", "BIOS", "CS", "VCS"])

        # 2. Live bwckschd detail HTML with Level/Campus boilerplate + full Major/Programme names
        live_ac_detail = """<!DOCTYPE html><html><body>
        <table class="datadisplaytable">
          <caption class="captiontext">Detailed Class Information</caption>
          <tr><th class="ddlabel">Corporate Accounting I - 10796 - AC 3202 - S01</th></tr>
          <tr><td class="dddefault">
            <span class="fieldlabeltext">Associated Term:</span> Semester B 2026/27<br>
            <span class="fieldlabeltext">Levels:</span> Bachelor's Degree<br>
            Main Campus<br>3.000 Credits<br>
            <span class="fieldlabeltext">Restrictions:</span><br>
            Must be enrolled in one of the following Levels:<br>
            Bachelor's Degree<br>
            Must be enrolled in one of the following Majors:<br>
            Accountancy<br>
            Law and Accountancy<br>
            Must be enrolled in one of the following Campuses:<br>
            Main Campus<br>
            Must be enrolled in one of the following Colleges:<br>
            College of Business<br>
          </td></tr>
        </table></body></html>"""
        parsed_ac = parse_detail_html(live_ac_detail)
        self.assertEqual(len(parsed_ac["sections"]), 1)
        ac_restr = parsed_ac["sections"][0]["restrictions"]
        self.assertEqual(
            ac_restr,
            ["only for Major: AC, Law and Accountancy", "only for College: CB"],
        )

        # 3. Level filter in offline scrape_catalog (UG "B" vs PG "P")
        mixed_level_overview = """<!DOCTYPE html><html><body>
        <table class="datadisplaytable">
          <tr><th class="ddtitle"><a href="/pls/PROD/bwckschd.p_disp_detail_sched?term_in=202702&amp;crn_in=30101">Machine Learning - 30101 - CS 4487 - C01</a></th></tr>
          <tr><td class="dddefault">Levels: Bachelor's Degree<br>Main Campus<br>3.000 Credits<br>
            <table class="datadisplaytable"><caption class="captiontext">Scheduled Meeting Times</caption>
              <tr><th>Type</th><th>Time</th><th>Days</th><th>Where</th><th>Date Range</th><th>Schedule Type</th><th>Instructors</th></tr>
              <tr><td>Class</td><td>2:00 pm - 4:50 pm</td><td>T</td><td>YEUNG LT-12</td><td>Jan 11, 2027 - Apr 17, 2027</td><td>Lecture</td><td>Staff (P)</td></tr>
            </table>
          </td></tr>
          <tr><th class="ddtitle"><a href="/pls/PROD/bwckschd.p_disp_detail_sched?term_in=202702&amp;crn_in=30999">Advanced ML - 30999 - CS 5487 - C01</a></th></tr>
          <tr><td class="dddefault">Levels: Postgraduate<br>Main Campus<br>3.000 Credits<br>
            <table class="datadisplaytable"><caption class="captiontext">Scheduled Meeting Times</caption>
              <tr><th>Type</th><th>Time</th><th>Days</th><th>Where</th><th>Date Range</th><th>Schedule Type</th><th>Instructors</th></tr>
              <tr><td>Class</td><td>6:30 pm - 9:20 pm</td><td>W</td><td>YEUNG LT-9</td><td>Jan 11, 2027 - Apr 17, 2027</td><td>Lecture</td><td>Staff (P)</td></tr>
            </table>
          </td></tr>
        </table></body></html>"""
        with tempfile.TemporaryDirectory() as tmp:
            hdir = Path(tmp)
            (hdir / "CS.html").write_text(mixed_level_overview, encoding="utf-8")
            cat_all = scrape_catalog(term="202702", from_html_dir=hdir, level=None, verbose=False)
            cat_ug = scrape_catalog(term="202702", from_html_dir=hdir, level="B", verbose=False)
        self.assertEqual({c["full_code"] for c in cat_all["courses"]}, {"CS4487", "CS5487"})
        self.assertEqual({c["full_code"] for c in cat_ug["courses"]}, {"CS4487"})
        self.assertTrue(validate_catalog_data(cat_all)["valid"])
        self.assertTrue(validate_catalog_data(cat_ug)["valid"])

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed in current Python interpreter")
    def test_catalog_check_restrictions_and_build_course_combos_by_college(self) -> None:
        if str(ATTENTION_DIR) not in sys.path:
            sys.path.insert(0, str(ATTENTION_DIR))
        from src.catalog import build_course_combos, check_restrictions

        self.assertTrue(check_restrictions(["only for College: CB"], major="AC", college=None))
        self.assertTrue(check_restrictions(["only for College: CB"], major="AC", college="CB"))
        self.assertFalse(check_restrictions(["only for College: CB"], major="CSC", college="CC"))

        fake_cb_course = {
            "full_code": "CB9001",
            "title": "Business Core",
            "credit": 3,
            "sections": [
                {
                    "crn": "55501",
                    "section": "C01",
                    "credit": "3",
                    "meetings": [{"day_of_week": 2, "start_time": "10:00", "end_time": "11:50", "building": "LI"}],
                    "restrictions": ["only for College: CB"],
                }
            ],
        }
        self.assertEqual(len(build_course_combos(fake_cb_course, major="AC", college=None)), 1)
        self.assertEqual(len(build_course_combos(fake_cb_course, major="AC", college="CB")), 1)
        self.assertEqual(len(build_course_combos(fake_cb_course, major="CSC", college="CC")), 0)

    def test_audit_to_profile_and_custom_slots_against_real_catalog(self) -> None:
        res = ingest_degreeworks(
            DEGREEWORKS_HTML_FIXTURE,
            content_type="html",
            major="CSC",
            target_credits=15.0,
            profile_id="test_live_anon",
            catalog=DEFAULT_CATALOG_PATH,
        )
        _assert_zero_pii(self, res)
        self.assertTrue(res["ok"])
        self.assertEqual(res["source_format"], "html")

        profile = res["profile"]
        self.assertIsInstance(profile, ProfileDict)
        # Attribute access works (required by catalog.build_problem_slots)
        self.assertEqual(profile.profile_id, "test_live_anon")
        self.assertEqual(profile.major, "CSC")
        # JSON round-trip works natively
        roundtripped = json.loads(json.dumps(profile))
        self.assertEqual(roundtripped["profile_id"], "test_live_anon")

        slots = res["custom_slots"]
        self.assertGreaterEqual(len(slots), 3)
        self.assertLessEqual(len(slots), 6)

        taken = set(res["completed_courses"]) | set(res["in_progress_courses"])
        seen_ids: set[str] = set()
        for slot in slots:
            self.assertIn("slot_id", slot)
            self.assertIn("name", slot)
            self.assertIn("courses", slot)
            self.assertIn("required", slot)
            self.assertIn("registration_round", slot)
            self.assertIn(slot["registration_round"], (1, 2, 3))
            self.assertNotIn(slot["slot_id"], seen_ids)
            seen_ids.add(slot["slot_id"])
            self.assertTrue(slot["courses"], f"Empty slot {slot}")
            for code in slot["courses"]:
                self.assertNotIn(code, taken, f"Already-taken course {code} leaked into slot")

        # Multi-credit 9-credit Major Electives pool expanded into multiple slots
        elec_slots = [s for s in slots if s["registration_round"] == 2]
        self.assertGreaterEqual(len(elec_slots), 2)
        # GE Area 2 resolved to real catalog GE courses
        ge_slots = [s for s in slots if s["registration_round"] == 3]
        self.assertTrue(ge_slots)
        self.assertTrue(all(c.startswith("GE") for c in ge_slots[0]["courses"]))

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed in current Python interpreter")
    def test_degreeworks_profile_solves_cleanly_with_catalog_and_csp_solver(self) -> None:
        if str(ATTENTION_DIR) not in sys.path:
            sys.path.insert(0, str(ATTENTION_DIR))
        from src.catalog import build_problem_slots, load_catalog
        from src.preferences import UserPreference
        from csp_solver.src import CSPSolver

        catalog = load_catalog(DEFAULT_CATALOG_PATH)
        audit = parse_degreeworks_html(DEGREEWORKS_HTML_FIXTURE)
        profile = audit_to_student_profile(audit, catalog=catalog, major="CSC", target_credits=12.0)

        slots = build_problem_slots(profile, catalog, max_combos_per_course=8)
        self.assertGreaterEqual(len(slots), 2)
        for s in slots:
            self.assertGreaterEqual(len(s.candidates), 1)

        result = CSPSolver(time_limit_s=2.0).solve(slots, UserPreference(min_days_off=1))
        self.assertTrue(result["eval"]["feasible"])
        self.assertEqual(len(result["selected"]), len(slots))
        self.assertEqual(result["eval"]["overlap_cells"], 0)
        self.assertEqual(result["eval"]["duplicate_courses"], 0)

    @unittest.skipUnless(HAS_ATTENTION_RUNTIME, "torch/numpy/matplotlib not installed in current Python interpreter")
    def test_attention_agent_tools_integration_and_tmp_cwd(self) -> None:
        if str(ATTENTION_DIR) not in sys.path:
            sys.path.insert(0, str(ATTENTION_DIR))
        from src import agent_tools

        old_cwd = os.getcwd()
        try:
            os.chdir("/tmp")
            status = json.loads(json.dumps(agent_tools.check_data_status()))
            self.assertTrue(status["ok"])
            self.assertTrue(status["ready"])
            self.assertEqual(status["catalog"]["total_courses"], 900)
            self.assertEqual(status["profiles"]["count"], 4)

            ingested = json.loads(
                json.dumps(
                    agent_tools.ingest_degreeworks_audit(
                        content=DEGREEWORKS_TEXT_FIXTURE,
                        content_type="auto",
                        major="CSC",
                        target_credits=12.0,
                        save_profile=False,
                    )
                )
            )
            _assert_zero_pii(self, ingested)
            self.assertTrue(ingested["ok"])
            self.assertTrue(ingested["catalog_filtered"])
            self.assertFalse(ingested["saved_to_profiles"])
            self.assertGreaterEqual(len(ingested["custom_slots"]), 2)

            # Verify student_profiles.json was NOT mutated
            self.assertEqual(agent_tools.list_student_profiles()["count"], 4)

            # Schedule directly from custom_slots with Attention-NN
            sched = json.loads(
                json.dumps(
                    agent_tools.schedule_with_attention(
                        custom_slots=ingested["custom_slots"],
                        major="CSC",
                        min_days_off=1,
                        mode="beam",
                        beam_width=3,
                    )
                )
            )
            self.assertTrue(sched["ok"])
            self.assertTrue(sched["eval"]["feasible"])
            self.assertEqual(len(sched["selected"]), len(ingested["custom_slots"]))

            # Parse Banweb HTML via MCP tool without mutating repo catalog
            parsed = json.loads(
                json.dumps(
                    agent_tools.parse_banweb_html_to_catalog(
                        overview_html=BWCKSCHD_OVERVIEW_HTML,
                        detail_html_by_code={"CS4487": BWCKSCHD_DETAIL_30101_HTML},
                        term="202702",
                    )
                )
            )
            self.assertTrue(parsed["ok"])
            self.assertTrue(parsed["validation"]["valid"])
            self.assertEqual(parsed["total_courses"], 1)
        finally:
            os.chdir(old_cwd)


# ---------------------------------------------------------------------------
# 3. CLI Smoke Tests
# ---------------------------------------------------------------------------


class TestCLISmoke(unittest.TestCase):
    def _run(self, args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, *args],
            cwd=str(cwd or REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_data_pipeline_cli_help_and_validate(self) -> None:
        r_help = self._run(["-m", "data_pipeline", "--help"])
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        self.assertIn("crn", r_help.stdout)
        self.assertIn("degreeworks", r_help.stdout)
        self.assertIn("validate", r_help.stdout)

        r_crn_help = self._run(["-m", "data_pipeline", "crn", "--help"])
        self.assertEqual(r_crn_help.returncode, 0, r_crn_help.stderr)
        self.assertIn("--from-html-dir", r_crn_help.stdout)

        r_dw_help = self._run(["-m", "data_pipeline", "degreeworks", "--help"])
        self.assertEqual(r_dw_help.returncode, 0, r_dw_help.stderr)
        self.assertIn("--from-html", r_dw_help.stdout)

        r_val = self._run(["-m", "data_pipeline", "validate", "--catalog", str(DEFAULT_CATALOG_PATH), "--json"])
        self.assertEqual(r_val.returncode, 0, r_val.stderr)
        payload = json.loads(r_val.stdout)
        self.assertTrue(payload["valid"])
        self.assertEqual(payload["total_courses"], 900)

    def test_data_pipeline_cli_offline_crn_and_degreeworks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            html_dir = tmp_path / "banweb_html"
            html_dir.mkdir()
            (html_dir / "cs_bw.html").write_text(BWCKSCHD_OVERVIEW_HTML, encoding="utf-8")
            (html_dir / "cs_30101_det.html").write_text(BWCKSCHD_DETAIL_30101_HTML, encoding="utf-8")
            out_cat = tmp_path / "catalog.json"

            r_crn = self._run(
                [
                    "-m",
                    "data_pipeline",
                    "crn",
                    "--term",
                    "202702",
                    "--from-html-dir",
                    str(html_dir),
                    "--output",
                    str(out_cat),
                    "--validate",
                    "--quiet",
                ]
            )
            self.assertEqual(r_crn.returncode, 0, r_crn.stderr)
            self.assertTrue(out_cat.is_file())
            cat_data = json.loads(out_cat.read_text(encoding="utf-8"))
            self.assertEqual(cat_data["total_courses"], 1)
            self.assertEqual(cat_data["courses"][0]["full_code"], "CS4487")

            dw_file = tmp_path / "audit.html"
            dw_file.write_text(DEGREEWORKS_HTML_FIXTURE, encoding="utf-8")
            r_dw = self._run(
                [
                    "-m",
                    "data_pipeline",
                    "degreeworks",
                    "--from-html",
                    str(dw_file),
                    "--major",
                    "CSC",
                    "--target-credits",
                    "12",
                    "--output",
                    "-",
                    "--json",
                ]
            )
            self.assertEqual(r_dw.returncode, 0, r_dw.stderr)
            dw_out = json.loads(r_dw.stdout)
            _assert_zero_pii(self, dw_out)
            self.assertTrue(dw_out["ok"])
            self.assertGreaterEqual(len(dw_out["custom_slots"]), 2)

    def test_root_wrapper_scripts_help_and_offline_execution(self) -> None:
        r_crn = self._run(["crn_script.py", "--help"])
        self.assertEqual(r_crn.returncode, 0, r_crn.stderr)
        self.assertIn("--term", r_crn.stdout)

        r_dw = self._run(["fetch_degreeworksE.py", "--help"])
        self.assertEqual(r_dw.returncode, 0, r_dw.stderr)
        self.assertIn("--from-html", r_dw.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            html_dir = tmp_path / "hw"
            html_dir.mkdir()
            (html_dir / "CS.html").write_text(HWSCRSSH_OVERVIEW_HTML, encoding="utf-8")
            (html_dir / "CS3103.html").write_text(HWSCRSSH_DETAIL_CS3103_HTML, encoding="utf-8")
            out_json = tmp_path / "wrapper_cat.json"

            r_crn_run = self._run(
                [
                    "crn_script.py",
                    "--from-html-dir",
                    str(html_dir),
                    "--output",
                    str(out_json),
                    "--validate",
                    "--quiet",
                ]
            )
            self.assertEqual(r_crn_run.returncode, 0, r_crn_run.stderr)
            self.assertTrue(out_json.is_file())

            dw_txt = tmp_path / "audit.txt"
            dw_txt.write_text(DEGREEWORKS_TEXT_FIXTURE, encoding="utf-8")
            r_dw_run = self._run(
                [
                    "fetch_degreeworksE.py",
                    "--from-text",
                    str(dw_txt),
                    "--output",
                    "-",
                    "--json",
                ]
            )
            self.assertEqual(r_dw_run.returncode, 0, r_dw_run.stderr)
            dw_payload = json.loads(r_dw_run.stdout)
            _assert_zero_pii(self, dw_payload)
            self.assertTrue(dw_payload["ok"])

    def test_package_lazy_exports(self) -> None:
        import data_pipeline

        self.assertTrue(callable(data_pipeline.check_catalog_status))
        self.assertTrue(callable(data_pipeline.validate_catalog_data))
        self.assertTrue(callable(data_pipeline.ingest_degreeworks))
        self.assertTrue(callable(data_pipeline.parse_degreeworks_html))

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed in current Python interpreter")
    def test_csp_solver_cli_with_degreeworks_file(self) -> None:
        r_help = self._run(["-m", "csp_solver.src", "--help"])
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        self.assertIn("--degreeworks-file", r_help.stdout)
        self.assertIn("--catalog", r_help.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            dw_txt = Path(tmp) / "audit.txt"
            dw_txt.write_text(DEGREEWORKS_TEXT_FIXTURE, encoding="utf-8")
            r_solve = self._run(
                [
                    "-m",
                    "csp_solver.src",
                    "--catalog",
                    str(DEFAULT_CATALOG_PATH),
                    "--degreeworks-file",
                    str(dw_txt),
                    "--major",
                    "CSC",
                    "--target-credits",
                    "12",
                    "--json",
                ]
            )
            self.assertEqual(r_solve.returncode, 0, r_solve.stderr)
            payload = json.loads(r_solve.stdout)
            _assert_zero_pii(self, payload)
            self.assertTrue(payload["csp"]["feasible"])
            self.assertGreaterEqual(payload["csp"]["slots"], 2)
            self.assertIn("degreeworks_summary", payload)


# ---------------------------------------------------------------------------
# 4. Static Boundary, MCP Registration & Privacy Audit (Always Runs)
# ---------------------------------------------------------------------------


class TestStaticBoundariesAndPrivacy(unittest.TestCase):
    def test_ast_boundary_and_mcp_tool_names(self) -> None:
        forbidden_modules = {
            "google",
            "google.genai",
            "genai",
            "src.dataset",
            "dataset",
            "csp_solver",
            "csp_solver.src",
        }
        forbidden_names = {"solve_exact", "GEMINI_API_KEY", "genai", "CSPSolver"}

        for rel in ("src/agent_tools.py", "src/mcp_server.py"):
            path = ATTENTION_DIR / rel
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name, forbidden_modules)
                        self.assertFalse(alias.name.startswith("google.genai"))
                        self.assertFalse(alias.name.startswith("csp_solver"))
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertNotIn(mod, forbidden_modules)
                    self.assertFalse(mod.startswith("google.genai"))
                    self.assertFalse(mod.startswith("csp_solver"))
                    for alias in node.names:
                        self.assertNotIn(alias.name, forbidden_names)
                elif isinstance(node, ast.Name):
                    self.assertNotIn(node.id, forbidden_names)
                elif isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, forbidden_names)

            for bad_tok in ("google.genai", "google-genai", "GEMINI_API_KEY", "solve_exact", "csp_solver"):
                self.assertNotIn(bad_tok, source)

        # Verify all 10 @mcp.tool() functions exist in attention_scheduler/src/mcp_server.py AST
        mcp_tree = ast.parse((ATTENTION_DIR / "src" / "mcp_server.py").read_text(encoding="utf-8"))
        tool_funcs = {
            node.name
            for node in mcp_tree.body
            if isinstance(node, ast.FunctionDef)
            and any(
                isinstance(d, ast.Call)
                and isinstance(d.func, ast.Attribute)
                and d.func.attr == "tool"
                for d in node.decorator_list
            )
        }
        self.assertEqual(
            tool_funcs,
            {
                "list_student_profiles",
                "get_student_progress",
                "search_courses",
                "schedule_with_attention",
                "evaluate_crns",
                "render_timetable_heatmap",
                "check_data_status",
                "refresh_crn_catalog",
                "ingest_degreeworks_audit",
                "parse_banweb_html_to_catalog",
            },
        )

    def test_privacy_audit_zero_pii_in_attention_scheduler_csp_and_profiles(self) -> None:
        csp_dir = REPO_ROOT / "csp_solver"
        scan_paths: list[Path] = [
            DEFAULT_PROFILES_PATH,
            ATTENTION_DIR / "pyproject.toml",
            ATTENTION_DIR / "README.md",
            ATTENTION_DIR / "mcp_config.example.json",
            ATTENTION_DIR / "checkpoints" / "train_metrics.json",
            csp_dir / "README.md",
            csp_dir / "mcp_config.example.json",
        ]
        scan_paths.extend(sorted((ATTENTION_DIR / "src").glob("*.py")))
        scan_paths.extend(sorted((ATTENTION_DIR / "skill").rglob("*.md")))
        scan_paths.extend(sorted((csp_dir / "src").glob("*.py")))
        scan_paths.extend(sorted((csp_dir / "skill").rglob("*.md")))

        pii_patterns = [
            re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
            re.compile(r"\b(?:cgpa|sgpa|gpa)\b", re.IGNORECASE),
            re.compile(r'"grade"\s*:', re.IGNORECASE),
            re.compile(r'"student_id"\s*:', re.IGNORECASE),
            re.compile(r'"student_name"\s*:', re.IGNORECASE),
            re.compile(r"(?<!\d)\d{8}(?!\d)"),
        ]

        for path in scan_paths:
            self.assertTrue(path.exists(), f"Missing file: {path}")
            content = path.read_text(encoding="utf-8")
            for pat in pii_patterns:
                m = pat.search(content)
                self.assertIsNone(m, f"Potential PII matched {pat.pattern!r} in {path}: {m.group(0) if m else ''!r}")

    def test_no_hardcoded_cookies_in_crn_scraper(self) -> None:
        src = (REPO_ROOT / "data_pipeline" / "crn_scraper.py").read_text(encoding="utf-8")
        self.assertNotIn("SESSID=", src)
        self.assertNotIn("BIGipServer", src)


if __name__ == "__main__":
    unittest.main()

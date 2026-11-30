"""Tests for the standalone CityU CSP MCP server, agent tools, Skill, and strict boundaries.

Runs cleanly under BOTH stdlib unittest and pytest:
    python3 -m unittest csp_solver/tests/test_csp_mcp.py -v
    pytest csp_solver/tests/test_csp_mcp.py -v
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import os
import re
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
CSP_DIR = REPO_ROOT / "csp_solver"
ATTENTION_DIR = REPO_ROOT / "attention_scheduler"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_MCP = importlib.util.find_spec("mcp") is not None

EXPECTED_CSP_TOOLS = {
    "list_student_profiles",
    "get_student_progress",
    "search_courses",
    "check_data_status",
    "refresh_crn_catalog",
    "parse_banweb_html_to_catalog",
    "ingest_degreeworks_audit",
    "solve_with_csp",
    "repair_schedule_with_csp",
    "evaluate_crns",
}


def _load_csp_agent_tools_module() -> ModuleType:
    """Load csp_solver/src/agent_tools.py directly so stdlib tests work without numpy."""
    path = CSP_DIR / "src" / "agent_tools.py"
    spec = importlib.util.spec_from_file_location("_csp_agent_tools_standalone", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestCSPMCPStaticBoundariesAndArtifacts(unittest.TestCase):
    def test_ast_boundary_zero_torch_attention_or_genai_imports(self) -> None:
        forbidden_modules = {
            "torch",
            "attention_model",
            "src.attention_model",
            "attention_scheduler.src.attention_model",
            "google",
            "google.genai",
            "genai",
            "src.dataset",
            "dataset",
        }
        forbidden_names = {
            "torch",
            "attention_model",
            "AttentionScheduler",
            "load_trained_model",
            "predict_schedule",
            "solve_exact",
            "GEMINI_API_KEY",
            "genai",
        }

        for rel in ("src/agent_tools.py", "src/mcp_server.py"):
            path = CSP_DIR / rel
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name, forbidden_modules, f"Forbidden import {alias.name!r} in {rel}")
                        self.assertFalse(alias.name.startswith("torch"), f"Forbidden torch import in {rel}")
                        self.assertFalse(alias.name.startswith("google.genai"), f"Forbidden genai import in {rel}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertNotIn(mod, forbidden_modules, f"Forbidden from-import {mod!r} in {rel}")
                    self.assertFalse(mod.startswith("torch"), f"Forbidden torch from-import in {rel}")
                    self.assertFalse(mod.startswith("google.genai"), f"Forbidden genai from-import in {rel}")
                    for alias in node.names:
                        self.assertNotIn(alias.name, forbidden_names, f"Forbidden symbol {alias.name!r} in {rel}")
                elif isinstance(node, ast.Name):
                    self.assertNotIn(node.id, forbidden_names, f"Forbidden name {node.id!r} in {rel}")
                elif isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, forbidden_names, f"Forbidden attr {node.attr!r} in {rel}")

            for bad_tok in ("import torch", "attention_model", "google.genai", "GEMINI_API_KEY", "solve_exact"):
                self.assertNotIn(bad_tok, source, f"Forbidden token {bad_tok!r} in {rel}")

    def test_mcp_server_ast_registers_exact_ten_tools(self) -> None:
        mcp_path = CSP_DIR / "src" / "mcp_server.py"
        tree = ast.parse(mcp_path.read_text(encoding="utf-8"), filename=str(mcp_path))
        tool_funcs = {
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and any(
                isinstance(d, ast.Call)
                and isinstance(d.func, ast.Attribute)
                and d.func.attr == "tool"
                for d in node.decorator_list
            )
        }
        self.assertEqual(tool_funcs, EXPECTED_CSP_TOOLS)

    def test_csp_skill_config_and_privacy_audit(self) -> None:
        cfg_path = CSP_DIR / "mcp_config.example.json"
        self.assertTrue(cfg_path.is_file())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertIn("mcpServers", cfg)
        srv_name = "cityu-csp"
        srv = cfg["mcpServers"][srv_name]
        self.assertIn("csp_solver.src.mcp_server", srv["args"])
        # Ensure plugin-prefixed tool names stay within the 64-character MCP client limit
        for tool_name in EXPECTED_CSP_TOOLS:
            self.assertLessEqual(len(f"mcp_cityu_{srv_name}_{tool_name}"), 64, tool_name)

        skill_md = CSP_DIR / "skill" / "cityu-timetable-csp" / "SKILL.md"
        self.assertTrue(skill_md.is_file())
        skill_text = skill_md.read_text(encoding="utf-8")
        for token in (
            "name: cityu-timetable-csp",
            "solve_with_csp",
            "repair_schedule_with_csp",
            "refresh_crn_catalog",
            "ingest_degreeworks_audit",
        ):
            self.assertIn(token, skill_text)

        scan_paths = [
            cfg_path,
            skill_md,
            CSP_DIR / "README.md",
            *sorted((CSP_DIR / "src").glob("*.py")),
        ]
        pii_patterns = [
            re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
            re.compile(r"\b(?:cgpa|sgpa|gpa)\b", re.IGNORECASE),
            re.compile(r'"grade"\s*:', re.IGNORECASE),
            re.compile(r'"student_id"\s*:', re.IGNORECASE),
            re.compile(r'"student_name"\s*:', re.IGNORECASE),
            re.compile(r"(?<!\d)\d{8}(?!\d)"),
        ]
        for path in scan_paths:
            text = path.read_text(encoding="utf-8")
            for pat in pii_patterns:
                m = pat.search(text)
                self.assertIsNone(m, f"Potential PII matched {pat.pattern!r} in {path}: {m.group(0) if m else ''!r}")


class TestCSPAgentToolsStdlibRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent_tools = _load_csp_agent_tools_module()

    def test_cwd_independent_stdlib_tools_from_tmp(self) -> None:
        old_cwd = os.getcwd()
        try:
            os.chdir("/tmp")
            profs = json.loads(json.dumps(self.agent_tools.list_student_profiles()))
            self.assertTrue(profs["ok"])
            self.assertEqual(profs["count"], 4)

            status = json.loads(json.dumps(self.agent_tools.check_data_status()))
            self.assertTrue(status["ok"])
            self.assertEqual(status["solver_backend"], "csp")
            self.assertTrue(status["ready"])
            self.assertEqual(status["catalog"]["total_courses"], 900)
            self.assertEqual(status["profiles"]["count"], 4)

            # Ingest non-CS (Accountancy / College of Business) audit with auto major/college detection
            ac_audit = """
            Student Name: WONG Siu Ming
            Student ID: 55112233
            Email: smwong9-c@my.cityu.edu.hk
            Major: Accountancy
            College: College of Business
            Cohort: 2024
            Completed Courses: CB2100, GE1401
            Still needed: 3 Credits in AC 3202
            """
            ing = json.loads(
                json.dumps(
                    self.agent_tools.ingest_degreeworks_audit(
                        content=ac_audit,
                        content_type="auto",
                        major=None,
                        college=None,
                        target_credits=9.0,
                        save_profile=False,
                    )
                )
            )
            self.assertTrue(ing["ok"])
            self.assertEqual(ing["profile"]["major"], "AC")
            self.assertEqual(ing["profile"]["college"], "CB")
            self.assertFalse(ing["saved_to_profiles"])
            self.assertTrue(ing["custom_slots"])
            self.assertIn("AC3202", ing["custom_slots"][0]["courses"])
            # Zero PII in serialized result
            ser = json.dumps(ing)
            self.assertNotIn("WONG Siu Ming", ser)
            self.assertNotIn("55112233", ser)
            self.assertNotIn("my.cityu.edu.hk", ser)

            # Offline Banweb HTML parsing via CSP agent tool
            bw_html = """
            <table class="datadisplaytable">
              <tr><th class="ddtitle"><a href="/pls/PROD/bwckschd.p_disp_detail_sched?term_in=202702&amp;crn_in=40101">Corporate Accounting I - 40101 - AC 3202 - S01</a></th></tr>
              <tr><td class="dddefault">Levels: Bachelor's Degree<br>Main Campus<br>3.000 Credits<br>
                <table class="datadisplaytable"><caption class="captiontext">Scheduled Meeting Times</caption>
                  <tr><th>Type</th><th>Time</th><th>Days</th><th>Where</th><th>Date Range</th><th>Schedule Type</th><th>Instructors</th></tr>
                  <tr><td>Class</td><td>9:00 am - 11:50 am</td><td>T</td><td>LI 3601</td><td>Jan 11, 2027 - Apr 17, 2027</td><td>Lecture</td><td>KIM Tae Wook (P)</td></tr>
                </table>
              </td></tr>
            </table>
            """
            parsed = json.loads(
                json.dumps(
                    self.agent_tools.parse_banweb_html_to_catalog(
                        overview_html=bw_html,
                        term="202702",
                    )
                )
            )
            self.assertTrue(parsed["ok"])
            self.assertTrue(parsed["validation"]["valid"])
            self.assertEqual(parsed["course_codes"], ["AC3202"])
        finally:
            os.chdir(old_cwd)

    def test_refresh_crn_catalog_delegates_and_invalidates_cache(self) -> None:
        fake_summary = {
            "ok": True,
            "term": "202702",
            "semester": "Semester B 2026/27",
            "source": "bwckschd",
            "output_path": str(self.agent_tools.DEFAULT_CATALOG_PATH.resolve()),
            "valid": True,
            "total_courses": 10,
        }
        # Prime cache then ensure default-path refresh invalidates it
        self.agent_tools._CATALOG_CACHE = {"DUMMY": {}}
        with mock.patch("data_pipeline.crn_scraper.refresh_crn_catalog", return_value=fake_summary) as m_ref:
            res = self.agent_tools.refresh_crn_catalog(term="202702", subjects=["CS"])
        self.assertTrue(res["ok"])
        self.assertEqual(res["total_courses"], 10)
        self.assertIsNone(self.agent_tools._CATALOG_CACHE)
        m_ref.assert_called_once()

    def test_map_crns_to_slot_selection_pure_python(self) -> None:
        cb1 = SimpleNamespace(course_code="CS3103", crns=["10001", "10002"])
        cb2 = SimpleNamespace(course_code="CS4493", crns=["20001"])
        slots = [
            SimpleNamespace(slot_id="s1", required=True, candidates=[cb1]),
            SimpleNamespace(slot_id="s2", required=True, candidates=[cb2]),
        ]
        # Exact + missing required detection
        sel, missing = self.agent_tools._map_crns_to_slot_selection(slots, [cb1], {"10001", "10002"})
        self.assertEqual(sel[0], cb1)
        self.assertIsNone(sel[1])
        self.assertEqual(missing, ["s2"])

        # Both matched
        sel2, missing2 = self.agent_tools._map_crns_to_slot_selection(
            slots, [cb1, cb2], {"10001", "10002", "20001"}
        )
        self.assertEqual(sel2, [cb1, cb2])
        self.assertEqual(missing2, [])


class TestCSPAgentToolsFullSolverRuntime(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "numpy not installed in current Python interpreter")
    def test_solve_repair_evaluate_and_search_e2e(self) -> None:
        from csp_solver.src import agent_tools

        # 1. Solve saved profile
        solved = json.loads(
            json.dumps(
                agent_tools.solve_with_csp(
                    profile_id="cs_year4_real_anon",
                    min_days_off=1,
                    time_limit_s=2.0,
                )
            )
        )
        self.assertTrue(solved["ok"])
        self.assertTrue(solved["eval"]["feasible"])
        self.assertEqual(len(solved["selected"]), 3)
        self.assertEqual(set(solved["crn_checklist"].keys()), {"round_1", "round_2", "round_3"})

        # 2. Repair already-feasible selection -> no-op certification
        rep_ok = json.loads(
            json.dumps(
                agent_tools.repair_schedule_with_csp(
                    selected_crns=solved["selected_crns"],
                    profile_id="cs_year4_real_anon",
                    min_days_off=1,
                )
            )
        )
        self.assertTrue(rep_ok["ok"])
        self.assertTrue(rep_ok["eval"]["feasible"])
        self.assertEqual(rep_ok["conflicts_before"], 0)
        self.assertEqual(rep_ok["repaired_slots"], [])

        # 3. Repair incomplete/bad CRN list -> produces feasible repaired schedule
        rep_fix = json.loads(
            json.dumps(
                agent_tools.repair_schedule_with_csp(
                    selected_crns=["99999"],
                    profile_id="cs_year4_real_anon",
                )
            )
        )
        self.assertTrue(rep_fix["ok"])
        self.assertTrue(rep_fix["eval"]["feasible"])
        self.assertEqual(rep_fix["unknown_crns"], ["99999"])
        self.assertTrue(rep_fix["repaired_slots"])

        # 4. All-major/college search & solve (Accountancy / College of Business)
        ac_search = agent_tools.search_courses(
            subject="AC",
            query="Corporate Accounting",
            major="AC",
            college="CB",
            completed_courses=["CB2100"],
        )
        self.assertTrue(ac_search["ok"])
        self.assertIn("AC3202", {c["course_code"] for c in ac_search["courses"]})

        ac_solve = agent_tools.solve_with_csp(
            course_codes=["AC3202"],
            major="AC",
            college="CB",
        )
        self.assertTrue(ac_solve["ok"])
        self.assertTrue(ac_solve["eval"]["feasible"])
        self.assertEqual([c["course_code"] for c in ac_solve["selected"]], ["AC3202"])

        # 5. evaluate_crns
        ev = agent_tools.evaluate_crns(crns=solved["selected_crns"])
        self.assertTrue(ev["ok"])
        self.assertTrue(ev["eval"]["feasible"])
        self.assertEqual(ev["unknown_crns"], [])

    @unittest.skipUnless(HAS_NUMPY and HAS_MCP, "numpy/mcp not installed in current Python interpreter")
    def test_fastmcp_csp_server_registration(self) -> None:
        from csp_solver.src import mcp_server

        tools = asyncio.run(mcp_server.mcp.list_tools())
        self.assertEqual({t.name for t in tools}, EXPECTED_CSP_TOOLS)


if __name__ == "__main__":
    unittest.main()

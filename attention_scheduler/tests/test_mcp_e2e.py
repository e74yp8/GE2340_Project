"""End-to-end tests for no-API MCP tools, FastMCP server registration, AST boundary audit, and repo artifacts."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import pytest

from src import agent_tools, mcp_server

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent
RESULTS_DIR = PKG_ROOT / "results"
TRAIN_METRICS_PATH = PKG_ROOT / "checkpoints" / "train_metrics.json"

EXPECTED_TOOLS = {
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
}


def test_static_ast_boundary_no_genai_and_no_solve_exact() -> None:
    """AST + source check: agent_tools.py and mcp_server.py must NEVER import/reference google.genai, GEMINI_API_KEY, or solve_exact."""
    forbidden_modules = {"google", "google.genai", "genai", "src.dataset", "dataset"}
    forbidden_names = {"solve_exact", "GEMINI_API_KEY", "genai"}

    for rel in ("src/agent_tools.py", "src/mcp_server.py"):
        path = PKG_ROOT / rel
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in forbidden_modules, f"Forbidden import {alias.name!r} in {rel}"
                    assert not alias.name.startswith("google.genai"), f"Forbidden import {alias.name!r} in {rel}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod not in forbidden_modules, f"Forbidden from-import {mod!r} in {rel}"
                assert not mod.startswith("google.genai"), f"Forbidden from-import {mod!r} in {rel}"
                for alias in node.names:
                    assert alias.name not in forbidden_names, f"Forbidden symbol {alias.name!r} in {rel}"
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden_names, f"Forbidden name reference {node.id!r} in {rel}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_names, f"Forbidden attribute {node.attr!r} in {rel}"

        # Raw text guard against hidden dynamic imports or env-var strings
        for bad_tok in ("google.genai", "google-genai", "GEMINI_API_KEY", "solve_exact"):
            assert bad_tok not in source, f"Forbidden token {bad_tok!r} found in {rel}"


def test_all_six_tools_e2e_from_tmp_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Invoke all 6 runtime tools from /tmp CWD and validate pure-JSON responses."""
    monkeypatch.chdir("/tmp")

    # 1. list_student_profiles
    prof_res = json.loads(json.dumps(agent_tools.list_student_profiles()))
    assert prof_res["ok"] is True
    assert prof_res["count"] == 4
    prof_ids = {p["profile_id"] for p in prof_res["profiles"]}
    assert "cs_year4_real_anon" in prof_ids

    # 2. get_student_progress
    prog = json.loads(json.dumps(agent_tools.get_student_progress("cs_year4_real_anon")))
    assert prog["ok"] is True
    assert prog["major"] == "CSC"
    assert len(prog["requirement_slots"]) == 3
    assert len(prog["completed_courses"]) > 20

    # 3. search_courses
    search = json.loads(
        json.dumps(
            agent_tools.search_courses(
                subject="CS",
                query="language",
                major="CSC",
                completed_courses=prog["completed_courses"] + prog["in_progress_courses"],
                limit=10,
            )
        )
    )
    assert search["ok"] is True
    found_codes = {c["course_code"] for c in search["courses"]}
    assert "CS4493" in found_codes
    cs4493_entry = next(c for c in search["courses"] if c["course_code"] == "CS4493")
    assert cs4493_entry["eligible"] is True

    # 4. schedule_with_attention (after 12:30, min_days_off=1, dense, prefer CS4493 over CS4296)
    time_rules = [
        {
            "type": "after_time",
            "time": "12:30",
            "days": [0, 1, 2, 3, 4],
            "penalty": -1.0,
            "bonus": 0.4,
        }
    ]
    course_prefs = {"CS4493": 0.9, "CS4296": -0.2}
    sched = json.loads(
        json.dumps(
            agent_tools.schedule_with_attention(
                profile_id="cs_year4_real_anon",
                time_rules=time_rules,
                w_time_grid=1.3,
                w_dense_gaps=1.2,
                w_fewer_days=1.1,
                w_course_pref=0.8,
                min_days_off=1,
                course_prefs=course_prefs,
                mode="beam",
                beam_width=3,
            )
        )
    )
    assert sched["ok"] is True
    assert sched["eval"]["feasible"] is True
    assert sched["eval"]["free_weekdays"] >= 1
    assert sched["eval"]["min_days_off_met"] is True
    assert len(sched["selected"]) == 3
    selected_codes = {c["course_code"] for c in sched["selected"]}
    assert "CS4493" in selected_codes
    assert set(sched["crn_checklist"].keys()) == {"round_1", "round_2", "round_3"}
    assert "3-Round CityU AIMS CRN Registration Checklist" in sched["markdown_summary"]

    # Also verify greedy and raw modes run cleanly
    for mode in ("greedy", "raw"):
        alt = agent_tools.schedule_with_attention(
            profile_id="cs_year4_real_anon",
            time_rules=time_rules,
            min_days_off=1,
            course_prefs=course_prefs,
            mode=mode,
        )
        assert alt["ok"] is True
        assert alt["eval"]["feasible"] is True

    # 5. evaluate_crns on valid CRNs & unknown CRN detection
    selected_crns = sched["selected_crns"]
    assert len(selected_crns) >= 3
    ev_ok = json.loads(
        json.dumps(
            agent_tools.evaluate_crns(
                crns=selected_crns,
                time_rules=time_rules,
                w_time_grid=1.3,
                w_dense_gaps=1.2,
                w_fewer_days=1.1,
                w_course_pref=0.8,
                min_days_off=1,
                course_prefs=course_prefs,
            )
        )
    )
    assert ev_ok["ok"] is True
    assert ev_ok["eval"]["feasible"] is True
    assert ev_ok["unknown_crns"] == []

    ev_bad = agent_tools.evaluate_crns(crns=["99999"])
    assert ev_bad["unknown_crns"] == ["99999"]
    assert ev_bad["eval"]["feasible"] is False

    # 6. render_timetable_heatmap
    out_png = tmp_path / "test_heatmap.png"
    hm = json.loads(
        json.dumps(
            agent_tools.render_timetable_heatmap(
                crns=selected_crns,
                time_rules=time_rules,
                title="Year 4 Test Schedule",
                output_path=str(out_png),
            )
        )
    )
    assert hm["ok"] is True
    assert out_png.exists()
    raw = out_png.read_bytes()
    assert len(raw) > 10_000
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"


def test_fastmcp_server_registration_and_tool_dispatch() -> None:
    """Verify FastMCP registers all 6 tools cleanly and dispatches calls via MCP protocol."""
    tools = asyncio.run(mcp_server.mcp.list_tools())
    registered_names = {t.name for t in tools}
    assert registered_names == EXPECTED_TOOLS
    for t in tools:
        assert t.description and len(t.description.strip()) > 10
        assert isinstance(t.inputSchema, dict)

    # Dispatch a real FastMCP call_tool invocation
    res = asyncio.run(mcp_server.mcp.call_tool("list_student_profiles", {}))
    assert res is not None


def test_skill_config_readme_results_and_repo_hygiene() -> None:
    """Verify Skill, MCP config, README, benchmark artifacts, and strict repo hygiene."""
    skill_md = PKG_ROOT / "skill" / "cityu-timetable-scheduler" / "SKILL.md"
    assert skill_md.exists()
    skill_text = skill_md.read_text(encoding="utf-8")
    assert "name: cityu-timetable-scheduler" in skill_text
    assert "schedule_with_attention" in skill_text

    cfg_path = PKG_ROOT / "mcp_config.example.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "mcpServers" in cfg
    srv_name = "cityu-attn"
    srv = cfg["mcpServers"][srv_name]
    assert "src.mcp_server" in srv["args"]
    # Ensure plugin-prefixed tool names stay within the 64-character MCP client limit
    for tool_name in EXPECTED_TOOLS:
        assert len(f"mcp_cityu_{srv_name}_{tool_name}") <= 64, tool_name

    readme = PKG_ROOT / "README.md"
    assert readme.exists() and readme.stat().st_size > 1000
    readme_text = readme.read_text(encoding="utf-8")
    assert "mcp_server" in readme_text
    assert "--teammate-csp-module" in readme_text

    # Results artifacts
    summary_json = RESULTS_DIR / "benchmark_summary.json"
    summary_md = RESULTS_DIR / "benchmark_summary.md"
    assert summary_json.exists() and summary_json.stat().st_size > 1000
    assert summary_md.exists() and summary_md.stat().st_size > 500
    for png_name in (
        "fig_benchmark_comparison.png",
        "fig_timetable_heatmap.png",
        "fig_attention_weights.png",
    ):
        p = RESULTS_DIR / png_name
        assert p.exists(), f"Missing {p}"
        raw = p.read_bytes()
        assert len(raw) > 10_000
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    bench = json.loads(summary_json.read_text(encoding="utf-8"))
    train_metrics = json.loads(TRAIN_METRICS_PATH.read_text(encoding="utf-8"))
    assert bench["environment"]["pool_overlap"] == 0
    assert bench["crn_invariance_check"]["exact_invariance_rate_pct"] == 100.0
    assert bench["crn_invariance_check"]["max_abs_logit_diff"] == 0.0
    assert bench["in_distribution"]["methods"]["attention_masked_beam3"]["feasibility_rate_pct"] == pytest.approx(
        train_metrics["evaluation"]["test_indist"]["masked_beam3"]["feasibility_rate"], abs=0.1
    )
    assert bench["unseen_courses_shuffled_crns"]["methods"]["attention_masked_beam3"]["feasibility_rate_pct"] == pytest.approx(
        train_metrics["evaluation"]["test_unseen_shuffled_crn"]["masked_beam3"]["feasibility_rate"], abs=0.1
    )
    assert len(bench["student_profiles"]) == 4
    for sp in bench["student_profiles"]:
        assert sp["mcp_tool_ok"] is True
        assert sp["methods"]["attention_masked_beam3"]["feasible"] is True

    # Strict repo hygiene: NO personal PDFs, Project-Description, or .venv inside GE2340_Project
    for item in REPO_ROOT.rglob("*"):
        if ".git" in item.parts:
            continue
        assert item.suffix.lower() != ".pdf", f"Unexpected PDF inside repo: {item}"
        assert "Project-Description" not in item.name, f"Internal doc inside repo: {item}"
        assert ".venv" not in item.parts, f"Virtualenv inside repo: {item}"

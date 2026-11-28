# GE2340 Smart Course Timetable Scheduler (CityUHK)

An agentic, multi-paradigm course timetable scheduling project for **City University of Hong Kong (CityUHK, Semester B 2026/27)**.

This repository is organized so each team component lives in its own clean subfolder while sharing a single public/anonymized `data/` directory and a unified zero-dependency `data_pipeline/`:

```text
GE2340_Project/
├── data/
│   ├── courses_with_crn.json        # Public CityU Sem B 2026/27 course catalog (900 courses, 3,090 sections)
│   └── student_profiles.json        # 4 strictly anonymized BSCCS student profiles (zero PII)
├── data_pipeline/                   # Shared CityU CRN scraper + privacy-safe DegreeWorks parser (stdlib-only)
│   ├── crn_scraper.py               # Public Banner Dynamic Schedule (bwckschd) & legacy AIMS (hwscrssh) parser/scraper
│   ├── degreeworks.py               # HTML/text/JSON DegreeWorks parser, PII scrubber, and solver-slot builder
│   └── __main__.py                  # Unified CLI: `python3 -m data_pipeline {crn|degreeworks|validate}`
├── attention_scheduler/             # CRN-agnostic Conflict-Aware Attention-NN + FastMCP server (10 tools) + Agent Skill
├── csp_solver/                      # Exact runtime CSP solver & repair layer + standalone FastMCP server (10 tools) + Agent Skill
├── crn_script.py                    # Backwards-compatible CLI wrapper around `data_pipeline.crn_scraper`
└── fetch_degreeworksE.py            # Backwards-compatible CLI wrapper around `data_pipeline.degreeworks`
```

## Quick Links

- **Getting Started & Agent Data-Input Guide:** [`attention_scheduler/README.md`](attention_scheduler/README.md) — *Start here! Covers 5-minute setup, MCP + Skill registration, and all ways the agent passes student data in.*
- **Attention-NN Agent Skill:** [`attention_scheduler/skill/cityu-timetable-scheduler/SKILL.md`](attention_scheduler/skill/cityu-timetable-scheduler/SKILL.md) — *Instructions for the host LLM including Step 0 self-service onboarding (`check_data_status`, `refresh_crn_catalog`, `ingest_degreeworks_audit`, `parse_banweb_html_to_catalog`), preference translation, and optional CSP verify & repair handoff.*
- **Standalone CSP MCP Server & Agent Skill:** [`csp_solver/skill/cityu-timetable-csp/SKILL.md`](csp_solver/skill/cityu-timetable-csp/SKILL.md) and [`csp_solver/mcp_config.example.json`](csp_solver/mcp_config.example.json) — *Exact branch-and-bound CSP solver & schedule repair server (`cityu-timetable-csp`, zero PyTorch dependency, all CityU majors/colleges/terms).*
- **Benchmark Results & Figures:** [`attention_scheduler/results/benchmark_summary.md`](attention_scheduler/results/benchmark_summary.md) — *In-distribution (N=200), zero-shot unseen-course + shuffled-CRN (N=200), and 4 realistic CityU student profile benchmarks.*

## Data Pipeline (`data_pipeline/`)

`data_pipeline/` requires **only Python 3.12+ standard library** for HTML/text parsing, catalog validation, and public Banner CRN scraping (no hardcoded cookies, no mandatory third-party dependencies, and automatic PII scrubbing for DegreeWorks audits).

### 1. Refresh or Validate the CityU CRN Catalog
```bash
# Scrape public zero-login CityU Banner Dynamic Schedule (bwckschd) — no AIMS login needed
python3 -m data_pipeline crn --term 202702 --subjects CS GE MA --output data/courses_with_crn.json

# Or parse offline saved Banweb HTML pages (auto-detects bwckschd & legacy hwscrssh)
python3 -m data_pipeline crn --term 202702 --from-html-dir path/to/html_dir --output data/courses_with_crn.json

# Validate catalog schema compatibility with both solvers
python3 -m data_pipeline validate --catalog data/courses_with_crn.json
```

### 2. Ingest a Student's DegreeWorks Audit (Privacy-Safe)
```bash
# Parse saved DegreeWorks HTML or copy-pasted plain text into anonymized solver slots
python3 -m data_pipeline degreeworks --from-html my_audit.html --major CSC --target-credits 15 --output degreeworks_audit.json
python3 -m data_pipeline degreeworks --from-text my_audit.txt --major CSC --target-credits 15 --json
```
*(Note: `degreeworks_audit.json`, `*degreeworks*.html`, `*degreeworks*.txt`, and `data/cache/` are gitignored so personal audits and scrape caches are never committed.)*

## Consuming `data_pipeline/` in Both Standalone MCP Servers & CLIs

Both solvers support **all CityU majors, colleges, and academic terms** dynamically with zero code edits:

### 1. `cityu-timetable-attention` MCP Server (`attention_scheduler/src/mcp_server.py`, 10 tools)
Standalone PyTorch Conflict-Aware Attention-NN MCP server (`attention_scheduler/mcp_config.example.json`):
- **Onboarding & Catalog Tools:** `check_data_status`, `refresh_crn_catalog` (public zero-login Banner `bwckschd` live scrape + cache refresh), `parse_banweb_html_to_catalog` (offline HTML fallback), `ingest_degreeworks_audit` (auto-detects any major/college, strips PII, filters against CRN catalog).
- **Scheduling & Evaluation Tools:** `list_student_profiles`, `get_student_progress`, `search_courses`, `schedule_with_attention`, `evaluate_crns`, `render_timetable_heatmap`.

### 2. `cityu-timetable-csp` MCP Server (`csp_solver/src/mcp_server.py`, 10 tools)
Standalone exact CSP & repair MCP server (`csp_solver/mcp_config.example.json`, **zero PyTorch dependency**):
- **Onboarding & Catalog Tools:** `check_data_status`, `refresh_crn_catalog`, `parse_banweb_html_to_catalog`, `ingest_degreeworks_audit`.
- **Exact Solving & Repair Tools:** `list_student_profiles`, `get_student_progress`, `search_courses`, `solve_with_csp` (exact branch-and-bound with optimality flag), `repair_schedule_with_csp` (verify & repair CRNs from `cityu-timetable-attention` or a manual draft), `evaluate_crns`.

### 3. `csp_solver` CLI
`csp_solver` also runs directly from the command line on saved profiles or fresh `data_pipeline` catalogs / DegreeWorks audits:
```bash
# Solve from a saved anonymized profile
python3 -m csp_solver.src --profile cs_year4_real_anon --min-days-off 1

# Solve directly from a fresh CRN catalog + any major/college DegreeWorks HTML/text/JSON audit
python3 -m csp_solver.src \
  --catalog data/courses_with_crn.json \
  --degreeworks-file my_audit.html \
  --major AC --college CB \
  --target-credits 15 \
  --json

# Compare exact CSP against Attention-NN + CSP repair
python3 -m csp_solver.src --profile cs_year4_real_anon --compare-attention
```

## Team Module Boundaries

- **`data_pipeline/`** provides the shared CRN catalog scraper/validator (`crn_scraper.py`) and privacy-safe DegreeWorks audit parser/slot builder (`degreeworks.py`).
- **`attention_scheduler/`** provides the standalone PyTorch Conflict-Aware Attention Neural Network (`checkpoints/attention_scheduler.pt`), the no-API `FastMCP` stdio server (`cityu-timetable-attention`), the Antigravity Agent Skill, and a pluggable `ExternalCSPSolver` benchmark adapter (`--teammate-csp-module`).
- **`csp_solver/`** provides the exact runtime CSP solver (`CSPSolver`), conflict repair layer, and CLI integrated with `data_pipeline/` and `attention_scheduler/src/catalog.py`.

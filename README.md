# GE2340 Smart Course Timetable Scheduler (CityUHK)

An agentic, multi-paradigm course timetable scheduling system for **City University of Hong Kong (CityUHK)** — built to work out of the box for **any CityU major, college, and academic term** (e.g., Marketing `MKT` / College of Business `CB`, Computer Science `CSC` / College of Computing `CC`, Electrical Engineering `EE` / `CENG`, Law `LW` / `SLW`, etc.) with **zero external LLM API keys** and **zero hardcoded personal data**.

Choose either standalone MCP server — or run **both** together for fast neural scheduling plus exact mathematical verification & repair:

- **`cityu-timetable-csp`** (`csp_solver/`): Standalone exact Constraint Satisfaction Problem (CSP) solver & repair server (**zero PyTorch dependency**, lightweight install, proven feasibility & optimality within budget).
- **`cityu-timetable-attention`** (`attention_scheduler/`): Standalone PyTorch CRN-agnostic Conflict-Aware Attention Neural Network + timetable heatmap renderer.
- **`data_pipeline/`**: Shared Python standard-library-only CRN catalog scraper (public zero-login CityU Banner Dynamic Schedule `bwckschd`) and privacy-safe DegreeWorks audit parser.

---

## Repository Layout

```text
GE2340_Project/
├── data/
│   ├── courses_with_crn.json        # Pre-bundled public CityU Sem B 2026/27 catalog (term 202702)
│   └── student_profiles.json        # 4 strictly anonymized sample BSCCS profiles (zero PII)
├── data_pipeline/                   # Shared stdlib-only CRN scraper + privacy-safe DegreeWorks parser
│   ├── crn_scraper.py               # Public zero-login Banner (bwckschd) & legacy AIMS (hwscrssh) parser/scraper
│   ├── degreeworks.py               # HTML/text/JSON DegreeWorks parser, PII scrubber, and solver-slot builder
│   └── __main__.py                  # Unified CLI: `python3 -m data_pipeline {crn|degreeworks|validate}`
├── csp_solver/                      # Exact runtime CSP solver & repair layer + standalone FastMCP server (10 tools) + Skill
│   ├── mcp_config.example.json
│   └── skill/cityu-timetable-csp/SKILL.md
├── attention_scheduler/             # Conflict-Aware Attention-NN + standalone FastMCP server (10 tools) + Skill
│   ├── mcp_config.example.json
│   └── skill/cityu-timetable-scheduler/SKILL.md
├── crn_script.py                    # Backwards-compatible CLI wrapper around `data_pipeline.crn_scraper`
└── fetch_degreeworksE.py            # Backwards-compatible CLI wrapper around `data_pipeline.degreeworks`
```

---

## 1. How to Install the MCP Server(s) & Agent Skill(s)

### Step 1: Clone the Repo & Create a Python 3.12+ Virtual Environment

Pick **either** the lightweight CSP-only install (no PyTorch) **or** the full Attention-NN + CSP install:

```bash
git clone <your-repo-url> GE2340_Project
cd GE2340_Project

# Create a virtual environment (Linux / macOS)
python3 -m venv .venv

# Option A — Lightweight CSP-only (fast install, NO PyTorch required)
.venv/bin/pip install numpy mcp

# Option B — Full Attention-NN + CSP (installs PyTorch, matplotlib, numpy, mcp, pytest)
.venv/bin/pip install -e ./attention_scheduler
```

> **Windows PowerShell note:** Replace `.venv/bin/python` and `.venv/bin/pip` with `.venv\Scripts\python.exe` and `.venv\Scripts\pip.exe` in commands and `mcp_config.json`. *(Keep `.venv` outside git — it is already in `.gitignore`.)*

### Step 2: Install the MCP Server(s) & Agent Skill(s) in Antigravity

Antigravity loads MCP servers either via a **workspace plugin** (recommended — bundles skills + MCP servers cleanly inside any workspace) or via your **global config** (`~/.gemini/config/mcp_config.json`).

> **Important (64-character tool-name limit):** Antigravity namespaces plugin MCP tools as `mcp_<plugin_dir>_<server_key>_<tool_name>`, and drops any tool whose prefixed name exceeds **64 characters**. Keep the plugin folder (`cityu`) and server keys (`cityu-csp`, `cityu-attn`) short so all 10 + 10 tools register cleanly.

#### Option A — Workspace-Scoped Plugin *(Recommended)*

Create `.agents/plugins/cityu/` in your target workspace (replacing `/PATH/TO/GE2340_Project` with your actual clone path):

```bash
mkdir -p .agents/plugins/cityu/skills/cityu-timetable-csp \
         .agents/plugins/cityu/skills/cityu-timetable-scheduler

cp csp_solver/skill/cityu-timetable-csp/SKILL.md \
   .agents/plugins/cityu/skills/cityu-timetable-csp/SKILL.md

cp attention_scheduler/skill/cityu-timetable-scheduler/SKILL.md \
   .agents/plugins/cityu/skills/cityu-timetable-scheduler/SKILL.md

printf '{\n  "name": "cityu"\n}\n' > .agents/plugins/cityu/plugin.json
```

Then write `.agents/plugins/cityu/mcp_config.json` (enable `cityu-csp` alone, `cityu-attn` alone, or **both** together):

```json
{
  "mcpServers": {
    "cityu-csp": {
      "command": "/PATH/TO/GE2340_Project/.venv/bin/python",
      "args": ["-m", "csp_solver.src.mcp_server"],
      "env": {
        "PYTHONPATH": "/PATH/TO/GE2340_Project"
      }
    },
    "cityu-attn": {
      "command": "/PATH/TO/GE2340_Project/.venv/bin/python",
      "args": ["-m", "src.mcp_server"],
      "env": {
        "PYTHONPATH": "/PATH/TO/GE2340_Project/attention_scheduler",
        "MPLCONFIGDIR": "/tmp/matplotlib"
      }
    }
  }
}
```

#### Option B — Global Configuration *(Available in Every Workspace)*

1. Merge the `"cityu-csp"` and/or `"cityu-attn"` entries above into **`~/.gemini/config/mcp_config.json`**.
2. Copy the skill(s) into **`~/.gemini/config/skills/`**:
   ```bash
   mkdir -p ~/.gemini/config/skills/cityu-timetable-csp ~/.gemini/config/skills/cityu-timetable-scheduler
   cp csp_solver/skill/cityu-timetable-csp/SKILL.md ~/.gemini/config/skills/cityu-timetable-csp/SKILL.md
   cp attention_scheduler/skill/cityu-timetable-scheduler/SKILL.md ~/.gemini/config/skills/cityu-timetable-scheduler/SKILL.md
   ```

*(Reference templates are also provided at [`csp_solver/mcp_config.example.json`](csp_solver/mcp_config.example.json) and [`attention_scheduler/mcp_config.example.json`](attention_scheduler/mcp_config.example.json).)*

---

## 2. How to Get CRNs (CityU Course Catalog)

`data/courses_with_crn.json` is **pre-bundled** for Semester B 2026/27 (`202702`), so you can start scheduling immediately. Whenever you want a fresh pull or a different semester term (e.g. `202609`, `202702`), pick any of 3 zero-login options:

### Option A — In Chat via MCP *(Easiest)*
Ask your agent to refresh the catalog; it invokes `refresh_crn_catalog` directly against CityU's public zero-login Banner Dynamic Schedule (`bwckschd`) and reloads the in-memory cache automatically:
- **All live CityU departments (41 subjects discovered automatically):**
  ```json
  refresh_crn_catalog(term="202702")
  ```
- **Fast targeted refresh for specific subjects (e.g., Marketing + College of Business + GE):**
  ```json
  refresh_crn_catalog(term="202702", subjects=["MKT", "CB", "GE"])
  ```

### Option B — CLI Script *(Stdlib-Only, Zero Login)*
```bash
# Full catalog across all live CityU subjects
python3 -m data_pipeline crn --term 202702 --output data/courses_with_crn.json

# Fast targeted pull (optional --subjects and --level B for Bachelor/UG only)
python3 -m data_pipeline crn --term 202702 --subjects MKT CB GE --level B --output data/courses_with_crn.json

# Backwards-compatible root script wrapper (same flags)
python3 crn_script.py --term 202702 --subjects MKT CB GE --level B

# Validate catalog schema compatibility with both solvers
python3 -m data_pipeline validate --catalog data/courses_with_crn.json
```

### Option C — Offline Saved Banweb HTML
If you saved Banweb Dynamic Schedule (`bwckschd`) or legacy AIMS (`hwscrssh`) HTML pages from a browser, parse them offline with zero network calls:
- **In chat via MCP:** `parse_banweb_html_to_catalog(overview_html=..., detail_html_by_code=..., term="202702", merge_with_existing=true, save_to_path="data/courses_with_crn.json")`
- **CLI:** `python3 -m data_pipeline crn --term 202702 --from-html-dir path/to/html_dir --output data/courses_with_crn.json`

---

## 3. How to Get Your DegreeWorks Audit (Privacy-Safe, Zero PII)

1. Log in to **CityU AIMS** -> **Study Plan** -> **DegreeWorks**.
2. Click **`Expand all`** at the top of the worksheet so all remaining requirement blocks (`Still needed:`) are visible.
3. Feed your audit into the scheduler using any of 3 paths:

### Option A — In Chat via MCP *(Easiest)*
Copy-paste the expanded DegreeWorks page text directly into chat (or save the page as `.html` and share its local file path, or let the agent's browser view it after you log in). The agent calls:
```json
ingest_degreeworks_audit(content="<pasted text, HTML, or local file path>", target_credits=15)
```
It automatically detects your `major` and `college` (e.g. `MKT` / `CB`, `EE` / `CENG`, `CSC` / `CC`), strips all personal identifiers (names, IDs, emails, advisor info, and academic averages), checks prerequisites/exclusives/restrictions against the CRN catalog, and returns solver-ready `custom_slots`.

### Option B — CLI Script on Saved HTML or Text *(Stdlib-Only)*
```bash
# From a saved DegreeWorks HTML page
python3 fetch_degreeworksE.py --from-html my_audit.html --target-credits 15

# Or from copy-pasted plain text via the unified pipeline CLI
python3 -m data_pipeline degreeworks --from-text my_audit.txt --target-credits 15 --json
```

### Option C — Live Browser Capture *(Optional Playwright)*
If `playwright` is installed in your `.venv`, launch a clean local Chrome/Edge window, log in to CityU AIMS yourself, and let the script auto-expand and parse DegreeWorks:
```bash
python3 fetch_degreeworksE.py --browser
```

> **Privacy Guarantee:** Personal audit files and scrape caches (`degreeworks_audit.json`, `*degreeworks*.html`, `*degreeworks*.txt`, `data/raw_html_*`, `data/detail_html_*`, and `data/cache/`) are listed in [`.gitignore`](.gitignore) so they are never accidentally committed to git.

---

## 4. How to Use It (End-to-End Walkthrough)

### Example Chat Prompt (Any Major — e.g., Marketing / College of Business)

> *"I'm a Marketing (`MKT`, College of Business) student planning 15 credits for Semester B 2026/27. Here is my pasted DegreeWorks audit [paste text or HTML path]. I want no classes before 11:00, Fridays completely off, and a compact schedule with minimal gaps. Please give me a verified conflict-free timetable and my 3-round AIMS CRN checklist."*

### What the Agent Executes Behind the Scenes

1. **`check_data_status()`** — Verifies `data/courses_with_crn.json` is valid and up to date for term `202702`.
2. **`refresh_crn_catalog(term="202702", subjects=["MKT", "CB", "GE"])`** *(only if missing or requesting a new term/fresh seat data)*.
3. **`ingest_degreeworks_audit(content=..., target_credits=15)`** — Auto-detects `major="MKT"`, `college="CB"`, strips all personal identifiers, filters eligible courses against the CRN catalog, and produces `custom_slots`.
4. **Solve & Verify:**
   - **With `cityu-timetable-csp`:** Calls `solve_with_csp(custom_slots=..., major="MKT", college="CB", time_rules=[{"type": "after_time", "time": "11:00", ...}, {"type": "day_off", "day": 4, ...}], w_dense_gaps=1.3, min_days_off=1)` for an exact, conflict-free schedule.
   - **With `cityu-timetable-attention`:** Calls `schedule_with_attention(custom_slots=..., major="MKT", college="CB", ..., mode="beam", beam_width=3)` (and optionally `render_timetable_heatmap(...)` for a visual PNG timetable).
   - **Optional Neural -> CSP Verify & Repair (when both servers are enabled):** Passes `selected_crns` from `schedule_with_attention` into `repair_schedule_with_csp(selected_crns=..., custom_slots=..., major="MKT", college="CB", ...)` to certify zero conflicts or repair any colliding slot.
5. **Output:** Presents feasibility & preference metrics, a Mon–Sat weekly timetable, and a **3-Round CityU AIMS CRN Registration Checklist** (Round 1 Core/Major, Round 2 Major Electives, Round 3 GE/Free) with every linked lecture + tutorial/lab CRN ready to paste into AIMS Add/Drop.

### Standalone CSP Command-Line Usage

You can also run the exact CSP solver directly from your terminal on any saved profile or DegreeWorks audit file:

```bash
# Solve directly from a fresh CRN catalog + any student's DegreeWorks HTML/text/JSON audit
.venv/bin/python -m csp_solver.src \
  --catalog data/courses_with_crn.json \
  --degreeworks-file my_audit.html \
  --major MKT --college CB \
  --target-credits 15 \
  --min-days-off 1 \
  --json

# Solve from a bundled anonymized profile and compare against Attention-NN + CSP repair
.venv/bin/python -m csp_solver.src --profile cs_year4_real_anon --compare-attention
```

---

## Quick Links & Module Docs

- **Attention-NN Setup, Architecture & Benchmarks:** [`attention_scheduler/README.md`](attention_scheduler/README.md) and [`attention_scheduler/results/benchmark_summary.md`](attention_scheduler/results/benchmark_summary.md)
- **Standalone CSP Solver & Repair Layer:** [`csp_solver/README.md`](csp_solver/README.md)
- **Agent Skills:** [`csp_solver/skill/cityu-timetable-csp/SKILL.md`](csp_solver/skill/cityu-timetable-csp/SKILL.md) and [`attention_scheduler/skill/cityu-timetable-scheduler/SKILL.md`](attention_scheduler/skill/cityu-timetable-scheduler/SKILL.md)

## Team Module Boundaries

- **`data_pipeline/`** — Shared stdlib-only CRN catalog scraper/validator (`crn_scraper.py`) and privacy-safe DegreeWorks audit parser/slot builder (`degreeworks.py`).
- **`csp_solver/`** — Standalone exact runtime CSP solver (`CSPSolver`), conflict repair layer, CLI, Agent Skill, and PyTorch-free FastMCP server (`cityu-timetable-csp`, 10 tools).
- **`attention_scheduler/`** — Standalone PyTorch Conflict-Aware Attention Neural Network (`checkpoints/attention_scheduler.pt`), FastMCP server (`cityu-timetable-attention`, 10 tools), Agent Skill, and pluggable `ExternalCSPSolver` benchmark harness (`--teammate-csp-module`).

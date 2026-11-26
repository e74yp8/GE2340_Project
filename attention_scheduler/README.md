# CityU Conflict-Aware Attention Course Scheduler & MCP Server

A **CRN-agnostic, variable-length Conflict-Aware Attention Neural Network** and **native Model Context Protocol (MCP) server + Agent Skill** for automated university course timetable scheduling at City University of Hong Kong (CityUHK, Semester B 2026/27).

> **Zero External LLM API Keys Required:** The agentic host (Google Antigravity IDE or an `agy` ACP web frontend) *is* the LLM. It reads the student's request/DegreeWorks audit, translates preferences into structured JSON via the included Agent Skill, and calls this module's standalone PyTorch Attention-NN over stdio MCP.

---

## 1. What to Do First (5-Minute Setup)

### Step 1: Verify (or Create) the Python Virtual Environment
If you already have the shared workspace `.venv` at `/home/ketsuro/CityU/GE2340/.venv` (Python 3.14 with CUDA PyTorch + `mcp`), verify it works:

```bash
/home/ketsuro/CityU/GE2340/.venv/bin/python -c "import torch; from mcp.server.fastmcp import FastMCP; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())"
```

Or on a fresh machine (Python >= 3.12), create a `.venv` and install this package:

```bash
cd /home/ketsuro/CityU/GE2340/GE2340_Project/attention_scheduler
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Run the test suite to confirm everything is healthy:

```bash
cd /home/ketsuro/CityU/GE2340/GE2340_Project/attention_scheduler
/home/ketsuro/CityU/GE2340/.venv/bin/python -m pytest -v
```

### Step 2: Register the MCP Server & Agent Skill in Antigravity

Choose either **Option A (workspace-scoped, recommended for this repo)** or **Option B (machine-global)**:

#### Option A — Workspace-Scoped (`.agents/` inside your workspace)
```bash
# 1. Copy the MCP server config into your workspace
mkdir -p /home/ketsuro/CityU/GE2340/GE2340_Project/.agents
cp /home/ketsuro/CityU/GE2340/GE2340_Project/attention_scheduler/mcp_config.example.json \
   /home/ketsuro/CityU/GE2340/GE2340_Project/.agents/mcp_config.json

# 2. Copy the Agent Skill into your workspace
mkdir -p /home/ketsuro/CityU/GE2340/GE2340_Project/.agents/skills/cityu-timetable-scheduler
cp /home/ketsuro/CityU/GE2340/GE2340_Project/attention_scheduler/skill/cityu-timetable-scheduler/SKILL.md \
   /home/ketsuro/CityU/GE2340/GE2340_Project/.agents/skills/cityu-timetable-scheduler/SKILL.md
```

#### Option B — Machine-Global (`~/.gemini/`)
```bash
# 1. Merge the "cityu-timetable-attention" entry from mcp_config.example.json into ~/.gemini/antigravity/mcp_config.json
#    (or inspect/copy ~/.gemini/config/mcp_config.json depending on your Antigravity setup):
mkdir -p ~/.gemini/config ~/.gemini/antigravity/skills/cityu-timetable-scheduler
cp /home/ketsuro/CityU/GE2340/GE2340_Project/attention_scheduler/mcp_config.example.json \
   ~/.gemini/config/cityu-timetable-mcp.json

# 2. Install the Agent Skill globally so any workspace can invoke it:
cp /home/ketsuro/CityU/GE2340/GE2340_Project/attention_scheduler/skill/cityu-timetable-scheduler/SKILL.md \
   ~/.gemini/antigravity/skills/cityu-timetable-scheduler/SKILL.md
```

*(If your `.venv` is in a different path than `/home/ketsuro/CityU/GE2340/.venv/bin/python`, update `"command"`, `"cwd"`, and `"PYTHONPATH"` in your copied `mcp_config.json`.)*

### Step 3: Try It Immediately

**1-Line Terminal Smoke Test** (works from any working directory, e.g. `/tmp`):

```bash
PYTHONPATH=/home/ketsuro/CityU/GE2340/GE2340_Project/attention_scheduler \
  /home/ketsuro/CityU/GE2340/.venv/bin/python -c '
from src.agent_tools import schedule_with_attention
res = schedule_with_attention(
    profile_id="cs_year4_real_anon",
    time_rules=[{"type": "after_time", "time": "12:30", "days": [0,1,2,3,4,5], "penalty": -1.0, "bonus": 0.4}],
    w_time_grid=1.4, w_dense_gaps=1.2, w_fewer_days=1.0, w_course_pref=0.65,
    min_days_off=1, course_prefs={"CS4493": 0.85, "CS4296": -0.2}, mode="beam"
)
print(res["markdown_summary"])
'
```

**Example Chat Prompt in Antigravity** (once the MCP server + Skill are registered):

> *"Check my Year 4 CS progress (`cs_year4_real_anon`) and schedule lessons after 12:30, at least 1 day off, dense timetable, prefer CS4493 over CS4296 unless timing is much better."*

---

## 2. How the Agent Puts Student Data In (Exact Input Patterns & JSON Schemas)

**Important:** The agent LLM **never edits Python code or hardcodes courses**. Instead, it passes structured JSON arguments directly to the `cityu-timetable-attention` MCP tools (`search_courses`, `schedule_with_attention`, `evaluate_crns`, `render_timetable_heatmap`).

There are **4 supported ways** to feed student and catalog data into the scheduler:

### Way 1 — Real Student from Live DegreeWorks / PDF / Pasted Text *(Recommended)*
1. The student pastes their DegreeWorks text, uploads an audit PDF in chat, or lets the Antigravity browser agent read their DegreeWorks page.
2. The agent extracts the student's `major` (e.g. `"CSC"`), `completed_courses`, and remaining curriculum requirement buckets.
3. *(Optional)* For broad buckets like *"CS AI electives"* or *"Area 3 GE"*, the agent calls `search_courses(subject="CS", query="AI", major="CSC", completed_courses=[...])` to verify prerequisite & restriction eligibility.
4. The agent calls `schedule_with_attention` using **`custom_slots`** (exact slot keys: `slot_id`, `name`, `courses`, `required`, `registration_round`):

```json
{
  "custom_slots": [
    {
      "slot_id": "core_1",
      "name": "Software Design",
      "courses": ["CS3342"],
      "required": true,
      "registration_round": 1
    },
    {
      "slot_id": "cs_elective_1",
      "name": "CS Major Elective (3 cr)",
      "courses": ["CS4493", "CS4491", "CS4296", "CS4386", "CS4489"],
      "required": true,
      "registration_round": 2
    },
    {
      "slot_id": "ge_free_1",
      "name": "GE / Free Elective",
      "courses": ["GE1205", "GE1102", "GE1308"],
      "required": false,
      "registration_round": 3
    }
  ],
  "major": "CSC",
  "time_rules": [
    {"type": "after_time", "time": "12:30", "days": [0, 1, 2, 3, 4, 5], "penalty": -1.0, "bonus": 0.4}
  ],
  "w_time_grid": 1.4,
  "w_dense_gaps": 1.2,
  "w_fewer_days": 1.0,
  "w_course_pref": 0.65,
  "min_days_off": 1,
  "course_prefs": {"CS4493": 0.85, "CS4296": -0.2},
  "mode": "beam",
  "beam_width": 3
}
```

### Way 2 — Quick Ad-Hoc Course List
When a student already knows the exact courses they want to take this semester, the agent passes **`course_codes`** directly:

```json
{
  "course_codes": ["CS3342", "JC2066", "CS4493", "GE1205"],
  "major": "CSC",
  "time_rules": [
    {"type": "day_off", "day": 4, "penalty": -1.0}
  ],
  "w_dense_gaps": 1.2,
  "min_days_off": 1,
  "mode": "beam",
  "beam_width": 3
}
```

### Way 3 — Saved Anonymized Profiles (`data/student_profiles.json`)
For repeatable demos or returning students, the agent calls:
1. `list_student_profiles()` → discovers available `profile_id` values (`cs_year4_real_anon`, `cs_year1_semB_syn`, `cs_year2_semB_syn`, `cs_year3_semB_syn`).
2. `get_student_progress(profile_id="cs_year4_real_anon")` → retrieves completed/in-progress courses, credits, and pre-filtered eligible requirement slots with section times & CRNs.
3. `schedule_with_attention(profile_id="cs_year4_real_anon", ...)` → schedules directly from the profile.

To add a new saved profile (strictly anonymized — **never** include student names, IDs, emails, or GPAs), append an entry to `GE2340_Project/data/student_profiles.json` matching this schema:

```json
{
  "profile_id": "cs_year3_custom_anon",
  "label": "Year 3 BSCCS (Anonymized)",
  "major": "CSC",
  "cohort": 2024,
  "credits_applied": 78.0,
  "credits_required": 120.0,
  "max_credits": 144.0,
  "completed_courses": ["CS1302", "CS2310", "CS3103", "CS3334"],
  "in_progress_courses": [],
  "requirement_slots": [
    {
      "slot_id": "core_cs3342",
      "name": "Software Design (CS3342)",
      "required": true,
      "registration_round": 1,
      "courses": ["CS3342"]
    },
    {
      "slot_id": "major_elective_1",
      "name": "CS Major Elective 1",
      "required": true,
      "registration_round": 2,
      "courses": ["CS4493", "CS4491", "CS4296", "CS4386"]
    }
  ]
}
```

### Way 4 — New Semester / Updated CRNs (`data/courses_with_crn.json`)
When CityU publishes a new semester's master class schedule, simply drop the freshly scraped JSON into `GE2340_Project/data/courses_with_crn.json`. **Zero retraining of `checkpoints/attention_scheduler.pt` is required** because the Attention-NN never embeds CRNs or course IDs!

Required JSON structure for `courses_with_crn.json`:

```json
{
  "term": 202702,
  "semester": "Semester B 2026/27",
  "courses": [
    {
      "full_code": "CS4493",
      "subject": "CS",
      "title": "Natural Language Processing",
      "credit": "3",
      "prerequisites": "CS3334",
      "exclusive_courses": "",
      "sections": [
        {
          "crn": "15721",
          "section": "C01",
          "credit": "3",
          "restrictions": ["Only for Major: CSC"],
          "meetings": [
            {
              "day_of_week": 2,
              "start_time": "14:00",
              "end_time": "16:50",
              "building": "YEUNG",
              "room": "LT-14"
            }
          ]
        }
      ]
    }
  ]
}
```

---

## 3. Complete End-to-End Agent Walkthrough

### Turn 1 — Student's Natural-Language Request
> *"Use my Year 4 CS profile (`cs_year4_real_anon`). I want lessons after 12:30, at least 1 day off, dense timetable, and prefer CS4493 over CS4296 unless timing is much better."*

**MCP Tool Call Issued by the Agent (`schedule_with_attention`):**
```json
{
  "profile_id": "cs_year4_real_anon",
  "time_rules": [
    {"type": "after_time", "time": "12:30", "days": [0, 1, 2, 3, 4, 5], "penalty": -1.0, "bonus": 0.4}
  ],
  "w_time_grid": 1.4,
  "w_dense_gaps": 1.2,
  "w_fewer_days": 1.0,
  "w_course_pref": 0.65,
  "min_days_off": 1,
  "course_prefs": {"CS4493": 0.85, "CS4296": -0.2},
  "mode": "beam",
  "beam_width": 3
}
```

**JSON Response Returned by the MCP Server (abbreviated):**
```json
{
  "ok": true,
  "source": "cs_year4_real_anon",
  "mode": "beam",
  "selected": [
    {"course_code": "CS4493", "sections": ["C01", "T01"], "crns": ["15721", "15723"], "times": "Tue 14:00-16:50, Tue 17:00-17:50", "registration_round": 2},
    {"course_code": "CS4489", "sections": ["C61", "T61"], "crns": ["14375", "14376"], "times": "Tue 18:30-21:20, Tue 21:30-22:20", "registration_round": 2},
    {"course_code": "GE1205", "sections": ["S01"], "crns": ["12716"], "times": "Wed 15:00-17:50", "registration_round": 3}
  ],
  "selected_crns": ["15721", "15723", "14375", "14376", "12716"],
  "eval": {
    "feasible": true,
    "preference_satisfaction": 94.13,
    "free_weekdays": 3,
    "min_days_off_met": true,
    "total_gap_hours": 0.5,
    "total_credits": 9.0
  },
  "crn_checklist": {
    "round_1": [],
    "round_2": [
      {"course_code": "CS4493", "sections": ["C01", "T01"], "crns": ["15721", "15723"]},
      {"course_code": "CS4489", "sections": ["C61", "T61"], "crns": ["14375", "14376"]}
    ],
    "round_3": [
      {"course_code": "GE1205", "sections": ["S01"], "crns": ["12716"]}
    ]
  },
  "markdown_summary": "# CityU Attention-NN Schedule (cs_year4_real_anon)..."
}
```

### Turn 2 — Multi-Turn Follow-Up Feedback
> *"Nice! Actually also bump CS4491 priority and show me a heatmap."*

The agent merges `"CS4491": 0.9` into `course_prefs`, re-calls `schedule_with_attention(...)`, and calls `render_timetable_heatmap(crns=result["selected_crns"], time_rules=..., title="Year 4 BSCCS Schedule")` to produce a side-by-side 6×28 PNG heatmap.

---

## 4. Folder Structure

```text
GE2340_Project/
├── data/
│   ├── courses_with_crn.json               # Public CityU Sem B 2026/27 course catalog (900 courses)
│   └── student_profiles.json               # 4 strictly anonymized BSCCS student profiles (zero PII)
└── attention_scheduler/
    ├── pyproject.toml                      # Dependencies (torch, numpy, matplotlib, pydantic, mcp, pytest)
    ├── mcp_config.example.json             # Ready-to-use stdio MCP server config
    ├── README.md                           # This guide
    ├── checkpoints/
    │   ├── attention_scheduler.pt          # Trained Conflict-Aware AttentionScheduler weights (461k params)
    │   └── train_metrics.json              # Training history & held-out evaluation metrics
    ├── skill/
    │   └── cityu-timetable-scheduler/
    │       └── SKILL.md                    # Antigravity Agent Skill for NL -> MCP scheduling workflow
    ├── src/
    │   ├── catalog.py                      # CityU catalog loader, prerequisite parser, linked-section pairing
    │   ├── preferences.py                  # 6×28 UserPreference mask & ground-truth schedule evaluator
    │   ├── dataset.py                      # Synthetic generator, ExternalCSPSolver adapter, offline training oracle
    │   ├── attention_model.py              # CRN-agnostic Pairwise-Biased Transformer + Greedy/Beam decoders
    │   ├── train_attention.py              # Step-wise imitation learning trainer (CUDA/CPU)
    │   ├── agent_tools.py                  # 6 pure-JSON CWD-independent runtime tools (Attention-NN only)
    │   ├── mcp_server.py                   # Official FastMCP stdio server (`cityu-timetable-attention`)
    │   └── benchmark.py                    # Multi-split benchmark & 300-DPI report figure generator
    ├── results/
    │   ├── benchmark_summary.json          # Full machine-readable benchmark results
    │   ├── benchmark_summary.md            # Markdown tables ready for reports
    │   ├── fig_benchmark_comparison.png    # Feasibility, Preference Satisfaction & Latency bar charts
    │   ├── fig_timetable_heatmap.png       # 6×28 User Preference Mask vs. Selected Schedule heatmap
    │   └── fig_attention_weights.png       # Conflict-aware Self-Attention heatmap
    └── tests/
        ├── test_catalog_prefs.py           # Catalog, prerequisite, linked-section & privacy tests
        ├── test_attention.py               # CRN invariance, variable-length & checkpoint tests
        └── test_mcp_e2e.py                 # Static boundary audit, 6-tool E2E & FastMCP server tests
```

---

## 5. Architecture, Zero-Shot CRN Invariance & Runtime Boundary

The runtime neural scheduler (`src/attention_model.py`) is a 3-layer **Pairwise-Biased Multi-Head Self-Attention Transformer** (`d_model=128`, `num_heads=8`, 461,841 parameters) with FiLM preference modulation:

- **100% CRN- & Course-ID-Agnostic:** Each candidate section combination is encoded solely via 39 geometric/preference/state features (day/time occupancy, 6×28 preference mask match, course preference scalar, dynamic overlap/gap/days-off deltas, global preference weights) plus a 5-dimensional pairwise relation bias $E_{ij}$ (`overlap`, `same_slot`, `same_course`, `same_day_ratio`, `min_same_day_gap`).
- **Strict Zero-Shot Transfer:** Shuffling every CRN and `combo_id` produces **`max_abs_logit_diff = 0.0`** (100% identical logits and schedules). On 200 scheduling problems built from a strictly disjoint 20% unseen course pool (156 courses never seen during training) with randomized CRNs, Beam-3 achieves **96.5% feasibility** and **78.47% preference satisfaction** (94.7% of the exact reference upper bound) with **zero retraining**.
- **Strict Runtime Boundary:** The offline branch-and-bound reference oracle in `src/dataset.py` is used *exclusively* for offline training-label generation and benchmark upper-bound comparison. `src/agent_tools.py` and `src/mcp_server.py` **never** import or call it — all live scheduling runs exclusively through `checkpoints/attention_scheduler.pt`.

---

## 6. MCP Server Reference & Future `agy` ACP Web Frontend

All 6 tools registered on `FastMCP("cityu-timetable-attention")` (`python -m src.mcp_server`) resolve paths via `Path(__file__).resolve()`, so they work from any working directory:

| Tool | Purpose |
|---|---|
| `list_student_profiles` | List anonymized CityU student profiles |
| `get_student_progress` | Inspect completed/in-progress courses, credits, and eligible requirement slots |
| `search_courses` | Search catalog by subject, keyword, major restrictions, and prerequisites |
| `schedule_with_attention` | Generate conflict-free schedules via `checkpoints/attention_scheduler.pt` (`beam`, `greedy`, `raw`) + 3-round CRN checklist |
| `evaluate_crns` | Validate any CRN list for conflicts, gaps, free weekdays, and preference satisfaction |
| `render_timetable_heatmap` | Render a side-by-side 6×28 preference-mask vs. schedule PNG heatmap |

To build a student-facing web UI without managing any external LLM API keys, connect your frontend via the **Antigravity CLI (`agy`) Agent Client Protocol (ACP)** to an Antigravity session with this MCP server and `SKILL.md` enabled.

---

## 7. Plugging In a Teammate's CSP / Lagrangian Solver for Benchmarking

`src/dataset.py` exposes the `ExternalCSPSolver` protocol (`solve(slots, pref) -> dict`) so a teammate's independent CSP / Lagrangian relaxation solver can be benchmarked directly alongside the Attention-NN without modifying any neural code:

```bash
MPLCONFIGDIR=/tmp/matplotlib \
  /home/ketsuro/CityU/GE2340/.venv/bin/python -m src.benchmark \
  --teammate-csp-module path.to.teammate_solver:TeammateCSPSolver
```

Supported `--teammate-csp-module` specs:
- `module.path:ClassName` (instantiated with no args; implements `.solve(slots, pref) -> dict`)
- `module.path:function_name` (callable `(slots, pref) -> dict`)
- `module.path` (auto-discovers `create_solver`, `CSPSolver`, or `solve`)

Each solver return dict should contain `{"selected": list[SectionCombo], "eval": dict, "time_ms": float}` (`eval` and `time_ms` are auto-computed if omitted).

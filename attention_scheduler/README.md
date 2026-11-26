# CityU Conflict-Aware Attention Course Scheduler & MCP Server

A **CRN-agnostic, variable-length Conflict-Aware Attention Neural Network** and **native Model Context Protocol (MCP) server + Agent Skill** for automated university course timetable scheduling at City University of Hong Kong (CityUHK, Semester B 2026/27).

> **Zero External LLM API Keys Required:** The agentic host (e.g., Google Antigravity IDE or `agy` ACP web frontend) *is* the LLM. It parses natural-language student preferences directly via the included Agent Skill and invokes this module's standalone PyTorch Attention-NN scheduler over stdio MCP.

---

## Folder Structure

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

## Core Architecture & Zero-Shot CRN Invariance

The runtime neural scheduler (`src/attention_model.py`) is a 3-layer **Pairwise-Biased Multi-Head Self-Attention Transformer** (`d_model=128`, `num_heads=8`, 461,841 parameters) with FiLM preference modulation:

- **100% CRN- & Course-ID-Agnostic:** Every candidate section combination is represented solely by 39 geometric/preference/state features (day/time distribution, 6×28 time-grid match, course preference scalar, dynamic overlap/gap/days-off deltas, and global preference weights) plus a 5-dimensional pairwise relation bias $E_{ij}$ (`overlap`, `same_slot`, `same_course`, `same_day_ratio`, `min_same_day_gap`).
- **Strict Zero-Shot Transfer:** Shuffling every CRN and `combo_id` produces **`max_abs_logit_diff = 0.0`** (100% identical logits and schedules). Evaluating on 200 scheduling problems built from a strictly disjoint 20% unseen course pool (156 courses never seen in training) with randomized CRNs achieves **96.5% feasibility** and **94.7% of oracle preference satisfaction** with **zero retraining**.
- **Strict Runtime Boundary:** The offline branch-and-bound reference oracle in `src/dataset.py` is used *exclusively* for offline training-label generation and benchmark upper-bound reference. `src/agent_tools.py` and `src/mcp_server.py` **never** import or invoke it — all live scheduling runs solely through the trained PyTorch checkpoint `checkpoints/attention_scheduler.pt`.

---

## Quick Start

### 1. Environment & Tests
Using the shared Python virtual environment (Python 3.12+ with PyTorch, Matplotlib, MCP, and Pytest):

```bash
cd /home/ketsuro/CityU/GE2340/GE2340_Project/attention_scheduler
/home/ketsuro/CityU/GE2340/.venv/bin/python -m pytest -v
```

### 2. Run the Stdio MCP Server
All paths (`data/courses_with_crn.json`, `data/student_profiles.json`, `checkpoints/attention_scheduler.pt`) resolve via `Path(__file__).resolve()`, so the server works from any working directory:

```bash
PYTHONPATH=/home/ketsuro/CityU/GE2340/GE2340_Project/attention_scheduler \
  /home/ketsuro/CityU/GE2340/.venv/bin/python -m src.mcp_server
```

Registered MCP tools on `FastMCP("cityu-timetable-attention")`:
| Tool | Purpose |
|---|---|
| `list_student_profiles` | List anonymized CityU student profiles |
| `get_student_progress` | Inspect completed/in-progress courses, credits, and eligible requirement slots |
| `search_courses` | Search catalog by subject, keyword, major restrictions, and prerequisites |
| `schedule_with_attention` | Generate conflict-free schedules using `checkpoints/attention_scheduler.pt` (`beam`, `greedy`, `raw`) + 3-round CRN checklist |
| `evaluate_crns` | Evaluate any CRN list for conflicts, gaps, free weekdays, and preference satisfaction |
| `render_timetable_heatmap` | Render a side-by-side 6×28 preference-mask vs. schedule PNG heatmap |

### 3. Antigravity MCP & Skill Configuration (and Future `agy` ACP Web Frontend)
1. Register the MCP server using [`mcp_config.example.json`](mcp_config.example.json) in your Antigravity MCP settings.
2. Install or point Antigravity to the Agent Skill at [`skill/cityu-timetable-scheduler/SKILL.md`](skill/cityu-timetable-scheduler/SKILL.md).
3. For a web UI frontend, connect via the **Antigravity CLI (`agy`) Agent Client Protocol (ACP)** to an agent session with this MCP server + Skill attached — no backend LLM API key or custom glue code is needed.

---

## Plugging In a Teammate's CSP / Lagrangian Solver for Benchmarking

`src/dataset.py` exposes the `ExternalCSPSolver` protocol (`solve(slots, pref) -> dict`) so a teammate's exact CSP / Lagrangian relaxation solver can be benchmarked directly alongside the Attention-NN without modifying any neural code:

```bash
MPLCONFIGDIR=/tmp/matplotlib \
  /home/ketsuro/CityU/GE2340/.venv/bin/python -m src.benchmark \
  --teammate-csp-module path.to.teammate_solver:TeammateCSPSolver
```

Supported `--teammate-csp-module` specs:
- `module.path:ClassName` (instantiated with no args; must implement `.solve(slots, pref) -> dict`)
- `module.path:function_name` (callable `(slots, pref) -> dict`)
- `module.path` (auto-discovers a `solve` function or `ExternalCSPSolver` subclass)

Each solver return dict should contain `{"selected": list[SectionCombo], "eval": dict, "time_ms": float}` (if `eval` is omitted, `benchmark.py` computes it automatically via `evaluate_schedule`).

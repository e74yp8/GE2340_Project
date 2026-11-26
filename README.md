# GE2340 Smart Course Timetable Scheduler (CityUHK)

An agentic, multi-paradigm course timetable scheduling project for **City University of Hong Kong (CityUHK, Semester B 2026/27)**.

This repository is organized so each team component lives in its own clean subfolder while sharing a single public/anonymized `data/` directory:

```text
GE2340_Project/
├── data/
│   ├── courses_with_crn.json        # Public CityU Sem B 2026/27 course catalog (900 courses, 3,090 sections)
│   └── student_profiles.json        # 4 strictly anonymized BSCCS student profiles (zero PII)
├── attention_scheduler/             # CRN-agnostic Conflict-Aware Attention-NN + FastMCP server + Agent Skill
└── <teammate_modules>/              # Sibling folders for teammates' CSP / Lagrangian solver, frontend, etc.
```

## Quick Links

- **Getting Started & Agent Data-Input Guide:** [`attention_scheduler/README.md`](attention_scheduler/README.md) — *Start here! Covers 5-minute setup, MCP + Skill registration, and all 4 ways the agent passes student data in.*
- **Antigravity Agent Skill:** [`attention_scheduler/skill/cityu-timetable-scheduler/SKILL.md`](attention_scheduler/skill/cityu-timetable-scheduler/SKILL.md) — *Instructions for the host LLM to translate natural-language preferences into structured MCP tool calls.*
- **Benchmark Results & Figures:** [`attention_scheduler/results/benchmark_summary.md`](attention_scheduler/results/benchmark_summary.md) — *In-distribution (N=200), zero-shot unseen-course + shuffled-CRN (N=200), and 4 realistic CityU student profile benchmarks.*

## Team Module Boundaries

- **`attention_scheduler/`** provides the standalone PyTorch Conflict-Aware Attention Neural Network (`checkpoints/attention_scheduler.pt`), the no-API `FastMCP` stdio server (`cityu-timetable-attention`), the Antigravity Agent Skill, and a pluggable `ExternalCSPSolver` benchmark adapter (`--teammate-csp-module`).
- **Teammate CSP / Lagrangian Solver & UI modules** can be added as sibling directories alongside `attention_scheduler/` and benchmarked directly against the Attention-NN using the shared `data/` files and `ExternalCSPSolver` protocol.

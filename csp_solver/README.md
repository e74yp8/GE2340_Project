# csp_solver — runtime CSP layer

Constraint-satisfaction layer for the GE2340 timetable project. It is the layer
the plan calls "驗證與修復": the attention model *constructs* a timetable and is
right about 95–98 % of the time; this package *proves* feasibility and repairs the
rest.

Sibling module to `attention_scheduler/`; it reads the shared `data/` catalog and
uses the same `evaluate_schedule` objective, so numbers are directly comparable.

## Model

| Element | Definition |
|---|---|
| Variables | one per requirement slot (core, major elective, GE, …) |
| Domains | the slot's candidate section combos, each already bundling linked lecture/tutorial/lab sections |
| H1 | no two chosen combos occupy the same 30-minute cell |
| H2 | exactly one combo per **required** slot; optional slots may stay empty |
| H3 | no course code appears twice |
| H4 | only the slots in the student's requirement list are considered |

Soft preferences (time-grid alignment, gap hours, free weekdays, course interest)
are **not** constraints: they form the objective, evaluated by
`attention_scheduler/src/preferences.py:evaluate_schedule`, exactly as for the
neural model.

## Interface

Implements the `ExternalCSPSolver` protocol from `attention_scheduler/src/dataset.py`:

```python
from csp_solver.src import CSPSolver

solver = CSPSolver(time_limit_s=2.0)
result = solver.solve(slots, pref)          # from scratch, exact within the budget
result = solver.repair(slots, pref, picked) # verify + repair a learned selection
```

Returns `{"selected", "eval", "time_ms", "optimal", "nodes_visited", ...}` plus,
for `repair`, `conflicts_before`, `repaired_slots`, `dropped_conflicts`.

Plug into the existing benchmark harness:

```bash
cd attention_scheduler
python -m src.benchmark --teammate-csp-module csp_solver.src
```

## CLI

```bash
# from the repository root, with the project venv
.venv\Scripts\python.exe -m csp_solver.src --list-profiles
.venv\Scripts\python.exe -m csp_solver.src --profile cs_year4_real_anon --compare-attention
.venv\Scripts\python.exe -m csp_solver.src --profile cs_year2_semB_syn --time-limit 5 --json
```

## Search

Depth-first search over slots with

* **MRV** — the slot with the fewest surviving candidates is decided first;
* **forward checking** — every remaining required slot must still have a legal value;
* **value ordering** — candidates are tried by a static preference heuristic, so a
  time-limited run still returns a good answer;
* **branch and bound** — complete assignments are scored and the best kept; the
  search stops at `time_limit_s` or `max_nodes`, reporting `optimal=False`.

Optional slots are skipped when nothing fits, which keeps a schedule feasible
instead of failing on a free elective.

## Measured on the bundled profiles

| Profile | Slots | CSP feasible | CSP score | Attention feasible | Attention score | CSP time |
|---|---:|---|---:|---|---:|---:|
| `cs_year4_real_anon` | 3 | yes | 0.800 | yes | 0.800 | 293 ms |
| `cs_year1_semB_syn` | 6 | yes | 0.550 | yes | 0.500 | 7 ms |
| `cs_year2_semB_syn` | 5 | yes | 0.575 | yes | 0.575 | 1 585 ms |
| `cs_year3_semB_syn` | 5 | yes | 0.600 | yes | 0.575 | 2 000 ms (budget) |

All four profiles are small enough that the attention model is also feasible, so
the repair path is exercised by tests rather than by these profiles. Larger or
more constrained instances are where the 2–5 % infeasibility reported in
`attention_scheduler/results/benchmark_summary.md` shows up.

Caveat for the report: exactness depends on the budget. `optimal=True` means the
search finished; `optimal=False` means the time or node limit stopped it and the
returned schedule is the best found so far.

## Tests

```bash
# from the repository root
.venv\Scripts\python.exe -m pytest csp_solver\tests -q
```

Covers: brute-force optimality on a tiny instance, infeasibility detection,
duplicate-course rejection, skipping an optional slot, repair of a conflicting
selection, no-op repair of a feasible one, and the `ExternalCSPSolver` contract.

## Notes

- Read-only: the package never writes files or contacts the network.
- No Canvas access, no credentials; all inputs come from `data/` or the caller.
- The offline oracle `attention_scheduler/src/dataset.py:solve_exact` remains the
  training-label oracle. This package is the runtime counterpart and is
  deliberately independent of it, so the two can be cross-checked.

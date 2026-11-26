"""Comprehensive benchmark & report-figure generator for the CityU Attention-NN Scheduler.

Compares:
- Training Oracle (Exact Ref) — offline branch-and-bound reference upper bound (`solve_exact`)
- Standalone Attention-NN (Conflict-Masked Beam-3)
- Standalone Attention-NN (Conflict-Masked Greedy)
- Standalone Attention-NN (Raw / Unmasked Greedy)
- Random Conflict-Aware Greedy Baseline
- Optional Teammate CSP / Lagrangian Solver plugged in via `--teammate-csp-module`
  using the `ExternalCSPSolver` adapter protocol in `src/dataset.py`

Evaluates across:
1. In-distribution held-out synthetic test split (N=200, 3-6 slots)
2. Zero-shot Unseen-Courses + Shuffled-CRNs test split (N=200, strictly disjoint courses)
3. All 4 realistic anonymized CityU student profiles (`data/student_profiles.json`)
   using structured preference rules matching the MCP Skill workflow

Outputs saved under `attention_scheduler/results/`:
- `benchmark_summary.json`
- `benchmark_summary.md`
- `fig_benchmark_comparison.png`
- `fig_timetable_heatmap.png`
- `fig_attention_weights.png`
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.agent_tools import evaluate_crns, schedule_with_attention
from src.attention_model import (
    DEFAULT_CHECKPOINT_PATH,
    extract_attention_weights,
    load_trained_model,
    predict_schedule,
)
from src.catalog import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_PROFILES_PATH,
    NUM_DAYS,
    NUM_SLOTS,
    SLOT_START_MIN,
    SLOT_STEP_MIN,
    RequirementSlot,
    SectionCombo,
    build_problem_slots,
    load_catalog,
    load_profiles,
)
from src.dataset import (
    ExternalCSPSolver,
    get_standard_splits,
    load_external_csp_solver,
    shuffle_problem_crns,
    solve_exact,
)
from src.preferences import UserPreference, evaluate_schedule, make_time_grid

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = PACKAGE_ROOT / "results"
DAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]

# Structured preferences representing Antigravity Skill -> MCP tool calls for the 4 profiles
PROFILE_SCENARIOS: dict[str, dict[str, Any]] = {
    "cs_year4_real_anon": {
        "description": (
            "Lessons after 12:30, at least 1 day off, dense timetable, "
            "prefer CS4493 over CS4296 unless timing is much better"
        ),
        "time_rules": [
            {"type": "after_time", "time": "12:30", "days": [0, 1, 2, 3, 4, 5], "penalty": -1.0, "bonus": 0.4}
        ],
        "w_time_grid": 1.4,
        "w_dense_gaps": 1.2,
        "w_fewer_days": 1.0,
        "w_course_pref": 0.65,
        "min_days_off": 1,
        "course_prefs": {"CS4493": 0.85, "CS4296": -0.2},
        "feedback_description": "Also bump CS4491 priority",
        "feedback_course_prefs": {"CS4493": 0.85, "CS4296": -0.2, "CS4491": 0.9},
    },
    "cs_year1_semB_syn": {
        "description": "Avoid mornings before 10:30, keep Fridays free, dense timetable",
        "time_rules": [
            {"type": "after_time", "time": "10:30", "days": [0, 1, 2, 3, 4, 5], "penalty": -1.0, "bonus": 0.4},
            {"type": "day_off", "day": 4, "penalty": -1.0},
        ],
        "w_time_grid": 1.2,
        "w_dense_gaps": 1.2,
        "w_fewer_days": 0.8,
        "w_course_pref": 0.5,
        "min_days_off": 1,
        "course_prefs": {},
        "feedback_description": "Finish before 18:00 as well",
        "feedback_extra_rules": [
            {"type": "before_time", "time": "18:00", "days": [0, 1, 2, 3, 4, 5], "penalty": -1.0, "bonus": 0.3}
        ],
    },
    "cs_year2_semB_syn": {
        "description": "No classes Wed 14:00-16:00, at least 1 day off, focus on AI/NLP electives",
        "time_rules": [
            {"type": "block_window", "day": 2, "start": "14:00", "end": "16:00", "penalty": -1.0}
        ],
        "w_time_grid": 1.2,
        "w_dense_gaps": 0.6,
        "w_fewer_days": 1.0,
        "w_course_pref": 0.85,
        "min_days_off": 1,
        "course_prefs": {"CS4486": 0.85, "CS4491": 0.75, "CS4386": 0.75, "CS4186": 0.6},
        "feedback_description": "Avoid mornings before 10:30 and keep dense",
        "feedback_extra_rules": [
            {"type": "after_time", "time": "10:30", "days": [0, 1, 2, 3, 4, 5], "penalty": -1.0, "bonus": 0.4}
        ],
    },
    "cs_year3_semB_syn": {
        "description": "Finish before 18:00, dense compact schedule, >=1 day off, security/cloud focus",
        "time_rules": [
            {"type": "before_time", "time": "18:00", "days": [0, 1, 2, 3, 4, 5], "penalty": -1.0, "bonus": 0.3}
        ],
        "w_time_grid": 1.2,
        "w_dense_gaps": 1.2,
        "w_fewer_days": 1.0,
        "w_course_pref": 0.85,
        "min_days_off": 1,
        "course_prefs": {"CS4286": 0.85, "CS4293": 0.8, "CS4296": 0.8, "CS4493": 0.65},
        "feedback_description": "Keep Mondays free if possible",
        "feedback_extra_rules": [{"type": "day_off", "day": 0, "penalty": -1.0}],
    },
}


def _slot_time_label(idx: int) -> str:
    mins = SLOT_START_MIN + idx * SLOT_STEP_MIN
    return f"{mins // 60:02d}:{mins % 60:02d}"


def _run_random_baseline(
    slots: list[RequirementSlot],
    pref: UserPreference,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Random conflict-aware greedy baseline (picks uniformly among currently
    conflict-free candidates per slot; falls back to uniform random on dead-end)."""
    t0 = time.perf_counter()
    active_slots = [s for s in slots if s.candidates]
    ordered = sorted(active_slots, key=lambda s: len(s.candidates))

    selected: list[SectionCombo] = []
    occ = np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)
    used_codes: set[str] = set()

    for slot in ordered:
        valid = [
            c
            for c in slot.candidates
            if c.course_code not in used_codes and not np.any((occ + c.grid) > 1.5)
        ]
        pool = valid if valid else slot.candidates
        choice = pool[int(rng.integers(0, len(pool)))]
        selected.append(choice)
        occ = occ + choice.grid
        used_codes.add(choice.course_code)

    eval_res = evaluate_schedule(selected, pref)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {"selected": selected, "eval": eval_res, "time_ms": dt_ms}


def _extract_problem_pair(item: Any) -> tuple[list[RequirementSlot], UserPreference]:
    if isinstance(item, dict):
        return item["slots"], item["pref"]
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        return item[0], item[1]
    if hasattr(item, "slots") and hasattr(item, "pref"):
        return item.slots, item.pref
    raise TypeError(f"Unsupported synthetic problem format: {type(item)}")


def _run_external_solver(
    solver: ExternalCSPSolver,
    slots: list[RequirementSlot],
    pref: UserPreference,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = solver.solve(slots, pref)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    selected = list(res.get("selected", []))
    eval_res = res.get("eval") or evaluate_schedule(selected, pref)
    return {
        "selected": selected,
        "eval": eval_res,
        "time_ms": float(res.get("time_ms", dt_ms)),
    }


def _aggregate_method_metrics(
    records: list[dict[str, Any]],
    oracle_scores: list[float],
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}
    feas_flags = [bool(r["eval"].get("feasible", False)) for r in records]
    pref_sats = [float(r["eval"].get("preference_satisfaction", 0.0)) for r in records]
    pref_sats_feas = [
        float(r["eval"].get("preference_satisfaction", 0.0))
        for r, f in zip(records, feas_flags)
        if f
    ]
    scores = [float(r["eval"].get("total_score", 0.0)) for r in records]
    gaps = [float(r["eval"].get("total_gap_hours", 0.0)) for r in records]
    latencies = [float(r["time_ms"]) for r in records]

    score_gaps: list[float] = []
    exact_matches = 0
    for sc, ex_sc, f in zip(scores, oracle_scores, feas_flags):
        if f:
            diff = max(0.0, ex_sc - sc)
            score_gaps.append(diff)
            if diff <= 1e-3 or (abs(ex_sc) > 1e-6 and sc >= ex_sc - 0.005 * abs(ex_sc)):
                exact_matches += 1

    days_off_req = [r for r in records if r.get("min_days_off", 0) > 0]
    if days_off_req:
        days_off_met_pct = (
            100.0
            * sum(
                1
                for r in days_off_req
                if r["eval"].get("feasible") and r["eval"].get("min_days_off_met")
            )
            / len(days_off_req)
        )
    else:
        days_off_met_pct = 100.0

    return {
        "n": n,
        "feasibility_rate_pct": round(100.0 * sum(feas_flags) / n, 2),
        "avg_pref_satisfaction": round(float(np.mean(pref_sats)), 2),
        "avg_pref_satisfaction_feasible": round(
            float(np.mean(pref_sats_feas)) if pref_sats_feas else 0.0, 2
        ),
        "avg_total_score": round(float(np.mean(scores)), 4),
        "mean_score_gap_vs_oracle": round(
            float(np.mean(score_gaps)) if score_gaps else float("nan"), 4
        ),
        "exact_match_rate_pct": round(100.0 * exact_matches / n, 2),
        "min_days_off_rate_pct": round(days_off_met_pct, 2),
        "avg_gap_hours": round(float(np.mean(gaps)), 3),
        "avg_latency_ms": round(float(np.mean(latencies)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
    }


def _evaluate_split(
    split_name: str,
    problems: list[tuple[list[RequirementSlot], UserPreference]],
    model: Any,
    device: torch.device,
    seed: int = 123,
    teammate_solver: ExternalCSPSolver | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    methods = [
        "training_oracle_ref",
        "attention_raw_greedy",
        "attention_masked_greedy",
        "attention_masked_beam3",
        "random_greedy",
    ]
    if teammate_solver is not None:
        methods.append("teammate_csp")

    records: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
    oracle_scores: list[float] = []

    if problems:
        w_slots, w_pref = problems[0]
        _ = predict_schedule(
            model, w_slots, w_pref, mode="greedy", mask_hard_conflicts=True, device=device
        )

    for slots, pref in problems:
        # 1. Offline Training Oracle (Exact Reference Upper Bound)
        res_ex = solve_exact(slots, pref, time_limit_s=2.0)
        res_ex["min_days_off"] = pref.min_days_off
        records["training_oracle_ref"].append(res_ex)
        oracle_scores.append(float(res_ex["eval"].get("total_score", 0.0)))

        # 2. Attention-NN Raw (Unmasked Greedy)
        res_raw = predict_schedule(
            model, slots, pref, mode="greedy", mask_hard_conflicts=False, device=device
        )
        res_raw["min_days_off"] = pref.min_days_off
        records["attention_raw_greedy"].append(res_raw)

        # 3. Attention-NN Conflict-Masked Greedy
        res_mg = predict_schedule(
            model, slots, pref, mode="greedy", mask_hard_conflicts=True, device=device
        )
        res_mg["min_days_off"] = pref.min_days_off
        records["attention_masked_greedy"].append(res_mg)

        # 4. Attention-NN Conflict-Masked Beam-3
        res_mb = predict_schedule(
            model,
            slots,
            pref,
            mode="beam",
            beam_width=3,
            mask_hard_conflicts=True,
            device=device,
        )
        res_mb["min_days_off"] = pref.min_days_off
        records["attention_masked_beam3"].append(res_mb)

        # 5. Random Conflict-Aware Greedy Baseline
        res_rnd = _run_random_baseline(slots, pref, rng)
        res_rnd["min_days_off"] = pref.min_days_off
        records["random_greedy"].append(res_rnd)

        # 6. Optional Teammate CSP / Lagrangian Solver
        if teammate_solver is not None:
            res_tm = _run_external_solver(teammate_solver, slots, pref)
            res_tm["min_days_off"] = pref.min_days_off
            records["teammate_csp"].append(res_tm)

    summary = {
        m: _aggregate_method_metrics(records[m], oracle_scores) for m in methods
    }
    return {
        "split_name": split_name,
        "num_problems": len(problems),
        "methods": summary,
    }


def _verify_crn_invariance(
    problems: list[tuple[list[RequirementSlot], UserPreference]],
    model: Any,
    device: torch.device,
    num_checks: int = 15,
) -> dict[str, Any]:
    """Verify strict CRN invariance: randomizing CRNs and combo_ids yields
    0.0 logit difference and 100% identical schedules."""
    checked = min(num_checks, len(problems))
    identical = 0
    max_score_diff = 0.0
    max_abs_logit_diff = 0.0

    for idx, (slots, pref) in enumerate(problems[:checked]):
        shuf_slots = shuffle_problem_crns(slots, seed=5000 + idx, shuffle_order=False)
        attn_orig = extract_attention_weights(model, slots, pref, device=device)
        attn_shuf = extract_attention_weights(model, shuf_slots, pref, device=device)
        logit_diff = float(np.max(np.abs(attn_orig["logits"] - attn_shuf["logits"])))
        max_abs_logit_diff = max(max_abs_logit_diff, logit_diff)

        res_orig = predict_schedule(
            model, slots, pref, mode="greedy", mask_hard_conflicts=True, device=device
        )
        res_shuf = predict_schedule(
            model, shuf_slots, pref, mode="greedy", mask_hard_conflicts=True, device=device
        )
        s1 = float(res_orig["eval"]["total_score"])
        s2 = float(res_shuf["eval"]["total_score"])
        diff = abs(s1 - s2)
        max_score_diff = max(max_score_diff, diff)
        sig1 = sorted((c.course_code, tuple(c.sections)) for c in res_orig["selected"])
        sig2 = sorted((c.course_code, tuple(c.sections)) for c in res_shuf["selected"])
        if diff < 1e-4 and logit_diff < 1e-5 and sig1 == sig2:
            identical += 1

    return {
        "checked": checked,
        "exact_invariance_rate_pct": round(100.0 * identical / max(1, checked), 2),
        "max_abs_logit_diff": round(max_abs_logit_diff, 8),
        "max_score_diff": round(max_score_diff, 6),
    }


def _evaluate_student_profiles(
    catalog: dict[str, dict],
    model: Any,
    device: torch.device,
    teammate_solver: ExternalCSPSolver | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all 4 anonymized CityU profiles with structured Skill -> MCP preferences."""
    profiles = load_profiles(str(DEFAULT_PROFILES_PATH))
    profile_results: list[dict[str, Any]] = []
    case_study_payload: dict[str, Any] = {}
    rng = np.random.default_rng(2026)

    for prof in profiles:
        slots = build_problem_slots(prof, catalog, max_combos_per_course=8)
        sc = PROFILE_SCENARIOS.get(
            prof.profile_id,
            {
                "description": "Lessons after 10:30, >=1 day off, dense",
                "time_rules": [{"type": "after_time", "time": "10:30", "days": [0, 1, 2, 3, 4, 5], "penalty": -1.0, "bonus": 0.4}],
                "w_time_grid": 1.2,
                "w_dense_gaps": 1.0,
                "w_fewer_days": 1.0,
                "w_course_pref": 0.5,
                "min_days_off": 1,
                "course_prefs": {},
                "feedback_description": "No evenings after 18:00",
                "feedback_extra_rules": [{"type": "before_time", "time": "18:00", "days": [0, 1, 2, 3, 4, 5], "penalty": -1.0, "bonus": 0.3}],
            },
        )

        pref = UserPreference(
            time_grid=make_time_grid(sc["time_rules"]),
            w_time_grid=sc["w_time_grid"],
            w_dense_gaps=sc["w_dense_gaps"],
            w_fewer_days=sc["w_fewer_days"],
            w_course_pref=sc["w_course_pref"],
            min_days_off=sc["min_days_off"],
            course_prefs=sc["course_prefs"],
            raw_prompt=sc["description"],
        )

        res_ex = solve_exact(slots, pref, time_limit_s=2.0)
        res_raw = predict_schedule(model, slots, pref, mode="greedy", mask_hard_conflicts=False, device=device)
        res_mg = predict_schedule(model, slots, pref, mode="greedy", mask_hard_conflicts=True, device=device)
        res_mb = predict_schedule(
            model, slots, pref, mode="beam", beam_width=3, mask_hard_conflicts=True, device=device
        )
        res_rnd = _run_random_baseline(slots, pref, rng)

        # Follow-up feedback refinement (multi-turn Skill workflow)
        fb_rules = list(sc["time_rules"]) + list(sc.get("feedback_extra_rules", []))
        fb_cp = dict(sc.get("feedback_course_prefs", sc["course_prefs"]))
        pref_fb = UserPreference(
            time_grid=make_time_grid(fb_rules),
            w_time_grid=sc["w_time_grid"],
            w_dense_gaps=sc["w_dense_gaps"],
            w_fewer_days=sc["w_fewer_days"],
            w_course_pref=sc["w_course_pref"],
            min_days_off=sc["min_days_off"],
            course_prefs=fb_cp,
            raw_prompt=f"{sc['description']} | {sc['feedback_description']}",
        )
        res_mb_fb = predict_schedule(
            model, slots, pref_fb, mode="beam", beam_width=3, mask_hard_conflicts=True, device=device
        )

        # Verify live MCP tool round-trip (`schedule_with_attention` + `evaluate_crns`)
        mcp_out = schedule_with_attention(
            profile_id=prof.profile_id,
            time_rules=sc["time_rules"],
            w_time_grid=sc["w_time_grid"],
            w_dense_gaps=sc["w_dense_gaps"],
            w_fewer_days=sc["w_fewer_days"],
            w_course_pref=sc["w_course_pref"],
            min_days_off=sc["min_days_off"],
            course_prefs=sc["course_prefs"],
            mode="beam",
            beam_width=3,
        )
        crn_check = evaluate_crns(
            crns=mcp_out.get("selected_crns", []),
            time_rules=sc["time_rules"],
            w_time_grid=sc["w_time_grid"],
            w_dense_gaps=sc["w_dense_gaps"],
            w_fewer_days=sc["w_fewer_days"],
            w_course_pref=sc["w_course_pref"],
            min_days_off=sc["min_days_off"],
            course_prefs=sc["course_prefs"],
        )

        def _compact(res: dict[str, Any]) -> dict[str, Any]:
            ev = res["eval"]
            return {
                "feasible": bool(ev.get("feasible", False)),
                "pref_satisfaction": round(float(ev.get("preference_satisfaction", 0.0)), 2),
                "total_score": round(float(ev.get("total_score", 0.0)), 4),
                "free_weekdays": int(ev.get("free_weekdays", 0)),
                "min_days_off_met": bool(ev.get("min_days_off_met", True)),
                "total_gap_hours": round(float(ev.get("total_gap_hours", 0.0)), 2),
                "total_credits": float(ev.get("total_credits", 0.0)),
                "courses": [
                    f"{c.course_code} ({'+'.join(c.sections)})" for c in res["selected"]
                ],
                "time_ms": round(float(res.get("time_ms", 0.0)), 3),
            }

        methods_dict: dict[str, Any] = {
            "training_oracle_ref": _compact(res_ex),
            "attention_raw_greedy": _compact(res_raw),
            "attention_masked_greedy": _compact(res_mg),
            "attention_masked_beam3": _compact(res_mb),
            "random_greedy": _compact(res_rnd),
        }
        if teammate_solver is not None:
            methods_dict["teammate_csp"] = _compact(
                _run_external_solver(teammate_solver, slots, pref)
            )

        entry = {
            "profile_id": prof.profile_id,
            "label": prof.label,
            "num_slots": len(slots),
            "total_candidates": sum(len(s.candidates) for s in slots),
            "scenario": sc["description"],
            "feedback": sc["feedback_description"],
            "methods": methods_dict,
            "after_feedback_beam3": _compact(res_mb_fb),
            "mcp_tool_ok": bool(mcp_out.get("ok") and crn_check.get("eval", {}).get("feasible")),
        }
        profile_results.append(entry)

        if prof.profile_id == "cs_year4_real_anon" or not case_study_payload:
            case_study_payload = {
                "profile_id": prof.profile_id,
                "label": prof.label,
                "prompt": sc["description"],
                "pref": pref,
                "slots": slots,
                "selected": res_mb["selected"],
                "eval": res_mb["eval"],
            }

    return profile_results, case_study_payload


def _plot_benchmark_comparison(
    in_dist: dict[str, Any],
    unseen: dict[str, Any],
    out_path: Path,
    teammate_name: str | None = None,
) -> None:
    """Create `results/fig_benchmark_comparison.png`: 3-panel grouped bar chart."""
    method_order = [
        ("training_oracle_ref", "Training Oracle\n(Exact Ref)"),
        ("attention_masked_beam3", "Attn-NN\n(Beam-3)"),
        ("attention_masked_greedy", "Attn-NN\n(Masked)"),
        ("attention_raw_greedy", "Attn-NN\n(Raw)"),
        ("random_greedy", "Random\nGreedy"),
    ]
    if teammate_name and "teammate_csp" in in_dist["methods"]:
        method_order.insert(1, ("teammate_csp", f"{teammate_name}\n(CSP)"))

    labels = [lbl for _, lbl in method_order]
    x = np.arange(len(labels))
    width = 0.37

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=300)
    c_in = "#2B5B84"
    c_un = "#E07A5F"

    # Panel A: Feasibility Rate (%)
    ax = axes[0]
    y_in = [in_dist["methods"][k]["feasibility_rate_pct"] for k, _ in method_order]
    y_un = [unseen["methods"][k]["feasibility_rate_pct"] for k, _ in method_order]
    b1 = ax.bar(x - width / 2, y_in, width, label=f"In-Distribution (N={in_dist['num_problems']})", color=c_in, edgecolor="white")
    b2 = ax.bar(x + width / 2, y_un, width, label=f"Zero-Shot Unseen + Shuffled CRNs (N={unseen['num_problems']})", color=c_un, edgecolor="white")
    ax.set_title("A. Hard-Constraint Feasibility Rate (%)", fontsize=11, fontweight="bold", pad=10)
    ax.set_ylabel("Feasibility Rate (%)")
    ax.set_ylim(0, 116)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8)

    # Panel B: Preference Satisfaction (%)
    ax = axes[1]
    y_in = [in_dist["methods"][k]["avg_pref_satisfaction"] for k, _ in method_order]
    y_un = [unseen["methods"][k]["avg_pref_satisfaction"] for k, _ in method_order]
    b1 = ax.bar(x - width / 2, y_in, width, color=c_in, edgecolor="white")
    b2 = ax.bar(x + width / 2, y_un, width, color=c_un, edgecolor="white")
    ax.set_title("B. Mean Preference Satisfaction (%)", fontsize=11, fontweight="bold", pad=10)
    ax.set_ylabel("Preference Satisfaction (%)")
    ax.set_ylim(0, 116)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8)

    # Panel C: Latency (ms, log scale)
    ax = axes[2]
    y_in = [max(0.01, in_dist["methods"][k]["avg_latency_ms"]) for k, _ in method_order]
    y_un = [max(0.01, unseen["methods"][k]["avg_latency_ms"]) for k, _ in method_order]
    b1 = ax.bar(x - width / 2, y_in, width, color=c_in, edgecolor="white")
    b2 = ax.bar(x + width / 2, y_un, width, color=c_un, edgecolor="white")
    ax.set_yscale("log")
    ax.set_title("C. Mean Inference Latency (ms, log scale)", fontsize=11, fontweight="bold", pad=10)
    ax.set_ylabel("Latency (ms)")
    ax.set_ylim(0.05, max(max(y_in), max(y_un)) * 4.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        "CityU Course Scheduling Benchmark: In-Distribution vs. Zero-Shot Unseen Courses & Shuffled CRNs",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def _plot_timetable_heatmap(
    case_study: dict[str, Any],
    out_path: Path,
) -> None:
    """Create `results/fig_timetable_heatmap.png`: side-by-side 6×28 User Preference
    Mask vs. Selected Schedule Occupancy Grid for the real CityU Year-4 case study."""
    pref: UserPreference = case_study["pref"]
    selected: list[SectionCombo] = case_study["selected"]
    eval_res: dict[str, Any] = case_study["eval"]

    pref_mat = pref.time_grid.T  # (28, 6)
    fig, axes = plt.subplots(
        1, 2, figsize=(15.8, 7.2), dpi=300, sharey=True, gridspec_kw={"wspace": 0.24}
    )

    # Panel A: User Preference Mask
    ax0 = axes[0]
    im = ax0.imshow(pref_mat, aspect="auto", cmap="RdYlGn", vmin=-1.0, vmax=1.0, interpolation="nearest")
    ax0.set_title("A. User Time-Preference Mask (6 × 28)", fontsize=11.5, fontweight="bold", pad=10)
    ax0.set_xticks(range(NUM_DAYS))
    ax0.set_xticklabels(DAY_LABELS, fontsize=10, fontweight="bold")
    ytick_idx = list(range(0, NUM_SLOTS, 2))
    ax0.set_yticks(ytick_idx)
    ax0.set_yticklabels([_slot_time_label(i) for i in ytick_idx], fontsize=9)
    ax0.set_ylabel("Time of Day (30-min slots, 09:00–23:00)", fontsize=10)

    idx_1230 = (12 * 60 + 30 - SLOT_START_MIN) / SLOT_STEP_MIN
    ax0.axhline(idx_1230 - 0.5, color="#1D3557", linestyle="--", linewidth=1.8)
    ax0.text(
        5.42,
        idx_1230 - 0.75,
        "12:30 boundary",
        ha="right",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#1D3557",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor="#1D3557"),
    )

    cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
    cbar.set_label("Preference Weight (-1 = Avoid, +1 = Prefer)", fontsize=9)
    ax0.set_xticks(np.arange(-0.5, NUM_DAYS, 1), minor=True)
    ax0.set_yticks(np.arange(-0.5, NUM_SLOTS, 1), minor=True)
    ax0.grid(which="minor", color="white", linestyle="-", linewidth=0.5, alpha=0.6)
    ax0.tick_params(which="minor", length=0)

    # Panel B: Selected Schedule Occupancy
    ax1 = axes[1]
    ax1.imshow(pref_mat, aspect="auto", cmap="RdYlGn", vmin=-1.0, vmax=1.0, alpha=0.22, interpolation="nearest")
    ax1.axhline(idx_1230 - 0.5, color="#1D3557", linestyle="--", linewidth=1.4, alpha=0.7)

    course_palette = ["#1D4E89", "#00B2CA", "#F79256", "#7DCFB6", "#6B4C9A", "#C73E1D"]
    occ_total = np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)

    for c_idx, combo in enumerate(selected):
        color = course_palette[c_idx % len(course_palette)]
        occ_total += combo.grid
        for d in range(NUM_DAYS):
            active = np.where(combo.grid[d] > 0.5)[0]
            if len(active) == 0:
                continue
            runs = np.split(active, np.where(np.diff(active) > 1)[0] + 1)
            for run in runs:
                y0 = run[0] - 0.48
                height = len(run) - 0.04
                rect = mpatches.FancyBboxPatch(
                    (d - 0.45, y0),
                    0.90,
                    height,
                    boxstyle="round,pad=0.02,rounding_size=0.12",
                    facecolor=color,
                    edgecolor="white",
                    linewidth=1.5,
                    alpha=0.94,
                )
                ax1.add_patch(rect)
                mid_y = float(run[0] + run[-1]) / 2.0
                sec_lbl = "+".join(combo.sections)
                time_lbl = f"{_slot_time_label(int(run[0]))}–{_slot_time_label(int(run[-1]) + 1)}"
                ax1.text(
                    d,
                    mid_y,
                    f"{combo.course_code}\n{sec_lbl}\n{time_lbl}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7.8,
                    fontweight="bold",
                )

    for d in range(5):
        if np.sum(occ_total[d]) == 0:
            ax1.text(
                d,
                1.2,
                "DAY\nOFF",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#2A9D8F",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#E9F7F5", edgecolor="#2A9D8F", linewidth=1.2),
            )

    ax1.set_xlim(-0.5, NUM_DAYS - 0.5)
    ax1.set_ylim(NUM_SLOTS - 0.5, -0.5)
    ax1.set_xticks(range(NUM_DAYS))
    ax1.set_xticklabels(DAY_LABELS, fontsize=10, fontweight="bold")
    ax1.set_xticks(np.arange(-0.5, NUM_DAYS, 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, NUM_SLOTS, 1), minor=True)
    ax1.grid(which="minor", color="#CCCCCC", linestyle="-", linewidth=0.5, alpha=0.5)
    ax1.tick_params(which="minor", length=0)

    sat = float(eval_res.get("preference_satisfaction", 0.0))
    free_d = int(eval_res.get("free_weekdays", 0))
    gaps = float(eval_res.get("total_gap_hours", 0.0))
    ax1.set_title(
        f"B. Attention-NN Selected Schedule (Sat={sat:.1f}%, Free Weekdays={free_d}, Gaps={gaps:.1f}h)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )

    fig.suptitle(
        f"Real CityU Case Study ({case_study['profile_id']}): \"{case_study['prompt']}\"",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.90, wspace=0.24)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def _pick_conflict_rich_problem(
    problems: list[tuple[list[RequirementSlot], UserPreference]],
    max_tokens: int = 24,
) -> tuple[list[RequirementSlot], UserPreference]:
    best = problems[0]
    best_score = -1.0
    for slots, pref in problems:
        cands = [(i, c) for i, s in enumerate(slots) for c in s.candidates]
        S = len(cands)
        if not (8 <= S <= max_tokens):
            continue
        cross_conflicts = 0
        for a in range(S):
            for b in range(a + 1, S):
                if cands[a][0] != cands[b][0] and np.any((cands[a][1].grid + cands[b][1].grid) > 1.5):
                    cross_conflicts += 1
        if cross_conflicts > 0:
            score = cross_conflicts - 0.15 * abs(S - 16)
            if score > best_score:
                best_score = score
                best = (slots, pref)
    return best


def _plot_attention_weights(
    problems: list[tuple[list[RequirementSlot], UserPreference]],
    model: Any,
    device: torch.device,
    out_path: Path,
) -> dict[str, Any]:
    """Create `results/fig_attention_weights.png`: Conflict-aware self-attention heatmap."""
    slots, pref = _pick_conflict_rich_problem(problems)
    out = extract_attention_weights(
        model, slots, pref, picked_token_indices=[], active_step_idx=0, device=device
    )
    attn_arr = np.asarray(out["attention_weights"], dtype=np.float32)  # (L, H, S, S)
    pair_feats = np.asarray(out["pair_feats"], dtype=np.float32)
    token_labels = list(out["token_labels"])
    slot_slices = list(out["slot_slices"])

    attn_mat = attn_arr[-1].mean(axis=0) if attn_arr.ndim == 4 else attn_arr.mean(axis=0)
    S = len(token_labels)
    slot_ids = [0] * S
    for s_idx, (st, en) in enumerate(slot_slices):
        for tok in range(st, en):
            slot_ids[tok] = s_idx

    overlap_mat = pair_feats[:, :, 0] > 0.5
    same_slot_mat = pair_feats[:, :, 1] > 0.5
    diag_mat = np.eye(S, dtype=bool)
    conflict_mat = overlap_mat & (~same_slot_mat) & (~diag_mat)
    same_slot_off = same_slot_mat & (~diag_mat)
    non_conflict_cross = (~conflict_mat) & (~same_slot_mat) & (~diag_mat)

    mean_conf = float(attn_mat[conflict_mat].mean()) if np.any(conflict_mat) else 0.0
    mean_nonconf = float(attn_mat[non_conflict_cross].mean()) if np.any(non_conflict_cross) else 0.0
    mean_same_slot = float(attn_mat[same_slot_off].mean()) if np.any(same_slot_off) else 0.0

    labels = [f"S{slot_ids[i] + 1}: {token_labels[i]}" for i in range(S)]

    fig, (ax, ax_bar) = plt.subplots(
        1, 2, figsize=(14.5, 8.2), dpi=300, gridspec_kw={"width_ratios": [3.4, 1.15]}
    )

    im = ax.imshow(attn_mat, cmap="viridis", aspect="equal", interpolation="nearest")
    ax.set_xticks(range(S))
    ax.set_yticks(range(S))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Key Candidate Section (Attended To)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Query Candidate Section", fontsize=10, fontweight="bold")
    ax.set_title(
        "A. Conflict-Aware Self-Attention Weights (Red Borders = Cross-Slot Time Conflict)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    for i in range(1, S):
        if slot_ids[i] != slot_ids[i - 1]:
            ax.axhline(i - 0.5, color="white", linewidth=1.6, linestyle="-")
            ax.axvline(i - 0.5, color="white", linewidth=1.6, linestyle="-")

    for i in range(S):
        for j in range(S):
            if conflict_mat[i, j]:
                rect = mpatches.Rectangle(
                    (j - 0.48, i - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor="#FF4D4D",
                    linewidth=1.5,
                )
                ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.025)
    cbar.set_label("Mean Attention Weight (across heads)", fontsize=9)

    cats = ["Cross-Slot\nTime Conflict", "Same-Slot\nCompetitors", "Cross-Slot\nCompatible"]
    vals = [mean_conf, mean_same_slot, mean_nonconf]
    colors = ["#E63946", "#457B9D", "#2A9D8F"]
    bars = ax_bar.bar(cats, vals, color=colors, width=0.58, edgecolor="white")
    ax_bar.set_title("B. Mean Attention by Pair Type", fontsize=10.5, fontweight="bold", pad=10)
    ax_bar.set_ylabel("Mean Attention Weight")
    ax_bar.set_ylim(0, max(vals + [0.05]) * 1.28)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.tick_params(axis="x", labelsize=8.5)
    for bar in bars:
        h = bar.get_height()
        ax_bar.annotate(
            f"{h:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        "Learned Conflict Awareness in CRN-Agnostic AttentionScheduler",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)

    return {
        "num_tokens": S,
        "num_conflict_pairs": int(conflict_mat.sum() // 2),
        "mean_attn_conflict": round(mean_conf, 5),
        "mean_attn_same_slot": round(mean_same_slot, 5),
        "mean_attn_compatible": round(mean_nonconf, 5),
    }


def _render_markdown_summary(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# CityU Attention-NN Course Scheduling Benchmark Summary")
    lines.append("")
    lines.append(f"- **Device:** `{summary['environment']['device']}`")
    lines.append(f"- **Checkpoint:** `{summary['environment']['checkpoint_path']}`")
    lines.append(
        "- **Runtime Architecture:** Standalone PyTorch `AttentionScheduler` served via FastMCP (`cityu-timetable-attention`) + Antigravity Agent Skill (zero external LLM API keys; offline training oracle never called at runtime)."
    )
    tm_spec = summary["environment"].get("teammate_csp_module")
    if tm_spec:
        lines.append(f"- **Teammate CSP Solver Plugged In:** `{tm_spec}` (`{summary['environment'].get('teammate_csp_name')}`)")
    else:
        lines.append(
            "- **Teammate CSP Adapter Hook:** Available via `--teammate-csp-module <pkg.mod:Solver>` (`ExternalCSPSolver` protocol in `src/dataset.py`)."
        )
    inv = summary["crn_invariance_check"]
    lines.append(
        f"- **Zero-Shot CRN-Invariance Check ({inv['checked']} unseen problems with randomized CRNs):** "
        f"`{inv['exact_invariance_rate_pct']:.1f}%` identical schedules "
        f"(`max_abs_logit_diff = {inv['max_abs_logit_diff']}`, `max_score_diff = {inv['max_score_diff']}`)"
    )
    lines.append("")

    method_names = {
        "training_oracle_ref": "Training Oracle (Exact Ref)",
        "attention_raw_greedy": "Attention-NN (Raw Unmasked Greedy)",
        "attention_masked_greedy": "Attention-NN (Conflict-Masked Greedy)",
        "attention_masked_beam3": "Attention-NN (Conflict-Masked Beam-3)",
        "random_greedy": "Random Greedy Baseline",
    }
    if tm_spec:
        method_names["teammate_csp"] = f"Teammate CSP ({summary['environment'].get('teammate_csp_name', 'External')})"

    for key, title in [
        ("in_distribution", "1. In-Distribution Synthetic Test Split"),
        ("unseen_courses_shuffled_crns", "2. Zero-Shot Unseen-Courses + Shuffled-CRNs Test Split"),
    ]:
        sp = summary[key]
        lines.append(f"## {title} (N={sp['num_problems']})")
        lines.append("")
        lines.append(
            "| Method | Feasibility (%) | Avg Pref Sat (%) | Exact Match (%) | Min Days-Off Met (%) | Avg Gaps (h) | Avg Latency (ms) | P95 Latency (ms) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for mk, label in method_names.items():
            m = sp["methods"].get(mk, {})
            if not m:
                continue
            lines.append(
                f"| {label} | {m['feasibility_rate_pct']:.1f}% | {m['avg_pref_satisfaction']:.2f}% | "
                f"{m['exact_match_rate_pct']:.1f}% | {m['min_days_off_rate_pct']:.1f}% | "
                f"{m['avg_gap_hours']:.2f} | {m['avg_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} |"
            )
        lines.append("")

    lines.append("## 3. Realistic CityU Student Profiles (Structured Skill Preferences -> Attention-NN)")
    lines.append("")
    lines.append(
        "| Profile | Slots | Training Oracle Ref (%) | Attn Raw Feas / Sat | Attn Masked Greedy Feas / Sat | Attn Masked Beam-3 Feas / Sat | Beam-3 Free Days | Beam-3 Latency (ms) | After Feedback Sat (%) | MCP Tool Verified |"
    )
    lines.append("|---|---:|---:|---|---|---|---|---:|---:|---|")
    for pr in summary["student_profiles"]:
        ms = pr["methods"]
        ex = ms["training_oracle_ref"]
        raw = ms["attention_raw_greedy"]
        mg = ms["attention_masked_greedy"]
        mb = ms["attention_masked_beam3"]
        fb = pr["after_feedback_beam3"]
        lines.append(
            f"| `{pr['profile_id']}` | {pr['num_slots']} | {ex['pref_satisfaction']:.1f}% | "
            f"{'Yes' if raw['feasible'] else 'No'} / {raw['pref_satisfaction']:.1f}% | "
            f"{'Yes' if mg['feasible'] else 'No'} / {mg['pref_satisfaction']:.1f}% | "
            f"{'Yes' if mb['feasible'] else 'No'} / {mb['pref_satisfaction']:.1f}% | "
            f"{mb['free_weekdays']} | {mb['time_ms']:.2f} | {fb['pref_satisfaction']:.1f}% | "
            f"{'Yes' if pr['mcp_tool_ok'] else 'No'} |"
        )
    lines.append("")

    attn_stats = summary.get("attention_figure_stats", {})
    if attn_stats:
        lines.append("## 4. Conflict-Aware Attention Analysis")
        lines.append("")
        lines.append(
            f"- Analyzed problem with `{attn_stats['num_tokens']}` candidate sections and `{attn_stats['num_conflict_pairs']}` cross-slot time-conflict pairs."
        )
        lines.append(
            f"- Mean head-averaged attention weight: **Conflicting pairs = `{attn_stats['mean_attn_conflict']:.5f}`**, "
            f"**Same-slot competitors = `{attn_stats['mean_attn_same_slot']:.5f}`**, "
            f"**Compatible cross-slot pairs = `{attn_stats['mean_attn_compatible']:.5f}`**."
        )
        lines.append("")

    lines.append("## 5. Generated Artifacts")
    lines.append("")
    for path in summary["artifacts"]:
        lines.append(f"- `{path}`")
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    num_in_dist: int = 200,
    num_unseen: int = 200,
    checkpoint_path: str | Path | None = None,
    results_dir: str | Path | None = None,
    teammate_csp_module: str | None = None,
) -> dict[str, Any]:
    """Run full benchmark suite and write JSON, Markdown, and 3 PNG figures."""
    ckpt = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT_PATH
    out_dir = Path(results_dir) if results_dir else DEFAULT_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teammate_solver: ExternalCSPSolver | None = None
    if teammate_csp_module:
        print(f"[benchmark] Loading teammate CSP solver from '{teammate_csp_module}'...")
        teammate_solver = load_external_csp_solver(teammate_csp_module)

    print(f"[benchmark] Loading catalog & trained model ({ckpt}) on {device}...")
    catalog = load_catalog(str(DEFAULT_CATALOG_PATH))
    model = load_trained_model(ckpt, device=device)

    print(f"[benchmark] Loading standard held-out splits (in_dist={num_in_dist}, unseen={num_unseen})...")
    splits = get_standard_splits(
        catalog=catalog,
        train_size=0,
        val_size=0,
        test_indist_size=num_in_dist,
        test_unseen_size=num_unseen,
        seed=42,
        max_combos_per_course=8,
    )
    in_dist_pool = list(splits["train_pool"])
    unseen_pool = list(splits["unseen_pool"])
    print(
        f"[benchmark] Course pools: in_dist={len(in_dist_pool)}, unseen={len(unseen_pool)} "
        f"(overlap={len(set(in_dist_pool) & set(unseen_pool))})"
    )

    in_dist_problems = [_extract_problem_pair(x) for x in splits["test_indist"]]
    unseen_problems = [_extract_problem_pair(x) for x in splits["test_unseen"]]

    print("[benchmark] Evaluating Suite 1: In-Distribution Test Split...")
    res_in_dist = _evaluate_split(
        "in_distribution", in_dist_problems, model, device, seed=101, teammate_solver=teammate_solver
    )

    print("[benchmark] Evaluating Suite 2: Zero-Shot Unseen-Courses + Shuffled-CRNs Split...")
    res_unseen = _evaluate_split(
        "unseen_courses_shuffled_crns", unseen_problems, model, device, seed=202, teammate_solver=teammate_solver
    )

    print("[benchmark] Verifying strict CRN invariance on unseen problems...")
    crn_inv = _verify_crn_invariance(unseen_problems, model, device, num_checks=15)

    print("[benchmark] Evaluating Suite 3: All 4 Realistic CityU Student Profiles...")
    profile_results, case_study = _evaluate_student_profiles(
        catalog, model, device, teammate_solver=teammate_solver
    )

    fig_comp_path = out_dir / "fig_benchmark_comparison.png"
    fig_tt_path = out_dir / "fig_timetable_heatmap.png"
    fig_attn_path = out_dir / "fig_attention_weights.png"

    print(f"[benchmark] Plotting {fig_comp_path}...")
    _plot_benchmark_comparison(
        res_in_dist,
        res_unseen,
        fig_comp_path,
        teammate_name=getattr(teammate_solver, "name", None) if teammate_solver else None,
    )

    print(f"[benchmark] Plotting {fig_tt_path}...")
    _plot_timetable_heatmap(case_study, fig_tt_path)

    print(f"[benchmark] Plotting {fig_attn_path}...")
    attn_stats = _plot_attention_weights(in_dist_problems + unseen_problems, model, device, fig_attn_path)

    json_path = out_dir / "benchmark_summary.json"
    md_path = out_dir / "benchmark_summary.md"

    rel_artifacts = [
        "results/benchmark_summary.json",
        "results/benchmark_summary.md",
        "results/fig_benchmark_comparison.png",
        "results/fig_timetable_heatmap.png",
        "results/fig_attention_weights.png",
    ]

    summary: dict[str, Any] = {
        "environment": {
            "device": str(device),
            "cuda_available": bool(torch.cuda.is_available()),
            "checkpoint_path": "checkpoints/attention_scheduler.pt",
            "in_dist_course_pool_size": len(in_dist_pool),
            "unseen_course_pool_size": len(unseen_pool),
            "pool_overlap": len(set(in_dist_pool) & set(unseen_pool)),
            "teammate_csp_module": teammate_csp_module,
            "teammate_csp_name": getattr(teammate_solver, "name", None) if teammate_solver else None,
        },
        "crn_invariance_check": crn_inv,
        "in_distribution": res_in_dist,
        "unseen_courses_shuffled_crns": res_unseen,
        "student_profiles": profile_results,
        "attention_figure_stats": attn_stats,
        "artifacts": rel_artifacts,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_text = _render_markdown_summary(summary)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(f"[benchmark] Done! Saved summary & figures to {out_dir}/")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark CityU Attention-NN Scheduler against offline training oracle and optional teammate CSP solver."
    )
    parser.add_argument("--num-in-dist", type=int, default=200, help="Number of in-distribution test problems.")
    parser.add_argument("--num-unseen", type=int, default=200, help="Number of zero-shot unseen+shuffled-CRN test problems.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained AttentionScheduler .pt checkpoint.")
    parser.add_argument("--results-dir", type=str, default=None, help="Directory to write benchmark artifacts.")
    parser.add_argument(
        "--teammate-csp-module",
        type=str,
        default=None,
        help="Optional teammate CSP solver spec (e.g. 'pkg.mod:SolverClass' or 'pkg.mod:solve_fn') using ExternalCSPSolver.",
    )
    args = parser.parse_args()
    run_benchmark(
        num_in_dist=args.num_in_dist,
        num_unseen=args.num_unseen,
        checkpoint_path=args.checkpoint,
        results_dir=args.results_dir,
        teammate_csp_module=args.teammate_csp_module,
    )


if __name__ == "__main__":
    main()

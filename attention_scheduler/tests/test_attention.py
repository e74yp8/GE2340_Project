"""Tests for AttentionScheduler CRN invariance, variable-length decoding, CWD-independent loading, and CSP adapter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.attention_model import (
    DEFAULT_CHECKPOINT_PATH,
    AttentionScheduler,
    extract_attention_weights,
    load_trained_model,
    predict_schedule,
)
from src.catalog import (
    SectionCombo,
    build_problem_slots,
    load_catalog,
    load_profiles,
)
from src.dataset import (
    CallableCSPSolverAdapter,
    ExternalCSPSolver,
    generate_synthetic_problems,
    get_standard_splits,
    precompute_catalog_combos,
    shuffle_problem_crns,
    solve_exact,
    split_course_pool,
)
from src.preferences import UserPreference, make_time_grid

PKG_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = PKG_ROOT / "checkpoints" / "train_metrics.json"


@pytest.fixture(scope="module")
def catalog() -> dict[str, dict]:
    return load_catalog()


@pytest.fixture(scope="module")
def precomputed(catalog: dict[str, dict]) -> dict[str, list[SectionCombo]]:
    return precompute_catalog_combos(catalog, max_combos_per_course=8)


@pytest.fixture(scope="module")
def trained_model() -> AttentionScheduler:
    assert DEFAULT_CHECKPOINT_PATH.exists(), f"Missing checkpoint: {DEFAULT_CHECKPOINT_PATH}"
    return load_trained_model(device="cpu")


def test_load_checkpoint_from_arbitrary_cwd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default and relative checkpoint loading must work from an arbitrary CWD like /tmp."""
    monkeypatch.chdir("/tmp")
    model_default = load_trained_model(device="cpu")
    model_rel = load_trained_model("checkpoints/attention_scheduler.pt", device="cpu")
    assert isinstance(model_default, AttentionScheduler)
    assert isinstance(model_rel, AttentionScheduler)

    # Confirm both loaded identical weights
    for p1, p2 in zip(model_default.parameters(), model_rel.parameters()):
        assert torch.equal(p1, p2)


def test_strict_crn_invariance_zero_logit_diff(
    trained_model: AttentionScheduler,
    catalog: dict[str, dict],
    precomputed: dict[str, list[SectionCombo]],
) -> None:
    """Shuffling/renaming every CRN and combo_id yields max_abs_logit_diff == 0.0 and identical picks."""
    probs = generate_synthetic_problems(
        catalog,
        num_problems=8,
        seed=777,
        min_slots=3,
        max_slots=6,
        precomputed_combos=precomputed,
        split_name="crn_inv",
    )
    max_diff = 0.0
    for idx, prob in enumerate(probs):
        shuf_slots = shuffle_problem_crns(prob.slots, seed=5000 + idx, shuffle_order=False)
        assert [c.crns for s in prob.slots for c in s.candidates] != [
            c.crns for s in shuf_slots for c in s.candidates
        ]

        pred_orig = predict_schedule(
            trained_model, prob.slots, prob.pref, mode="greedy", mask_hard_conflicts=False, device="cpu"
        )
        pred_shuf = predict_schedule(
            trained_model, shuf_slots, prob.pref, mode="greedy", mask_hard_conflicts=False, device="cpu"
        )
        assert pred_orig["selected_indices"] == pred_shuf["selected_indices"]
        for l_a, l_b in zip(pred_orig["step_logits"], pred_shuf["step_logits"]):
            diff = float(np.max(np.abs(l_a - l_b)))
            max_diff = max(max_diff, diff)

        ext_orig = extract_attention_weights(trained_model, prob.slots, prob.pref, device="cpu")
        ext_shuf = extract_attention_weights(trained_model, shuf_slots, prob.pref, device="cpu")
        max_diff = max(max_diff, float(np.max(np.abs(ext_orig["logits"] - ext_shuf["logits"]))))

    assert max_diff == 0.0, f"Expected exact 0.0 logit diff under CRN rename, got {max_diff}"


def test_variable_length_2_4_6_slots(
    trained_model: AttentionScheduler,
    catalog: dict[str, dict],
    precomputed: dict[str, list[SectionCombo]],
) -> None:
    """Same checkpoint runs cleanly on 2-slot, 4-slot, and 6-slot problems in greedy and beam modes."""
    for n_slots in (2, 4, 6):
        probs = generate_synthetic_problems(
            catalog,
            num_problems=3,
            seed=200 + n_slots,
            min_slots=n_slots,
            max_slots=n_slots,
            max_combos_per_course=8,
            precomputed_combos=precomputed,
            split_name=f"varlen_{n_slots}",
        )
        for prob in probs:
            assert len(prob.slots) == n_slots
            total_cands = sum(len(s.candidates) for s in prob.slots)
            for mode, mask in [("greedy", False), ("greedy", True), ("beam", True)]:
                out = predict_schedule(
                    trained_model,
                    prob.slots,
                    prob.pref,
                    mode=mode,
                    beam_width=3,
                    mask_hard_conflicts=mask,
                    device="cpu",
                )
                assert len(out["selected"]) == n_slots
                assert out["attention_weights"].shape[-2:] == (total_cands, total_cands)
                assert np.allclose(out["attention_weights"].sum(axis=-1), 1.0, atol=1e-4)


def test_external_csp_solver_protocol_and_training_oracle(catalog: dict[str, dict]) -> None:
    """ExternalCSPSolver adapter works cleanly and training oracle solves all 4 real profiles."""
    adapter = CallableCSPSolverAdapter(name="oracle_adapter", fn=solve_exact)
    assert isinstance(adapter, ExternalCSPSolver)

    profiles = load_profiles()
    pref = UserPreference(
        time_grid=make_time_grid([{"type": "after_time", "time": "12:30", "days": [0, 1, 2, 3, 4]}]),
        min_days_off=1,
        course_prefs={"CS4493": 0.9, "CS4296": 0.2},
    )
    for prof in profiles:
        slots = build_problem_slots(prof, catalog, max_combos_per_course=8)
        res = adapter.solve(slots, pref)
        assert res["eval"]["feasible"] is True
        assert len(res["selected"]) == len(slots)


def test_disjoint_pools_and_heldout_metrics(
    trained_model: AttentionScheduler,
    catalog: dict[str, dict],
) -> None:
    train_pool, unseen_pool = split_course_pool(catalog, unseen_ratio=0.2, seed=42)
    assert set(train_pool).isdisjoint(set(unseen_pool))
    assert METRICS_PATH.exists()
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["crn_invariance_check"]["strictly_invariant"] is True
    assert metrics["crn_invariance_check"]["max_abs_logit_diff"] == 0.0

    splits = get_standard_splits(
        catalog=catalog,
        train_size=0,
        val_size=0,
        test_indist_size=20,
        test_unseen_size=20,
        seed=42,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trained_model.to(device)
    try:
        for split_key in ("test_indist", "test_unseen"):
            probs = splits[split_key]
            feas = sum(
                1
                for p in probs
                if predict_schedule(
                    trained_model, p.slots, p.pref, mode="greedy", mask_hard_conflicts=False, device=device
                )["eval"]["feasible"]
            )
            assert (100.0 * feas / len(probs)) >= 85.0
    finally:
        trained_model.to("cpu")

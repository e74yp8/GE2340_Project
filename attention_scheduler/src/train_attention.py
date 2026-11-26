"""Training pipeline for the Conflict-Aware Slot-Level Attention Network.

Generates solved CityU scheduling instances from the disjoint training course pool,
trains `AttentionScheduler` via step-wise imitation learning + conflict-penalty loss
(plus an optional DAgger rollout refinement pass), evaluates on held-out in-distribution
AND zero-shot unseen-course / shuffled-CRN splits, verifies strict CRN invariance, and
saves:
- `checkpoints/attention_scheduler.pt`
- `checkpoints/train_metrics.json`
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.attention_model import (
    DEFAULT_CHECKPOINT_PATH,
    PACKAGE_ROOT,
    PAIR_FEAT_DIM,
    TOKEN_FEAT_DIM,
    AttentionScheduler,
    build_step_token_features,
    encode_problem,
    load_trained_model,
    predict_schedule,
)
from src.catalog import DEFAULT_CATALOG_PATH, load_catalog

DEFAULT_METRICS_PATH = PACKAGE_ROOT / "checkpoints" / "train_metrics.json"
from src.dataset import (
    SchedulingProblem,
    get_standard_splits,
    shuffle_problem_crns,
    solve_exact,
)


def _solve_worker(args: tuple[SchedulingProblem, float]) -> dict[str, Any]:
    prob, time_limit_s = args
    sol = solve_exact(prob.slots, prob.pref, time_limit_s=time_limit_s)
    return {
        "problem_id": prob.problem_id,
        "selected_indices": _match_selected_indices(prob, sol["selected"]),
        "eval": sol["eval"],
        "time_ms": sol["time_ms"],
        "nodes_visited": sol["nodes_visited"],
        "optimal": sol["optimal"],
    }


def _match_selected_indices(prob: SchedulingProblem, selected: list[Any]) -> list[int]:
    if not selected or len(selected) != len(prob.slots):
        return []
    indices: list[int] = []
    for slot, chosen in zip(prob.slots, selected):
        found = -1
        for idx, cand in enumerate(slot.candidates):
            if cand.combo_id == chosen.combo_id and cand.course_code == chosen.course_code:
                found = idx
                break
        if found < 0:
            # Fallback match by grid & course_code
            for idx, cand in enumerate(slot.candidates):
                if cand.course_code == chosen.course_code and np.array_equal(cand.grid, chosen.grid):
                    found = idx
                    break
        if found < 0:
            return []
        indices.append(found)
    return indices


def solve_problems_parallel(
    problems: list[SchedulingProblem],
    time_limit_s: float = 1.5,
    num_workers: int = 8,
) -> list[tuple[SchedulingProblem, dict[str, Any]]]:
    """Solve a list of SchedulingProblems in parallel using exact CSP solver."""
    if not problems:
        return []
    n_proc = min(max(1, num_workers), len(problems))
    tasks = [(p, time_limit_s) for p in problems]
    if n_proc == 1:
        results = [_solve_worker(t) for t in tasks]
    else:
        with mp.Pool(processes=n_proc) as pool:
            results = pool.map(_solve_worker, tasks, chunksize=8)

    solved: list[tuple[SchedulingProblem, dict[str, Any]]] = []
    for prob, res in zip(problems, results):
        if res["eval"]["feasible"] and len(res["selected_indices"]) == len(prob.slots):
            solved.append((prob, res))
    return solved


def extract_step_samples(
    solved_items: list[tuple[SchedulingProblem, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Unroll exact optimal schedules into step-wise imitation learning examples."""
    samples: list[dict[str, Any]] = []
    for prob, sol in solved_items:
        encoded = encode_problem(prob.slots, prob.pref)
        orig_indices = sol["selected_indices"]
        picked_tokens: list[int] = []

        for step_idx, orig_slot_idx in enumerate(encoded.order):
            start, end = encoded.slot_slices[step_idx]
            target_local = orig_indices[orig_slot_idx]
            target_tok = start + target_local

            tok_feats, conflict_mask = build_step_token_features(
                encoded, picked_tokens, step_idx, prob.pref.min_days_off
            )
            active_mask = np.zeros(len(encoded.combos), dtype=np.bool_)
            active_mask[start:end] = True

            # Only train on steps where there are >= 2 choices (or still include 1-choice to calibrate)
            if end - start >= 2:
                samples.append(
                    {
                        "token_feats": tok_feats,
                        "pair_feats": encoded.pair_feats,
                        "active_mask": active_mask,
                        "conflict_mask": conflict_mask & active_mask,
                        "target_token": target_tok,
                    }
                )
            picked_tokens.append(target_tok)
    return samples


def collect_dagger_samples(
    model: AttentionScheduler,
    solved_items: list[tuple[SchedulingProblem, dict[str, Any]]],
    max_problems: int = 300,
    seed: int = 123,
    device: torch.device | None = None,
) -> list[dict[str, Any]]:
    """Roll out the current unmasked model and collect corrective exact steps on deviations."""
    rng = random.Random(seed)
    subset = solved_items if len(solved_items) <= max_problems else rng.sample(solved_items, max_problems)
    extra_samples: list[dict[str, Any]] = []
    model.eval()

    for prob, _sol in subset:
        pred = predict_schedule(
            model,
            prob.slots,
            prob.pref,
            mode="greedy",
            mask_hard_conflicts=False,
            device=device,
        )
        # If the unmasked model already produced a feasible high-scoring schedule, skip
        if pred["eval"]["feasible"]:
            continue

        # Otherwise walk along the model's prefix up to the first conflict / dead-end
        encoded = encode_problem(prob.slots, prob.pref)
        pred_indices = pred["selected_indices"]
        picked_tokens: list[int] = []

        for step_idx, orig_slot_idx in enumerate(encoded.order):
            start, end = encoded.slot_slices[step_idx]
            chosen_tok = start + pred_indices[orig_slot_idx]
            tok_feats, conflict_mask = build_step_token_features(
                encoded, picked_tokens, step_idx, prob.pref.min_days_off
            )
            active_mask = np.zeros(len(encoded.combos), dtype=np.bool_)
            active_mask[start:end] = True

            # If this step picked a conflicting token or there are valid completions, find best valid token
            valid_active = [t for t in range(start, end) if not conflict_mask[t]]
            if conflict_mask[chosen_tok] and valid_active and (end - start) >= 2:
                # Pick the best feasible completion from this prefix via a fast partial solve
                # Build reduced slots where already-picked slots are fixed to 1 candidate
                from src.catalog import RequirementSlot

                reduced_slots: list[RequirementSlot] = []
                picked_map = {
                    encoded.order[k]: encoded.combos[picked_tokens[k]]
                    for k in range(step_idx)
                }
                for o_idx, orig_slot in enumerate(prob.slots):
                    if o_idx in picked_map:
                        reduced_slots.append(
                            RequirementSlot(
                                slot_id=orig_slot.slot_id,
                                name=orig_slot.name,
                                candidates=[picked_map[o_idx]],
                                required=orig_slot.required,
                            )
                        )
                    else:
                        reduced_slots.append(orig_slot)

                re_sol = solve_exact(reduced_slots, prob.pref, time_limit_s=0.3)
                if re_sol["eval"]["feasible"]:
                    re_indices = _match_selected_indices(prob, re_sol["selected"])
                    if re_indices:
                        target_tok = start + re_indices[orig_slot_idx]
                        extra_samples.append(
                            {
                                "token_feats": tok_feats,
                                "pair_feats": encoded.pair_feats,
                                "active_mask": active_mask,
                                "conflict_mask": conflict_mask & active_mask,
                                "target_token": target_tok,
                            }
                        )
                        break
            picked_tokens.append(chosen_tok)

    return extra_samples


class StepDataset(Dataset):
    """PyTorch Dataset of variable-length decoding step tensors."""

    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_step_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad variable-length candidate token tensors cleanly to max S in the batch."""
    B = len(batch)
    max_s = max(item["token_feats"].shape[0] for item in batch)

    token_feats = torch.zeros((B, max_s, TOKEN_FEAT_DIM), dtype=torch.float32)
    pair_feats = torch.zeros((B, max_s, max_s, PAIR_FEAT_DIM), dtype=torch.float32)
    key_padding_mask = torch.ones((B, max_s), dtype=torch.bool)  # True = padded
    active_mask = torch.zeros((B, max_s), dtype=torch.bool)
    conflict_mask = torch.zeros((B, max_s), dtype=torch.bool)
    targets = torch.zeros((B,), dtype=torch.long)

    for i, item in enumerate(batch):
        S = item["token_feats"].shape[0]
        token_feats[i, :S] = torch.from_numpy(item["token_feats"])
        pair_feats[i, :S, :S] = torch.from_numpy(item["pair_feats"])
        key_padding_mask[i, :S] = False
        active_mask[i, :S] = torch.from_numpy(item["active_mask"])
        conflict_mask[i, :S] = torch.from_numpy(item["conflict_mask"])
        targets[i] = int(item["target_token"])

    return {
        "token_feats": token_feats,
        "pair_feats": pair_feats,
        "key_padding_mask": key_padding_mask,
        "active_mask": active_mask,
        "conflict_mask": conflict_mask,
        "targets": targets,
    }


def evaluate_model_on_split(
    model: AttentionScheduler,
    solved_items: list[tuple[SchedulingProblem, dict[str, Any]]],
    mode: str = "greedy",
    beam_width: int = 3,
    mask_hard_conflicts: bool = False,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Evaluate trained AttentionScheduler against Exact CSP ground truth on a split."""
    if not solved_items:
        return {}

    n = len(solved_items)
    n_feasible = 0
    n_exact_opt_match = 0
    n_min_days_met = 0
    pref_sats: list[float] = []
    feas_pref_sats: list[float] = []
    exact_pref_sats: list[float] = []
    score_gaps: list[float] = []
    latencies_ms: list[float] = []
    exact_latencies_ms: list[float] = []
    overlap_total = 0

    for prob, exact_sol in solved_items:
        pred = predict_schedule(
            model,
            prob.slots,
            prob.pref,
            mode=mode,
            beam_width=beam_width,
            mask_hard_conflicts=mask_hard_conflicts,
            device=device,
        )
        p_eval = pred["eval"]
        e_eval = exact_sol["eval"]

        latencies_ms.append(float(pred["time_ms"]))
        exact_latencies_ms.append(float(exact_sol["time_ms"]))
        exact_pref_sats.append(float(e_eval["preference_satisfaction"]))

        if p_eval["feasible"]:
            n_feasible += 1
            ps = float(p_eval["preference_satisfaction"])
            pref_sats.append(ps)
            feas_pref_sats.append(ps)
            gap = float(e_eval["total_score"]) - float(p_eval["total_score"])
            score_gaps.append(max(0.0, gap))
            if abs(gap) < 1e-4:
                n_exact_opt_match += 1
            if p_eval.get("min_days_off_met", True):
                n_min_days_met += 1
        else:
            overlap_total += int(p_eval.get("overlap_cells", 0))
            pref_sats.append(0.0)

    mean_pref = float(np.mean(pref_sats))
    mean_exact_pref = float(np.mean(exact_pref_sats))
    feas_pref = float(np.mean(feas_pref_sats)) if feas_pref_sats else 0.0

    return {
        "num_instances": n,
        "feasibility_rate": round(100.0 * n_feasible / n, 2),
        "exact_optimal_match_rate": round(100.0 * n_exact_opt_match / n, 2),
        "mean_pref_satisfaction": round(mean_pref, 2),
        "feasible_only_pref_satisfaction": round(feas_pref, 2),
        "exact_csp_pref_satisfaction": round(mean_exact_pref, 2),
        "pref_satisfaction_ratio_pct": round(
            100.0 * mean_pref / max(mean_exact_pref, 1e-6), 2
        ),
        "mean_score_gap_feasible": round(float(np.mean(score_gaps)) if score_gaps else 0.0, 4),
        "min_days_off_met_rate": round(100.0 * n_min_days_met / n, 2),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "exact_csp_mean_latency_ms": round(float(np.mean(exact_latencies_ms)), 3),
        "total_overlap_cells_infeasible": overlap_total,
    }


def verify_crn_invariance(
    model: AttentionScheduler,
    problems: list[SchedulingProblem],
    device: torch.device | None = None,
    num_checks: int = 10,
) -> dict[str, Any]:
    """Verify strict CRN & combo_id invariance: identical logits and selections."""
    max_logit_diff = 0.0
    exact_selection_matches = 0
    checked = min(num_checks, len(problems))

    for i in range(checked):
        prob = problems[i]
        shuf_slots = shuffle_problem_crns(prob.slots, seed=9999 + i, shuffle_order=False)

        pred_orig = predict_schedule(
            model, prob.slots, prob.pref, mode="greedy", mask_hard_conflicts=False, device=device
        )
        pred_shuf = predict_schedule(
            model, shuf_slots, prob.pref, mode="greedy", mask_hard_conflicts=False, device=device
        )

        if pred_orig["selected_indices"] == pred_shuf["selected_indices"]:
            exact_selection_matches += 1

        for l1, l2 in zip(pred_orig["step_logits"], pred_shuf["step_logits"]):
            diff = float(np.max(np.abs(l1 - l2)))
            if diff > max_logit_diff:
                max_logit_diff = diff

    return {
        "checked": checked,
        "exact_selection_matches": exact_selection_matches,
        "max_abs_logit_diff": max_logit_diff,
        "strictly_invariant": (exact_selection_matches == checked) and (max_logit_diff < 1e-5),
    }


def train_and_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[train_attention] Device: {device} (CUDA available: {torch.cuda.is_available()})")

    # 1. Load catalog & generate strictly disjoint splits
    t0 = time.perf_counter()
    catalog = load_catalog(args.catalog)
    splits = get_standard_splits(
        catalog=catalog,
        train_size=args.train_size,
        val_size=args.val_size,
        test_indist_size=args.test_size,
        test_unseen_size=args.test_size,
        seed=args.seed,
    )
    print(
        f"[train_attention] Generated problems in {time.perf_counter() - t0:.1f}s "
        f"(train_pool={len(splits['train_pool'])}, unseen_pool={len(splits['unseen_pool'])})"
    )

    # 2. Solve all splits with Exact CSP solver in parallel
    t1 = time.perf_counter()
    train_solved = solve_problems_parallel(
        splits["train"], time_limit_s=args.solve_limit, num_workers=args.workers
    )
    val_solved = solve_problems_parallel(
        splits["val"], time_limit_s=args.solve_limit, num_workers=args.workers
    )
    test_indist_solved = solve_problems_parallel(
        splits["test_indist"], time_limit_s=args.solve_limit, num_workers=args.workers
    )
    test_unseen_solved = solve_problems_parallel(
        splits["test_unseen"], time_limit_s=args.solve_limit, num_workers=args.workers
    )
    solve_sec = time.perf_counter() - t1
    print(
        f"[train_attention] Solved splits in {solve_sec:.1f}s: "
        f"train={len(train_solved)}, val={len(val_solved)}, "
        f"test_indist={len(test_indist_solved)}, test_unseen={len(test_unseen_solved)}"
    )

    # 3. Build step-wise imitation samples
    train_samples = extract_step_samples(train_solved)
    val_samples = extract_step_samples(val_solved)
    print(f"[train_attention] Step samples: train={len(train_samples)}, val={len(val_samples)}")

    train_loader = DataLoader(
        StepDataset(train_samples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_step_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        StepDataset(val_samples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_step_batch,
    )

    # 4. Initialize AttentionScheduler
    model = AttentionScheduler(
        token_dim=TOKEN_FEAT_DIM,
        pair_dim=PAIR_FEAT_DIM,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_model * 2,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train_attention] Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_val_metric = -1.0
    best_epoch = 0
    dagger_done = False

    def run_loss(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, float, float]:
        tok = batch["token_feats"].to(device)
        pair = batch["pair_feats"].to(device)
        pad_mask = batch["key_padding_mask"].to(device)
        act_mask = batch["active_mask"].to(device)
        conf_mask = batch["conflict_mask"].to(device)
        targets = batch["targets"].to(device)

        logits = model(tok, pair, key_padding_mask=pad_mask, return_attn=False)
        masked_logits = logits.masked_fill(~act_mask, -1e9)
        ce_loss = F.cross_entropy(masked_logits, targets)

        # Explicit conflict-penalty loss: penalize probability mass assigned to conflicting active tokens
        probs = F.softmax(masked_logits, dim=-1)
        conflict_mass = (probs * conf_mask.float()).sum(dim=-1)
        # Use -log(1 - conflict_mass) clamped for crisp gradient signal against hard conflicts
        conflict_loss = (-torch.log(torch.clamp(1.0 - conflict_mass, min=1e-4))).mean()

        loss = ce_loss + args.lambda_conflict * conflict_loss
        preds = masked_logits.argmax(dim=-1)
        acc = (preds == targets).float().mean().item()
        return loss, acc, float(conflict_mass.mean().item())

    for epoch in range(1, args.epochs + 1):
        # Optional mid-training DAgger refinement round to reduce autoregressive exposure bias
        if args.dagger_rounds > 0 and not dagger_done and epoch == max(10, args.epochs // 2):
            dagger_done = True
            t_dag = time.perf_counter()
            extra = collect_dagger_samples(
                model,
                train_solved,
                max_problems=min(400, len(train_solved)),
                seed=args.seed + epoch,
                device=device,
            )
            if extra:
                train_samples = train_samples + extra
                train_loader = DataLoader(
                    StepDataset(train_samples),
                    batch_size=args.batch_size,
                    shuffle=True,
                    collate_fn=collate_step_batch,
                    drop_last=False,
                )
            print(
                f"[train_attention] DAgger round added {len(extra)} corrective steps "
                f"in {time.perf_counter() - t_dag:.1f}s (total train steps={len(train_samples)})"
            )

        model.train()
        tr_loss_sum = 0.0
        tr_acc_sum = 0.0
        tr_conf_sum = 0.0
        n_batches = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, acc, conf_m = run_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item())
            tr_acc_sum += acc
            tr_conf_sum += conf_m
            n_batches += 1

        scheduler.step()

        # Validation step loss & accuracy
        model.eval()
        val_loss_sum = 0.0
        val_acc_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                loss, acc, _ = run_loss(batch)
                val_loss_sum += float(loss.item())
                val_acc_sum += acc
                val_batches += 1

        epoch_rec: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(tr_loss_sum / max(n_batches, 1), 4),
            "train_step_acc": round(100.0 * tr_acc_sum / max(n_batches, 1), 2),
            "train_conflict_prob": round(tr_conf_sum / max(n_batches, 1), 4),
            "val_loss": round(val_loss_sum / max(val_batches, 1), 4),
            "val_step_acc": round(100.0 * val_acc_sum / max(val_batches, 1), 2),
            "lr": round(float(scheduler.get_last_lr()[0]), 6),
        }

        # Rollout evaluation every 5 epochs and on final epoch
        if epoch % 5 == 0 or epoch == args.epochs:
            val_roll = evaluate_model_on_split(
                model,
                val_solved,
                mode="greedy",
                mask_hard_conflicts=False,
                device=device,
            )
            epoch_rec["val_unmasked_feasibility"] = val_roll["feasibility_rate"]
            epoch_rec["val_unmasked_pref_sat"] = val_roll["mean_pref_satisfaction"]
            epoch_rec["val_unmasked_opt_match"] = val_roll["exact_optimal_match_rate"]

            # Combined selection metric prioritizing standalone feasibility & preference satisfaction
            combined = 0.6 * val_roll["feasibility_rate"] + 0.4 * val_roll["mean_pref_satisfaction"]
            if combined > best_val_metric:
                best_val_metric = combined
                best_epoch = epoch
                torch.save(
                    {
                        "model_config": model.config,
                        "state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_metrics": val_roll,
                        "seed": args.seed,
                    },
                    str(ckpt_path),
                )
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={epoch_rec['train_loss']:.4f} "
                f"val_acc={epoch_rec['val_step_acc']:.1f}% | "
                f"val_unmasked_feas={val_roll['feasibility_rate']:.1f}% "
                f"pref_sat={val_roll['mean_pref_satisfaction']:.1f}% "
                f"opt_match={val_roll['exact_optimal_match_rate']:.1f}%"
            )

        history.append(epoch_rec)

    # 5. Load best checkpoint and run comprehensive held-out evaluation
    best_model = load_trained_model(ckpt_path, device=device)
    print(f"[train_attention] Loaded best checkpoint from epoch {best_epoch}: {ckpt_path}")

    eval_results: dict[str, Any] = {}
    for split_label, split_items in [
        ("val", val_solved),
        ("test_indist", test_indist_solved),
        ("test_unseen_shuffled_crn", test_unseen_solved),
    ]:
        eval_results[split_label] = {
            "unmasked_greedy": evaluate_model_on_split(
                best_model, split_items, mode="greedy", mask_hard_conflicts=False, device=device
            ),
            "masked_greedy": evaluate_model_on_split(
                best_model, split_items, mode="greedy", mask_hard_conflicts=True, device=device
            ),
            "masked_beam3": evaluate_model_on_split(
                best_model, split_items, mode="beam", beam_width=3, mask_hard_conflicts=True, device=device
            ),
        }

    crn_inv = verify_crn_invariance(
        best_model, [p for p, _ in test_unseen_solved], device=device, num_checks=15
    )

    total_time_s = round(time.perf_counter() - t_start, 2)
    summary = {
        "checkpoint_path": str(ckpt_path),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "model_config": best_model.config,
        "num_parameters": n_params,
        "best_epoch": best_epoch,
        "dataset_stats": {
            "train_course_pool_size": len(splits["train_pool"]),
            "unseen_course_pool_size": len(splits["unseen_pool"]),
            "train_solved": len(train_solved),
            "val_solved": len(val_solved),
            "test_indist_solved": len(test_indist_solved),
            "test_unseen_solved": len(test_unseen_solved),
            "solve_time_s": round(solve_sec, 2),
        },
        "training_time_s": total_time_s,
        "crn_invariance_check": crn_inv,
        "evaluation": eval_results,
        "history": history,
    }

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_attention] Saved metrics to {metrics_path} (total time: {total_time_s}s)")
    print(json.dumps(eval_results, indent=2))
    print(f"[train_attention] CRN invariance: {crn_inv}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Conflict-Aware Attention Scheduler")
    parser.add_argument("--catalog", type=str, default=str(DEFAULT_CATALOG_PATH))
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lambda-conflict", type=float, default=1.5)
    parser.add_argument("--dagger-rounds", type=int, default=1)
    parser.add_argument("--solve-limit", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--metrics-out", type=str, default=str(DEFAULT_METRICS_PATH))
    return parser.parse_args()


if __name__ == "__main__":
    train_and_evaluate(parse_args())

"""Conflict-Aware Slot-Level Attention Network (100% CRN-Agnostic & Variable-Length).

Architecture:
    TokenEncoder (MLP + FiLM preference modulation)
    -> 3 x PairwiseBiasedTransformerLayer (Multi-Head Self-Attention with 5-dim
       pairwise relation bias E_ij projected to per-head attention logits + FFN + Pre-LN)
    -> ScoreHead (scalar logit z_i per candidate section combo)

Key properties:
- Zero CRN IDs or course-ID embeddings -> strictly CRN-invariant and zero-shot
  transferable to unseen courses / new semesters with zero retraining.
- Permutation-equivariant across candidate sections (no index-based positional encoding).
- Works for arbitrary numbers of slots N and arbitrary candidate counts S.
- Supports both unconstrained neural decoding (`mask_hard_conflicts=False`) and
  lightweight action-masked greedy / beam decoding (`mask_hard_conflicts=True`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.catalog import NUM_DAYS, NUM_SLOTS, RequirementSlot, SectionCombo
from src.preferences import UserPreference, compute_day_gaps, evaluate_schedule

# CWD-independent package and default checkpoint paths
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_PATH = PACKAGE_ROOT / "checkpoints" / "attention_scheduler.pt"

# Feature dimensions
STATIC_FEAT_DIM = 22
DYNAMIC_FEAT_DIM = 12
GLOBAL_PREF_DIM = 5
TOKEN_FEAT_DIM = STATIC_FEAT_DIM + DYNAMIC_FEAT_DIM + GLOBAL_PREF_DIM  # 39
PAIR_FEAT_DIM = 5


@dataclass
class EncodedProblem:
    """Precomputed static and pairwise tensors for fast multi-step decoding."""

    order: list[int]  # original slot indices in decoding order (fewest candidates first)
    slot_slices: list[tuple[int, int]]  # (start_tok, end_tok) for each slot in decoding order
    combos: list[SectionCombo]  # flat list of S combos in decoding order
    token_to_order_slot: list[int]  # length S, maps token -> step index in [0..N-1]
    token_to_local_idx: list[int]  # length S, maps token -> candidate index within its slot
    course_codes: list[str]  # length S (used ONLY for exact equality & course_pref lookup)
    grids: np.ndarray  # (S, 6, 28) float32 binary
    day_masks: np.ndarray  # (S, 6) bool
    weekday_masks: np.ndarray  # (S, 5) bool
    bitmasks: list[int]  # length S, 168-bit overlap masks
    cell_counts: np.ndarray  # (S,) float32
    static_feats: np.ndarray  # (S, STATIC_FEAT_DIM) float32
    global_pref: np.ndarray  # (GLOBAL_PREF_DIM,) float32
    pair_feats: np.ndarray  # (S, S, PAIR_FEAT_DIM) float32
    token_labels: list[str]  # length S, human-readable labels for visualization ONLY


def _combo_bitmask(grid: np.ndarray) -> int:
    flat = grid.ravel()
    mask = 0
    for idx in np.flatnonzero(flat > 0.5):
        mask |= 1 << int(idx)
    return mask


def _compute_single_combo_static_features(
    combo: SectionCombo,
    pref: UserPreference,
    slot_size: int,
    time_grid: np.ndarray,
) -> np.ndarray:
    """Compute the 22 CRN-agnostic static features for a single candidate combo."""
    g = np.asarray(combo.grid, dtype=np.float32)
    occupied = g > 0.5
    day_active = np.any(occupied, axis=1).astype(np.float32)  # (6,)
    active_slots = np.where(np.any(occupied, axis=0))[0]

    if active_slots.size > 0:
        earliest_norm = float(active_slots[0]) / float(NUM_SLOTS)
        latest_norm = float(active_slots[-1] + 1) / float(NUM_SLOTS)
    else:
        earliest_norm = 0.0
        latest_norm = 0.0

    total_cells = float(np.sum(occupied))
    total_hours_norm = (total_cells * 0.5) / 10.0
    num_days_norm = float(np.sum(day_active)) / float(NUM_DAYS)
    num_weekdays_norm = float(np.sum(day_active[:5])) / 5.0
    internal_gap_h, _, _ = compute_day_gaps(g)
    internal_gap_norm = float(internal_gap_h) / 10.0
    credit_norm = float(combo.credit) / 6.0

    # Time-of-day distribution (morning 09:00-12:00, midday 12:00-16:00, evening 16:00-23:00)
    denom = max(total_cells, 1.0)
    morning_frac = float(np.sum(occupied[:, :6])) / denom
    midday_frac = float(np.sum(occupied[:, 6:14])) / denom
    evening_frac = float(np.sum(occupied[:, 14:])) / denom

    # Preference match features
    if total_cells > 0.0:
        vals = time_grid[occupied]
        tg_mean = float(np.mean(vals))
        tg_violation = float(np.mean(vals < -0.1))
        tg_bonus = float(np.mean(vals > 0.1))
    else:
        tg_mean = 0.0
        tg_violation = 0.0
        tg_bonus = 0.0

    course_pref = float(np.clip(pref.course_prefs.get(combo.course_code, 0.0), -1.0, 1.0))
    inv_slot_size = 1.0 / float(max(slot_size, 1))
    log_slot_size_norm = math.log1p(float(max(slot_size, 1))) / 4.0

    feats = np.array(
        [
            day_active[0],
            day_active[1],
            day_active[2],
            day_active[3],
            day_active[4],
            day_active[5],
            earliest_norm,
            latest_norm,
            total_hours_norm,
            num_days_norm,
            num_weekdays_norm,
            internal_gap_norm,
            credit_norm,
            morning_frac,
            midday_frac,
            evening_frac,
            tg_mean,
            tg_violation,
            tg_bonus,
            course_pref,
            inv_slot_size,
            log_slot_size_norm,
        ],
        dtype=np.float32,
    )
    assert feats.shape == (STATIC_FEAT_DIM,)
    return feats


def _compute_pairwise_features(
    grids: np.ndarray,
    slot_ids: list[int],
    course_codes: list[str],
) -> np.ndarray:
    """Compute pairwise relation tensor E_ij of shape (S, S, 5):
    [overlap(i,j), same_slot(i,j), same_course(i,j), same_day_ratio(i,j), min_same_day_gap_norm(i,j)]
    """
    S = grids.shape[0]
    pair = np.zeros((S, S, PAIR_FEAT_DIM), dtype=np.float32)
    if S == 0:
        return pair

    occ = (grids > 0.5).astype(np.float32)  # (S, 6, 28)
    flat = occ.reshape(S, -1)  # (S, 168)

    # 1. Binary time overlap
    overlap_counts = flat @ flat.T  # (S, S)
    pair[:, :, 0] = (overlap_counts > 0.5).astype(np.float32)

    # 2. Same requirement slot
    slot_arr = np.array(slot_ids, dtype=np.int32)
    pair[:, :, 1] = (slot_arr[:, None] == slot_arr[None, :]).astype(np.float32)

    # 3. Same course code (exact string equality only — never embedded!)
    for i in range(S):
        ci = course_codes[i]
        for j in range(S):
            if ci == course_codes[j]:
                pair[i, j, 2] = 1.0

    # 4. Same-day Jaccard ratio
    day_active = np.any(occ > 0.5, axis=2).astype(np.float32)  # (S, 6)
    inter_days = day_active @ day_active.T  # (S, S)
    sum_days = day_active.sum(axis=1)
    union_days = sum_days[:, None] + sum_days[None, :] - inter_days
    pair[:, :, 3] = np.where(union_days > 0.5, inter_days / np.maximum(union_days, 1.0), 0.0)

    # 5. Min same-day gap normalized in [0, 1] (0.0 = adjacent/overlapping, 1.0 = >=10h or no shared day)
    # Precompute per-token per-day (start_slot, end_slot) for active days
    day_starts = np.full((S, NUM_DAYS), -1, dtype=np.int32)
    day_ends = np.full((S, NUM_DAYS), -1, dtype=np.int32)
    for i in range(S):
        for d in range(NUM_DAYS):
            active = np.flatnonzero(occ[i, d] > 0.5)
            if active.size > 0:
                day_starts[i, d] = int(active[0])
                day_ends[i, d] = int(active[-1])

    pair[:, :, 4] = 1.0
    for i in range(S):
        for j in range(i, S):
            if inter_days[i, j] <= 0.5:
                continue
            min_gap_slots = 100
            for d in range(NUM_DAYS):
                si, ei = day_starts[i, d], day_ends[i, d]
                sj, ej = day_starts[j, d], day_ends[j, d]
                if si < 0 or sj < 0:
                    continue
                if ei < sj:
                    gap = sj - ei - 1
                elif ej < si:
                    gap = si - ej - 1
                else:
                    gap = 0
                if gap < min_gap_slots:
                    min_gap_slots = gap
            if min_gap_slots < 100:
                val = min(min_gap_slots * 0.5, 10.0) / 10.0
                pair[i, j, 4] = val
                pair[j, i, 4] = val

    return pair


def encode_problem(slots: list[RequirementSlot], pref: UserPreference) -> EncodedProblem:
    """Precompute all CRN-agnostic static features and pairwise relations for a problem."""
    num_slots = len(slots)
    order = sorted(range(num_slots), key=lambda i: (len(slots[i].candidates), i))
    time_grid = np.asarray(pref.time_grid, dtype=np.float32)

    combos: list[SectionCombo] = []
    slot_slices: list[tuple[int, int]] = []
    token_to_order_slot: list[int] = []
    token_to_local_idx: list[int] = []
    course_codes: list[str] = []
    static_list: list[np.ndarray] = []
    token_labels: list[str] = []

    cursor = 0
    for step_idx, orig_idx in enumerate(order):
        slot = slots[orig_idx]
        cands = slot.candidates
        start = cursor
        for local_idx, combo in enumerate(cands):
            combos.append(combo)
            token_to_order_slot.append(step_idx)
            token_to_local_idx.append(local_idx)
            course_codes.append(combo.course_code)
            static_list.append(
                _compute_single_combo_static_features(combo, pref, len(cands), time_grid)
            )
            sec_str = "+".join(combo.sections[:2]) if combo.sections else f"opt{local_idx}"
            token_labels.append(f"{combo.course_code} {sec_str}")
            cursor += 1
        slot_slices.append((start, cursor))

    S = len(combos)
    if S > 0:
        grids = np.stack([np.asarray(c.grid, dtype=np.float32) for c in combos], axis=0)
        static_feats = np.stack(static_list, axis=0)
    else:
        grids = np.zeros((0, NUM_DAYS, NUM_SLOTS), dtype=np.float32)
        static_feats = np.zeros((0, STATIC_FEAT_DIM), dtype=np.float32)

    occ = grids > 0.5
    day_masks = np.any(occ, axis=2)  # (S, 6)
    weekday_masks = day_masks[:, :5]  # (S, 5)
    bitmasks = [_combo_bitmask(grids[i]) for i in range(S)]
    cell_counts = np.maximum(np.sum(occ, axis=(1, 2)).astype(np.float32), 1.0)
    pair_feats = _compute_pairwise_features(grids, token_to_order_slot, course_codes)

    global_pref = np.array(
        [
            float(pref.w_time_grid),
            float(pref.w_dense_gaps),
            float(pref.w_fewer_days),
            float(pref.w_course_pref),
            float(pref.min_days_off) / 5.0,
        ],
        dtype=np.float32,
    )

    return EncodedProblem(
        order=order,
        slot_slices=slot_slices,
        combos=combos,
        token_to_order_slot=token_to_order_slot,
        token_to_local_idx=token_to_local_idx,
        course_codes=course_codes,
        grids=grids,
        day_masks=day_masks,
        weekday_masks=weekday_masks,
        bitmasks=bitmasks,
        cell_counts=cell_counts,
        static_feats=static_feats,
        global_pref=global_pref,
        pair_feats=pair_feats,
        token_labels=token_labels,
    )


def build_step_token_features(
    encoded: EncodedProblem,
    picked_token_indices: list[int],
    active_step_idx: int,
    min_days_off: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (token_feats [S, 39], conflict_mask [S]) for decoding step `active_step_idx`.

    Dynamic features (12):
    0: is_picked
    1: is_slot_done
    2: is_active_slot
    3: clashes_with_picked (overlap ratio with partial schedule)
    4: has_any_clash (binary 0/1)
    5: course_already_picked (binary 0/1, excluding picked token itself)
    6: opens_new_day (newly touched Mon-Fri weekdays / 5)
    7: gap_delta_with_picked (gap hours increase / 10)
    8: current_free_weekdays (/ 5)
    9: free_weekdays_after_pick (/ 5)
    10: would_violate_min_days_off (binary 0/1)
    11: decoding_progress (active_step_idx / num_slots)
    """
    S = len(encoded.combos)
    num_slots = max(len(encoded.slot_slices), 1)
    dyn = np.zeros((S, DYNAMIC_FEAT_DIM), dtype=np.float32)
    conflict_mask = np.zeros(S, dtype=np.bool_)

    if S == 0:
        return np.zeros((0, TOKEN_FEAT_DIM), dtype=np.float32), conflict_mask

    picked_set = set(picked_token_indices)
    picked_courses = {encoded.course_codes[idx] for idx in picked_token_indices}

    if picked_token_indices:
        picked_grid = np.clip(np.sum(encoded.grids[picked_token_indices], axis=0), 0.0, 1.0)
    else:
        picked_grid = np.zeros((NUM_DAYS, NUM_SLOTS), dtype=np.float32)

    picked_occ = picked_grid > 0.5
    picked_weekdays = np.any(picked_occ[:5], axis=1)  # (5,)
    cur_gap_h, _, cur_free_wd = compute_day_gaps(picked_grid)
    cur_free_norm = float(cur_free_wd) / 5.0
    progress = float(active_step_idx) / float(num_slots)

    # Vectorized overlap calculation across all S tokens
    overlap_cells = np.sum((encoded.grids > 0.5) & picked_occ[None, :, :], axis=(1, 2)).astype(np.float32)
    overlap_ratio = overlap_cells / encoded.cell_counts
    has_overlap = overlap_cells > 0.5

    # Vectorized Mon-Fri weekday union
    new_wd_mask = encoded.weekday_masks & (~picked_weekdays[None, :])
    opens_new_day = np.sum(new_wd_mask, axis=1).astype(np.float32) / 5.0
    used_wd_after = np.sum(encoded.weekday_masks | picked_weekdays[None, :], axis=1)
    free_wd_after = 5 - used_wd_after

    for i in range(S):
        slot_step = encoded.token_to_order_slot[i]
        is_picked = i in picked_set
        is_done = slot_step < active_step_idx
        is_active = slot_step == active_step_idx
        dup_course = (not is_picked) and (encoded.course_codes[i] in picked_courses)

        # Compute gap delta cleanly (only when combo shares a day with picked_grid, otherwise internal gap)
        if picked_token_indices and not is_picked:
            combined = np.maximum(picked_grid, encoded.grids[i])
            comb_gap_h, _, _ = compute_day_gaps(combined)
            gap_delta = (comb_gap_h - cur_gap_h) / 10.0
        elif not picked_token_indices:
            gap_delta = encoded.static_feats[i, 11]  # internal_gap_norm
        else:
            gap_delta = 0.0

        dyn[i, 0] = 1.0 if is_picked else 0.0
        dyn[i, 1] = 1.0 if is_done else 0.0
        dyn[i, 2] = 1.0 if is_active else 0.0
        dyn[i, 3] = 0.0 if is_picked else float(overlap_ratio[i])
        dyn[i, 4] = 0.0 if is_picked else (1.0 if has_overlap[i] else 0.0)
        dyn[i, 5] = 1.0 if dup_course else 0.0
        dyn[i, 6] = 0.0 if is_picked else float(opens_new_day[i])
        dyn[i, 7] = float(gap_delta)
        dyn[i, 8] = cur_free_norm
        dyn[i, 9] = float(free_wd_after[i]) / 5.0
        dyn[i, 10] = 1.0 if (min_days_off > 0 and free_wd_after[i] < min_days_off) else 0.0
        dyn[i, 11] = progress

        if not is_picked and (has_overlap[i] or dup_course):
            conflict_mask[i] = True

    global_rep = np.broadcast_to(encoded.global_pref[None, :], (S, GLOBAL_PREF_DIM))
    token_feats = np.concatenate([encoded.static_feats, dyn, global_rep], axis=1).astype(np.float32)
    assert token_feats.shape == (S, TOKEN_FEAT_DIM)
    return token_feats, conflict_mask


class PairwiseBiasedAttention(nn.Module):
    """Multi-Head Self-Attention with additive pairwise relation bias B = Linear(E_ij)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        pair_dim: int = PAIR_FEAT_DIM,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.pair_proj = nn.Linear(pair_dim, num_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        pair_feats: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x: (B, S, d_model)
            pair_feats: (B, S, S, pair_dim)
            key_padding_mask: (B, S) bool tensor where True indicates padded positions
        """
        B, S, D = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.num_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each (B, S, H, d_head)
        q = q.transpose(1, 2)  # (B, H, S, d_head)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Pairwise bias: (B, S, S, H) -> (B, H, S, S)
        pair_bias = self.pair_proj(pair_feats).permute(0, 3, 1, 2)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale + pair_bias

        if key_padding_mask is not None:
            # key_padding_mask: (B, S), True = ignore
            mask = key_padding_mask[:, None, None, :]  # (B, 1, 1, S)
            attn_logits = attn_logits.masked_fill(mask, -1e9)

        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_probs = self.attn_drop(attn_weights)

        out = torch.matmul(attn_probs, v)  # (B, H, S, d_head)
        out = out.transpose(1, 2).contiguous().reshape(B, S, D)
        out = self.out_drop(self.out_proj(out))
        return out, (attn_weights if return_attn else None)


class PairwiseBiasedTransformerLayer(nn.Module):
    """Pre-LN Transformer block with pairwise-biased multi-head self-attention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int = 256,
        pair_dim: int = PAIR_FEAT_DIM,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = PairwiseBiasedAttention(
            d_model=d_model,
            num_heads=num_heads,
            pair_dim=pair_dim,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        pair_feats: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h, attn_w = self.attn(
            self.norm1(x),
            pair_feats,
            key_padding_mask=key_padding_mask,
            return_attn=return_attn,
        )
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, attn_w


class AttentionScheduler(nn.Module):
    """Conflict-Aware Slot-Level Attention Network for CRN-agnostic course scheduling."""

    def __init__(
        self,
        token_dim: int = TOKEN_FEAT_DIM,
        pair_dim: int = PAIR_FEAT_DIM,
        global_dim: int = GLOBAL_PREF_DIM,
        d_model: int = 128,
        num_heads: int = 8,
        num_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = {
            "token_dim": token_dim,
            "pair_dim": pair_dim,
            "global_dim": global_dim,
            "d_model": d_model,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "d_ff": d_ff,
            "dropout": dropout,
        }
        self.global_dim = global_dim

        self.token_encoder = nn.Sequential(
            nn.Linear(token_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # FiLM modulation from global preference vector u (last `global_dim` features)
        self.pref_film = nn.Sequential(
            nn.Linear(global_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2 * d_model),
        )

        self.layers = nn.ModuleList(
            [
                PairwiseBiasedTransformerLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    pair_dim=pair_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.score_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        token_feats: torch.Tensor,
        pair_feats: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            token_feats: (S, D) or (B, S, D)
            pair_feats: (S, S, 5) or (B, S, S, 5)
            key_padding_mask: optional (S,) or (B, S) bool (True = padded)
            return_attn: if True, also return stacked attention weights
                         (num_layers, [B,] num_heads, S, S)
        Returns:
            logits: (S,) or (B, S), or tuple (logits, attn_weights)
        """
        unbatched = token_feats.dim() == 2
        if unbatched:
            token_feats = token_feats.unsqueeze(0)
            pair_feats = pair_feats.unsqueeze(0)
            if key_padding_mask is not None:
                key_padding_mask = key_padding_mask.unsqueeze(0)

        h = self.token_encoder(token_feats)
        u = token_feats[:, :, -self.global_dim :]
        gamma_beta = self.pref_film(u)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        h = h * (1.0 + gamma) + beta

        attn_list: list[torch.Tensor] = []
        for layer in self.layers:
            h, attn_w = layer(
                h,
                pair_feats,
                key_padding_mask=key_padding_mask,
                return_attn=return_attn,
            )
            if return_attn and attn_w is not None:
                attn_list.append(attn_w)

        logits = self.score_head(h).squeeze(-1)  # (B, S)

        if unbatched:
            logits = logits.squeeze(0)
            if return_attn:
                stacked = torch.stack([a.squeeze(0) for a in attn_list], dim=0)
                return logits, stacked
            return logits

        if return_attn:
            stacked = torch.stack(attn_list, dim=0)  # (L, B, H, S, S)
            return logits, stacked
        return logits


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_checkpoint_path(checkpoint_path: str | Path | None = None) -> Path:
    """Resolve checkpoint path CWD-independently, falling back to `PACKAGE_ROOT`."""
    if checkpoint_path is None:
        return DEFAULT_CHECKPOINT_PATH
    p = Path(checkpoint_path)
    if p.exists():
        return p
    if not p.is_absolute():
        pkg_candidate = PACKAGE_ROOT / p
        if pkg_candidate.exists():
            return pkg_candidate
    return p


def load_trained_model(
    checkpoint_path: str | Path | None = None,
    device: str | torch.device | None = None,
) -> AttentionScheduler:
    """Load a trained AttentionScheduler checkpoint cleanly in eval mode (CWD-independent)."""
    dev = _resolve_device(device)
    resolved = resolve_checkpoint_path(checkpoint_path)
    ckpt = torch.load(str(resolved), map_location=dev, weights_only=False)
    model_cfg = ckpt["model_config"]
    model = AttentionScheduler(**model_cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    model.eval()
    return model


@torch.no_grad()
def extract_attention_weights(
    model: AttentionScheduler,
    slots: list[RequirementSlot],
    pref: UserPreference,
    picked_token_indices: list[int] | None = None,
    active_step_idx: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Run a single forward pass and return self-attention weights and pairwise features.

    Designed for `benchmark.py` attention-weight visualization (`fig_attention_weights.png`).
    """
    dev = _resolve_device(device)
    model.eval()
    encoded = encode_problem(slots, pref)
    if len(encoded.combos) == 0:
        return {
            "attention_weights": np.zeros((0, 0, 0, 0), dtype=np.float32),
            "pair_feats": encoded.pair_feats,
            "logits": np.zeros((0,), dtype=np.float32),
            "token_labels": [],
            "slot_slices": [],
        }

    picked = picked_token_indices or []
    step_idx = min(active_step_idx, len(encoded.slot_slices) - 1)
    tok_np, conflict_mask = build_step_token_features(
        encoded, picked, step_idx, pref.min_days_off
    )
    tok_t = torch.from_numpy(tok_np).to(dev)
    pair_t = torch.from_numpy(encoded.pair_feats).to(dev)

    logits_t, attn_t = model(tok_t, pair_t, return_attn=True)
    return {
        "attention_weights": attn_t.detach().cpu().numpy(),  # (L, H, S, S)
        "pair_feats": encoded.pair_feats.copy(),  # (S, S, 5)
        "logits": logits_t.detach().cpu().numpy(),  # (S,)
        "conflict_mask": conflict_mask.copy(),
        "token_labels": list(encoded.token_labels),
        "slot_slices": list(encoded.slot_slices),
        "order": list(encoded.order),
    }


@torch.no_grad()
def predict_schedule(
    model: AttentionScheduler,
    slots: list[RequirementSlot],
    pref: UserPreference,
    mode: str = "greedy",
    beam_width: int = 3,
    mask_hard_conflicts: bool = False,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Standalone autoregressive neural schedule decoder (greedy or beam search).

    Args:
        model: Trained `AttentionScheduler`
        slots: List of `RequirementSlot`s to satisfy
        pref: `UserPreference`
        mode: `"greedy"` or `"beam"`
        beam_width: Number of beams when `mode == "beam"`
        mask_hard_conflicts: If False, runs PURE unconstrained neural decoding (tests true
            learned conflict avoidance). If True, masks overlapping / duplicate-course
            candidates in the active slot (lightweight action masking, zero backtracking).
        device: Torch device (auto-detects CUDA if None)

    Returns:
        dict with `selected`, `selected_indices`, `eval`, `time_ms`,
        `attention_weights`, `token_labels`, `step_logits`, `mode`, `mask_hard_conflicts`.
    """
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    model.eval()

    num_slots = len(slots)
    if num_slots == 0 or any(len(s.candidates) == 0 for s in slots):
        eval_res = evaluate_schedule([], pref)
        if num_slots > 0:
            eval_res["feasible"] = False
        return {
            "selected": [],
            "selected_indices": [],
            "eval": eval_res,
            "time_ms": (time.perf_counter() - t0) * 1000.0,
            "attention_weights": np.zeros((0, 0, 0, 0), dtype=np.float32),
            "token_labels": [],
            "step_logits": [],
            "mode": mode,
            "mask_hard_conflicts": mask_hard_conflicts,
        }

    encoded = encode_problem(slots, pref)
    pair_t = torch.from_numpy(encoded.pair_feats).to(dev)
    attn_snapshot: np.ndarray | None = None
    step_logits: list[np.ndarray] = []

    if mode == "greedy":
        picked_tokens: list[int] = []
        for step_idx in range(num_slots):
            tok_np, conflict_mask = build_step_token_features(
                encoded, picked_tokens, step_idx, pref.min_days_off
            )
            tok_t = torch.from_numpy(tok_np).to(dev)
            capture_attn = step_idx == 0
            if capture_attn:
                logits_t, attn_t = model(tok_t, pair_t, return_attn=True)
                attn_snapshot = attn_t.detach().cpu().numpy()
            else:
                logits_t = model(tok_t, pair_t, return_attn=False)

            start, end = encoded.slot_slices[step_idx]
            active_logits = logits_t[start:end].detach().cpu().numpy()
            step_logits.append(active_logits.copy())

            if mask_hard_conflicts:
                active_conflicts = conflict_mask[start:end]
                if not np.all(active_conflicts):
                    masked_logits = np.where(active_conflicts, -1e9, active_logits)
                    chosen_local = int(np.argmax(masked_logits))
                else:
                    chosen_local = int(np.argmax(active_logits))
            else:
                chosen_local = int(np.argmax(active_logits))

            picked_tokens.append(start + chosen_local)

        best_picked_tokens = picked_tokens

    elif mode == "beam":
        # Each beam: (cum_log_prob, picked_tokens, dead_end_flag)
        beams: list[tuple[float, list[int], bool]] = [(0.0, [], False)]

        for step_idx in range(num_slots):
            start, end = encoded.slot_slices[step_idx]
            n_active = end - start

            # Batch all current beams in one GPU forward pass!
            tok_batch = []
            conflict_batch = []
            for _, p_toks, _ in beams:
                tok_np, c_mask = build_step_token_features(
                    encoded, p_toks, step_idx, pref.min_days_off
                )
                tok_batch.append(tok_np)
                conflict_batch.append(c_mask[start:end])

            tok_t = torch.from_numpy(np.stack(tok_batch, axis=0)).to(dev)  # (B, S, D)
            pair_b = pair_t.unsqueeze(0).expand(len(beams), -1, -1, -1)

            if step_idx == 0:
                logits_b, attn_b = model(tok_t, pair_b, return_attn=True)
                attn_snapshot = attn_b[:, 0].detach().cpu().numpy()  # (L, H, S, S)
            else:
                logits_b = model(tok_t, pair_b, return_attn=False)

            active_logits_b = logits_b[:, start:end].detach().cpu().numpy()  # (B, n_active)
            step_logits.append(active_logits_b[0].copy())

            next_beams: list[tuple[float, list[int], bool]] = []
            for b_idx, (cum_lp, p_toks, dead_end) in enumerate(beams):
                al = active_logits_b[b_idx]
                c_mask = conflict_batch[b_idx]

                if mask_hard_conflicts:
                    all_conflict = bool(np.all(c_mask))
                    if not all_conflict:
                        masked = np.where(c_mask, -1e9, al)
                        log_probs = masked - np.log(np.sum(np.exp(masked - np.max(masked)))) - np.max(masked)
                        valid_indices = np.flatnonzero(~c_mask)
                        # Top candidates among valid ones
                        top_k = valid_indices[np.argsort(log_probs[valid_indices])[::-1][:beam_width]]
                        for local_idx in top_k:
                            next_beams.append(
                                (cum_lp + float(log_probs[local_idx]), p_toks + [start + int(local_idx)], dead_end)
                            )
                    else:
                        # Dead-end beam: penalize heavily so surviving feasible beams win
                        log_probs = al - np.log(np.sum(np.exp(al - np.max(al)))) - np.max(al)
                        best_local = int(np.argmax(al))
                        next_beams.append(
                            (cum_lp + float(log_probs[best_local]) - 1e4, p_toks + [start + best_local], True)
                        )
                else:
                    log_probs = al - np.log(np.sum(np.exp(al - np.max(al)))) - np.max(al)
                    top_k = np.argsort(log_probs)[::-1][: min(beam_width, n_active)]
                    for local_idx in top_k:
                        next_beams.append(
                            (cum_lp + float(log_probs[local_idx]), p_toks + [start + int(local_idx)], dead_end)
                        )

            next_beams.sort(key=lambda item: item[0], reverse=True)
            beams = next_beams[:beam_width]

        best_picked_tokens = beams[0][1]
    else:
        raise ValueError(f"Unsupported decode mode: {mode!r}. Expected 'greedy' or 'beam'.")

    # Reconstruct selected combos in ORIGINAL input `slots` order
    selected_by_orig: list[SectionCombo | None] = [None] * num_slots
    indices_by_orig: list[int] = [-1] * num_slots
    for step_idx, tok_idx in enumerate(best_picked_tokens):
        orig_slot_idx = encoded.order[step_idx]
        selected_by_orig[orig_slot_idx] = encoded.combos[tok_idx]
        indices_by_orig[orig_slot_idx] = encoded.token_to_local_idx[tok_idx]

    selected = [c for c in selected_by_orig if c is not None]
    eval_res = evaluate_schedule(selected, pref)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "selected": selected,
        "selected_indices": indices_by_orig,
        "eval": eval_res,
        "time_ms": elapsed_ms,
        "attention_weights": attn_snapshot if attn_snapshot is not None else np.zeros((0, 0, 0, 0), dtype=np.float32),
        "token_labels": list(encoded.token_labels),
        "step_logits": step_logits,
        "mode": mode,
        "mask_hard_conflicts": mask_hard_conflicts,
    }

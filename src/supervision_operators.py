"""Pseudo-label supervision operators, live TAL denominator telemetry (ALDLossV2),
greedy class-agnostic self-deduplication, and guarded spatial-ignore masks.

Implements all nine pseudo-label supervision operators evaluated across Sections 3-4
(Tables 2-4) of the paper:
  1. Hard-Raw                (hard_raw050)
  2. Hard-Dedup              (hard_dedup050)
  3. ALD-Official            (ald_official)
  4. Weight-Only (W)         (W)
  5. Zero-Weight-TAL (Z)     (Z)
  6. ALD-Local               (ald_local)
  7. Spatial-Ignore (I)      (I)
  8. Guarded-Ignore (I-Guard)(I_guard05s)
  9. Disjoint-Ignore         (I_disjoint)

CLI self-test (runs pure PyTorch tensor, TAL assignment, autograd gradient, and
closed-interval boundary anchor (236, 244) @ stride=8 unit tests on CPU):
  python -m src.supervision_operators --self-test
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pickle
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLS_POS_STANDARD: float = 0.0
CLS_SPATIAL_IGNORE: float = 0.90  # Strictly inside [0, 1) for single-class YOLO loaders

CANONICAL_OPERATOR_ALIASES: dict[str, str] = {
    "Hard-Raw": "hard_raw050",
    "hard_raw050": "hard_raw050",
    "Hard-Dedup": "hard_dedup050",
    "hard_dedup050": "hard_dedup050",
    "B1": "hard_dedup050",
    "ALD-Official": "ald_official",
    "ald_official": "ald_official",
    "Weight-Only (W)": "W",
    "W": "W",
    "Zero-Weight-TAL (Z)": "Z",
    "Z": "Z",
    "ALD-Local": "ald_local",
    "ald_local": "ald_local",
    "Spatial-Ignore (I)": "I",
    "I": "I",
    "Guarded-Ignore (I-Guard)": "I_guard05s",
    "I-Guard": "I_guard05s",
    "I_guard05s": "I_guard05s",
    "Disjoint-Ignore (I-Disjoint)": "I_disjoint",
    "I-Disjoint": "I_disjoint",
    "I_disjoint": "I_disjoint",
}

SUPERVISION_OPERATORS: dict[str, dict[str, Any]] = {
    "hard_raw050": {
        "paper_name": "Hard-Raw",
        "pos_threshold": 0.50,
        "gray_range": None,
        "self_dedup_iou": None,
        "pos_weight": "1.0",
        "gray_treatment": "discarded",
        "denominator": "S_all",
    },
    "hard_dedup050": {
        "paper_name": "Hard-Dedup",
        "pos_threshold": 0.50,
        "gray_range": None,
        "self_dedup_iou": 0.50,
        "pos_weight": "1.0",
        "gray_treatment": "discarded",
        "denominator": "S_all",
    },
    "ald_official": {
        "paper_name": "ALD-Official",
        "pos_threshold": 0.50,
        "gray_range": (0.25, 0.50),
        "self_dedup_iou": 0.50,
        "pos_weight": "0.5 * c",
        "gray_treatment": "enter_tal_weight_0",
        "denominator": "S_all",
    },
    "W": {
        "paper_name": "Weight-Only (W)",
        "pos_threshold": 0.50,
        "gray_range": None,
        "self_dedup_iou": 0.50,
        "pos_weight": "0.5 * c",
        "gray_treatment": "discarded_after_c025_dedup",
        "denominator": "S_all",
    },
    "Z": {
        "paper_name": "Zero-Weight-TAL (Z)",
        "pos_threshold": 0.50,
        "gray_range": (0.25, 0.50),
        "self_dedup_iou": 0.50,
        "pos_weight": "1.0",
        "gray_treatment": "enter_tal_weight_0",
        "denominator": "S_all",
    },
    "ald_local": {
        "paper_name": "ALD-Local",
        "pos_threshold": 0.50,
        "gray_range": (0.25, 0.50),
        "self_dedup_iou": 0.50,
        "pos_weight": "0.5 * c",
        "gray_treatment": "enter_tal_weight_0",
        "denominator": "S_act",
    },
    "I": {
        "paper_name": "Spatial-Ignore (I)",
        "pos_threshold": 0.50,
        "gray_range": (0.25, 0.50),
        "self_dedup_iou": 0.50,
        "pos_weight": "1.0",
        "gray_treatment": "spatial_ignore_unguarded",
        "denominator": "S_all",
    },
    "I_guard05s": {
        "paper_name": "Guarded-Ignore (I-Guard)",
        "pos_threshold": 0.50,
        "gray_range": (0.25, 0.50),
        "self_dedup_iou": 0.50,
        "pos_weight": "1.0",
        "gray_treatment": "spatial_ignore_closed_0.5stride_guard",
        "denominator": "S_all",
    },
    "I_disjoint": {
        "paper_name": "Disjoint-Ignore (I-Disjoint)",
        "pos_threshold": 0.50,
        "gray_range": (0.25, 0.50),
        "self_dedup_iou": 0.50,
        "pos_weight": "1.0",
        "gray_treatment": "prune_pos_overlapping_gray_then_ignore",
        "denominator": "S_all",
    },
}


def resolve_operator_code(name: str) -> str:
    """Normalize paper display names or internal codes to canonical operator IDs."""
    if name not in CANONICAL_OPERATOR_ALIASES:
        raise ValueError(
            f"Unknown supervision operator {name!r}. "
            f"Supported: {sorted(SUPERVISION_OPERATORS.keys())}"
        )
    return CANONICAL_OPERATOR_ALIASES[name]


def encode_ald_cls(weight: float) -> float:
    """Encode per-box loss weight w in [0, 1] into YOLO label column 0 in [0.0, 0.5].

    Because single-class Ultralytics dataset loaders require 0 <= cls < nc (= 1),
    mapping w -> 0.5 * (1 - w) places all weights strictly inside [0.0, 0.50].
    """
    w_clamped = max(0.0, min(1.0, float(weight)))
    return round(0.5 * (1.0 - w_clamped), 6)


def decode_ald_weight(cls_enc: torch.Tensor) -> torch.Tensor:
    """Invert encode_ald_cls(w) losslessly back to per-box loss weight w in [0, 1]."""
    return (1.0 - 2.0 * cls_enc).clamp(0.0, 1.0)


def box_areas_np(boxes: np.ndarray) -> np.ndarray:
    """Compute 2D areas for an (N, 4) array of [x1, y1, x2, y2] boxes."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.float64)
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return w * h


def iou_matrix_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (N, M) between xyxy box arrays."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0.0, None) * np.clip(iy2 - iy1, 0.0, None)
    area_a = np.maximum(box_areas_np(a), 1e-9)[:, None]
    area_b = np.maximum(box_areas_np(b), 1e-9)[None, :]
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def iomin_matrix_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise intersection-over-minimum-area matrix of shape (N, M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0.0, None) * np.clip(iy2 - iy1, 0.0, None)
    area_a = np.maximum(box_areas_np(a), 1e-9)[:, None]
    area_b = np.maximum(box_areas_np(b), 1e-9)[None, :]
    return inter / np.maximum(np.minimum(area_a, area_b), 1e-9)


def greedy_self_dedup(boxes: list[list[float]] | np.ndarray, iou_thr: float = 0.50) -> np.ndarray:
    """Greedy class-agnostic confidence-descending self-deduplication (IoU >= iou_thr).

    Args:
        boxes: Iterable of [x1, y1, x2, y2, score] predictions.
        iou_thr: Suppression IoU threshold (default 0.50).

    Returns:
        Deduplicated ndarray of shape (K, 5) sorted by descending confidence.
    """
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 5), dtype=np.float64)
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    if len(arr) <= 1:
        return arr.copy()
    order = np.argsort(-arr[:, 4], kind="stable")
    kept: list[np.ndarray] = []
    for idx in order:
        cand = arr[idx]
        if kept:
            kept_xyxy = np.asarray(kept, dtype=np.float64)[:, :4]
            if float(iou_matrix_np(cand[None, :4], kept_xyxy).max()) >= iou_thr:
                continue
        kept.append(cand)
    return np.asarray(kept, dtype=np.float64).reshape(-1, 5)


def build_operator_pseudo_labels(
    operator: str,
    unl_records: list[dict[str, Any]],
    teacher_preds: dict[str, list[list[float]]],
    disjoint_iou_thr: float = 0.10,
    disjoint_iomin_thr: float = 0.25,
) -> tuple[dict[str, list[list[float]]], bool, dict[str, int]]:
    """Construct per-image pseudo-labels for any of the 9 supervision operators.

    All operators retain 100% of unlabeled images in the training manifest (emitting an
    empty list for 0-box images so empty .txt label files preserve mini-batch stream parity).

    Returns:
        (pseudo_labels_by_id, uses_fractional_cls_encoding, box_count_summary)
    """
    op = resolve_operator_code(operator)
    pl_by_id: dict[str, list[list[float]]] = {}
    n_pos = 0
    n_gray = 0
    n_empty = 0
    use_float_cls = op not in ("hard_raw050", "hard_dedup050")

    for rec in unl_records:
        rid = rec["id"]
        raw_all = teacher_preds.get(rid, [])

        if op == "hard_raw050":
            raw_pos = [b for b in raw_all if float(b[4]) >= 0.50]
            items = [[float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), 0.0] for b in raw_pos]
            n_pos += len(items)
        elif op == "hard_dedup050":
            raw_pos = [b for b in raw_all if float(b[4]) >= 0.50]
            ded = greedy_self_dedup(raw_pos, iou_thr=0.50)
            items = [[float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), 0.0] for b in ded.tolist()]
            n_pos += len(items)
        else:
            raw_025 = [b for b in raw_all if float(b[4]) >= 0.25]
            ded = greedy_self_dedup(raw_025, iou_thr=0.50)
            pos = [b for b in ded.tolist() if float(b[4]) >= 0.50] if len(ded) else []
            gray = [b for b in ded.tolist() if 0.25 <= float(b[4]) < 0.50] if len(ded) else []
            items = []

            if op == "W":
                for b in pos:
                    cf = float(b[4])
                    items.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), cf, encode_ald_cls(0.5 * cf)])
                n_pos += len(pos)
            elif op == "Z":
                for b in pos:
                    cf = float(b[4])
                    items.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), cf, encode_ald_cls(1.0)])
                for b in gray:
                    cf = float(b[4])
                    items.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), cf, encode_ald_cls(0.0)])
                n_pos += len(pos)
                n_gray += len(gray)
            elif op in ("ald_official", "ald_local"):
                for b in pos:
                    cf = float(b[4])
                    items.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), cf, encode_ald_cls(0.5 * cf)])
                for b in gray:
                    cf = float(b[4])
                    items.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), cf, encode_ald_cls(0.0)])
                n_pos += len(pos)
                n_gray += len(gray)
            elif op in ("I", "I_guard05s", "I_disjoint"):
                for b in pos:
                    cf = float(b[4])
                    items.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), cf, CLS_POS_STANDARD])
                kept_gray = gray
                if op == "I_disjoint" and pos and gray:
                    pos_xyxy = np.asarray([p[:4] for p in pos], dtype=np.float64)
                    kept_gray = []
                    for g in gray:
                        g_xy = np.asarray([g[:4]], dtype=np.float64)
                        if (
                            float(iou_matrix_np(g_xy, pos_xyxy).max()) >= disjoint_iou_thr
                            or float(iomin_matrix_np(g_xy, pos_xyxy).max()) >= disjoint_iomin_thr
                        ):
                            continue
                        kept_gray.append(g)
                for b in kept_gray:
                    cf = float(b[4])
                    items.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), cf, CLS_SPATIAL_IGNORE])
                n_pos += len(pos)
                n_gray += len(kept_gray)
            else:
                raise ValueError(f"Unhandled operator: {op}")

        if not items:
            n_empty += 1
        pl_by_id[rid] = items

    return pl_by_id, use_float_cls, {
        "n_pos_boxes": n_pos,
        "n_gray_boxes": n_gray,
        "n_empty_unlabeled_images": n_empty,
    }


def make_fmap_anchors(
    imgsz: int = 640,
    strides: tuple[int, ...] = (8, 16, 32),
    grid_cell_offset: float = 0.5,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate multi-scale FPN anchor grid centers (in stride units) and stride tensor.

    At imgsz=640 with strides=(8, 16, 32), produces 80*80 + 40*40 + 20*20 = 8,400 anchors.
    """
    anchor_pts = []
    stride_vals = []
    for s in strides:
        gh = imgsz // s
        gw = imgsz // s
        sy = torch.arange(gh, device=device, dtype=dtype) + grid_cell_offset
        sx = torch.arange(gw, device=device, dtype=dtype) + grid_cell_offset
        gy, gx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_pts.append(torch.stack((gx, gy), dim=-1).reshape(-1, 2))
        stride_vals.append(torch.full((gh * gw, 1), float(s), device=device, dtype=dtype))
    return torch.cat(anchor_pts, dim=0), torch.cat(stride_vals, dim=0)


def build_guarded_spatial_ignore_mask(
    anchor_xy_px: torch.Tensor,
    stride_1d: torch.Tensor,
    gt_bboxes_xyxy: torch.Tensor,
    pos_mask_gt: torch.Tensor,
    ign_mask_gt: torch.Tensor,
    fg_bool: torch.Tensor,
    guard_stride_mult: float | None = 0.5,
    guard_inclusive: bool = True,
    guard_eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Build classification BCE loss mask with optional 0.5 * stride positive-border guard.

    Mathematical definition (Section 4.2):
      Omega_ign_raw(a) = 1[ a in union_{g in B^ign} interior(g) ]
      G_guard(a)       = 1[ a in union_{p in B^+} [x1_p - m_a, x2_p + m_a] x [y1_p - m_a, y2_p + m_a] ]
                         where m_a = guard_stride_mult * stride(a) (+ guard_eps if guard_inclusive)
      Omega_ign(a)     = Omega_ign_raw(a) AND (NOT G_guard(a))
      cls_mask(a)      = fg_bool(a) OR (NOT Omega_ign(a))

    Args:
        anchor_xy_px: Tensor of shape (A, 2) giving pixel coordinates of anchor centers.
        stride_1d: Tensor of shape (A,) or (A, 1) giving anchor strides in pixels.
        gt_bboxes_xyxy: Tensor of shape (B, G, 4) giving pixel-space [x1, y1, x2, y2] targets.
        pos_mask_gt: Boolean tensor of shape (B, G, 1) marking positive boxes B^+.
        ign_mask_gt: Boolean tensor of shape (B, G, 1) marking gray-zone ignore boxes B^ign.
        fg_bool: Boolean tensor of shape (B, A) marking TAL-assigned foreground anchors.
        guard_stride_mult: Positive border guard width in units of anchor stride (None disables guard).
        guard_inclusive: Use closed interval (with guard_eps tolerance) to protect exact border anchors.
        guard_eps: Floating-point tolerance for closed-interval border comparison.

    Returns:
        (cls_mask, stats) where cls_mask has shape (B, A) (True = keep BCE loss, False = exempt).
    """
    pos_b = pos_mask_gt.bool()
    ign_b = ign_mask_gt.bool()
    fg_b = fg_bool.bool()

    if ign_b.any():
        ax = anchor_xy_px[:, 0].view(1, 1, -1)
        ay = anchor_xy_px[:, 1].view(1, 1, -1)
        st = stride_1d.reshape(-1).view(1, 1, -1)
        x1, y1, x2, y2 = [gt_bboxes_xyxy[..., k].unsqueeze(-1) for k in range(4)]
        eps = 1e-9

        inside_ign = ign_b & (ax > x1 + eps) & (ax < x2 - eps) & (ay > y1 + eps) & (ay < y2 - eps)
        in_ign_raw = inside_ign.any(dim=1)  # (B, A)

        if pos_b.any():
            in_pos_strict = (
                pos_b & (ax > x1 + eps) & (ax < x2 - eps) & (ay > y1 + eps) & (ay < y2 - eps)
            ).any(dim=1)
        else:
            in_pos_strict = torch.zeros_like(fg_b)

        if guard_stride_mult is not None and pos_b.any():
            margin = st * float(guard_stride_mult)
            if guard_inclusive:
                in_pos_guard = (
                    pos_b
                    & (ax >= x1 - margin - guard_eps)
                    & (ax <= x2 + margin + guard_eps)
                    & (ay >= y1 - margin - guard_eps)
                    & (ay <= y2 + margin + guard_eps)
                ).any(dim=1)
            else:
                in_pos_guard = (
                    pos_b
                    & (ax > x1 - margin)
                    & (ax < x2 + margin)
                    & (ay > y1 - margin)
                    & (ay < y2 + margin)
                ).any(dim=1)
            n_blocked = int((in_ign_raw & in_pos_guard).sum().item())
            n_blocked_non_fg = int(((~fg_b) & in_ign_raw & in_pos_guard).sum().item())
            in_ign_eff = in_ign_raw & (~in_pos_guard)
        else:
            n_blocked = 0
            n_blocked_non_fg = 0
            in_ign_eff = in_ign_raw
    else:
        n_blocked = 0
        n_blocked_non_fg = 0
        in_ign_raw = torch.zeros_like(fg_b)
        in_pos_strict = torch.zeros_like(fg_b)
        in_ign_eff = torch.zeros_like(fg_b)

    cls_mask = fg_b | (~in_ign_eff)
    stats = {
        "n_pos_boxes": int(pos_b.sum().item()),
        "n_ign_boxes": int(ign_b.sum().item()),
        "n_fg_anchors": int(fg_b.sum().item()),
        "n_ign_exempt_anchors": int(((~fg_b) & in_ign_eff).sum().item()),
        "n_ign_blocked_by_pos_guard": n_blocked,
        "n_ign_blocked_by_pos_guard_non_fg": n_blocked_non_fg,
        "n_pos_box_non_fg_in_ign_raw": int(((~fg_b) & in_pos_strict & in_ign_raw).sum().item()),
        "n_pos_box_non_fg_exempt_final": int(((~fg_b) & in_pos_strict & in_ign_eff).sum().item()),
        "n_pos_slots_masked_by_ign": int((fg_b & (~cls_mask)).sum().item()),
        "n_bg_anchors": int(((~fg_b) & (~in_ign_eff)).sum().item()),
    }
    return cls_mask, stats


def pairwise_ciou_torch(boxes1_xyxy: torch.Tensor, boxes2_xyxy: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Elementwise Complete IoU (CIoU) between two aligned tensors of shape (..., 4)."""
    b1_x1, b1_y1, b1_x2, b1_y2 = boxes1_xyxy.unbind(-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = boxes2_xyxy.unbind(-1)
    w1, h1 = (b1_x2 - b1_x1).clamp(min=eps), (b1_y2 - b1_y1).clamp(min=eps)
    w2, h2 = (b2_x2 - b2_x1).clamp(min=eps), (b2_y2 - b2_y1).clamp(min=eps)

    inter_w = (torch.minimum(b1_x2, b2_x2) - torch.maximum(b1_x1, b2_x1)).clamp(min=0.0)
    inter_h = (torch.minimum(b1_y2, b2_y2) - torch.maximum(b1_y1, b2_y1)).clamp(min=0.0)
    inter = inter_w * inter_h
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    cw = (torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)).clamp(min=eps)
    ch = (torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)).clamp(min=eps)
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) + (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)) / 4.0
    v = (4.0 / (torch.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + 1.0 + eps)
    return iou - (rho2 / c2 + v * alpha)


class TaskAlignedAssignerTorch(nn.Module):
    """Pure-PyTorch single/multi-class Task Aligned Learning (TAL) label assigner (Feng et al., ICCV 2021)."""

    def __init__(self, topk: int = 10, num_classes: int = 1, alpha: float = 0.5, beta: float = 6.0, eps: float = 1e-9):
        super().__init__()
        self.topk = int(topk)
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)

    @torch.no_grad()
    def forward(
        self,
        pd_scores: torch.Tensor,
        pd_bboxes: torch.Tensor,
        anc_points: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_bboxes: torch.Tensor,
        mask_gt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_anc, _ = pd_scores.shape
        n_max_boxes = gt_bboxes.shape[1]
        if n_max_boxes == 0:
            dev = pd_bboxes.device
            return (
                torch.full((bsz, n_anc), self.num_classes, device=dev, dtype=torch.long),
                torch.zeros_like(pd_bboxes),
                torch.zeros_like(pd_scores),
                torch.zeros((bsz, n_anc), device=dev, dtype=torch.bool),
                torch.zeros((bsz, n_anc), device=dev, dtype=torch.long),
            )

        # 1. Anchor centers strictly inside GT boxes
        ax, ay = anc_points[:, 0].view(1, 1, -1), anc_points[:, 1].view(1, 1, -1)
        x1, y1, x2, y2 = [gt_bboxes[..., k].unsqueeze(-1) for k in range(4)]
        mask_in_gts = (ax > x1 + self.eps) & (ax < x2 - self.eps) & (ay > y1 + self.eps) & (ay < y2 - self.eps)

        # 2. Pairwise alignment metric t = s^alpha * u^beta
        gt_expand = gt_bboxes.unsqueeze(2).expand(bsz, n_max_boxes, n_anc, 4)
        pd_expand = pd_bboxes.unsqueeze(1).expand(bsz, n_max_boxes, n_anc, 4)
        ix1 = torch.maximum(gt_expand[..., 0], pd_expand[..., 0])
        iy1 = torch.maximum(gt_expand[..., 1], pd_expand[..., 1])
        ix2 = torch.minimum(gt_expand[..., 2], pd_expand[..., 2])
        iy2 = torch.minimum(gt_expand[..., 3], pd_expand[..., 3])
        inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
        area_g = ((gt_expand[..., 2] - gt_expand[..., 0]).clamp(min=0.0) * (gt_expand[..., 3] - gt_expand[..., 1]).clamp(min=0.0))
        area_p = ((pd_expand[..., 2] - pd_expand[..., 0]).clamp(min=0.0) * (pd_expand[..., 3] - pd_expand[..., 1]).clamp(min=0.0))
        overlaps = inter / (area_g + area_p - inter + self.eps)

        ind_b = torch.arange(bsz, device=pd_scores.device).view(-1, 1).expand(bsz, n_max_boxes)
        ind_c = gt_labels.long().squeeze(-1).clamp(0, self.num_classes - 1)
        bbox_scores = pd_scores[ind_b, :, ind_c]  # (B, G, A)
        align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)

        valid_mask = mask_in_gts & mask_gt.bool()
        masked_metric = torch.where(valid_mask, align_metric, torch.zeros_like(align_metric))
        k_eff = min(self.topk, n_anc)
        topk_metrics, topk_idxs = torch.topk(masked_metric, k_eff, dim=-1, largest=True)
        topk_mask = (topk_metrics.max(dim=-1, keepdim=True)[0] > self.eps).expand_as(topk_idxs)
        topk_idxs = torch.where(topk_mask, topk_idxs, torch.zeros_like(topk_idxs))

        count_tensor = torch.zeros((bsz, n_max_boxes, n_anc), dtype=torch.int32, device=pd_scores.device)
        ones = torch.ones_like(topk_idxs[:, :, :1], dtype=torch.int32)
        for k in range(k_eff):
            count_tensor.scatter_add_(-1, topk_idxs[:, :, k : k + 1], ones)
        count_tensor.masked_fill_(~topk_mask[:, :, :1].expand_as(count_tensor), 0)
        mask_pos = (count_tensor > 0) & valid_mask

        # Resolve multi-GT conflict on the same anchor via highest IoU
        fg_multi = mask_pos.sum(dim=1) > 1
        if fg_multi.any():
            max_overlaps_idx = overlaps.argmax(dim=1)  # (B, A)
            is_max_ov = torch.zeros_like(mask_pos)
            is_max_ov.scatter_(1, max_overlaps_idx.unsqueeze(1), True)
            mask_pos = torch.where(fg_multi.unsqueeze(1).expand_as(mask_pos), is_max_ov & mask_pos, mask_pos)

        fg_mask = mask_pos.sum(dim=1) > 0  # (B, A)
        target_gt_idx = mask_pos.float().argmax(dim=1)  # (B, A)

        batch_ind = torch.arange(bsz, device=pd_scores.device).unsqueeze(-1)
        target_labels = gt_labels.long().squeeze(-1)[batch_ind, target_gt_idx]
        target_bboxes = gt_bboxes[batch_ind, target_gt_idx]
        target_labels = torch.where(fg_mask, target_labels, torch.full_like(target_labels, self.num_classes))

        # Normalized alignment target scores t_j
        align_pos = align_metric * mask_pos.float()
        pos_align_max = align_pos.amax(dim=-1, keepdim=True)
        pos_overlaps_max = (overlaps * mask_pos.float()).amax(dim=-1, keepdim=True)
        norm_align = ((align_pos * pos_overlaps_max) / (pos_align_max + self.eps)).amax(dim=1).unsqueeze(-1)  # (B, A, 1)

        one_hot = F.one_hot(target_labels.clamp(0, self.num_classes), self.num_classes + 1)[..., :-1].to(pd_scores.dtype)
        target_scores = one_hot * norm_align.to(pd_scores.dtype)
        return target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx


class _RollingSha256:
    """Pickle- and deepcopy-safe rolling SHA256 accumulator for nn.Module loss criteria.

    Raw C-extension `_hashlib.HASH` instances raise `TypeError: cannot pickle '_hashlib.HASH' object`
    whenever PyTorch or Ultralytics deepcopies a model whose `.criterion` attribute is attached.
    """

    def __init__(self, initial: bytes = b"") -> None:
        self._buf = bytearray(initial)

    def update(self, data: bytes) -> None:
        self._buf.extend(data)

    def hexdigest(self) -> str:
        return hashlib.sha256(bytes(self._buf)).hexdigest()


def _summarize_telemetry_dict(telem: dict[str, Any], denom_ratios: list[float]) -> dict[str, Any]:
    """Summarize full-stream TAL denominator ratios, masses, and probe hijack rates."""
    dr = np.asarray(denom_ratios, dtype=np.float64) if denom_ratios else np.ones(1, dtype=np.float64)
    nb = max(int(telem["n_batches"]), 1)
    nfg = max(int(telem["n_fg_total"]), 1)
    npw = max(int(telem["probe_n_fg_pos_without_gray"]), 1)
    nba = max(int(telem["probe_n_pos_boxes_active"]), 1)
    return {
        **telem,
        "zero_gray_fg_slot_share": round(telem["n_fg_zero_gray"] / nfg, 6),
        "hard1_fg_slot_share": round(telem["n_fg_hard1"] / nfg, 6),
        "soft_fg_slot_share": round(telem["n_fg_soft"] / nfg, 6),
        "mean_target_scores_all_per_batch": round(telem["sum_target_scores_all"] / nb, 4),
        "mean_target_scores_active_per_batch": round(telem["sum_target_scores_active"] / nb, 4),
        "mean_weighted_box_dfl_mass_per_batch": round(telem["sum_weighted_box_dfl_mass"] / nb, 4),
        "mean_unweighted_bg_bce_per_batch": round(telem["sum_unweighted_bg_bce"] / nb, 4),
        "mean_eff_neg_bce_per_denom_per_batch": round(telem["sum_eff_neg_bce_per_denom"] / nb, 6),
        "mean_loss_box_scaled": round(telem["sum_loss_box_scaled"] / nb, 6),
        "mean_loss_cls_scaled": round(telem["sum_loss_cls_scaled"] / nb, 6),
        "mean_loss_dfl_scaled": round(telem["sum_loss_dfl_scaled"] / nb, 6),
        "denom_ratio_mean": round(float(dr.mean()), 6),
        "denom_ratio_p95": round(float(np.percentile(dr, 95.0)), 6),
        "denom_ratio_max": round(float(dr.max()), 6),
        "denom_ratio_frac_gt_2_0x": round(float((dr > 2.0).mean()), 6),
        "pos_slot_hijack_rate": round(telem["probe_n_pos_anchors_hijacked_by_gray"] / npw, 6),
        "pos_anchor_loss_rate": round(telem["probe_n_pos_anchors_lost"] / npw, 6),
        "pos_box_starved_rate": round(telem["probe_n_pos_boxes_starved"] / nba, 6),
    }


class ALDLossV2(nn.Module):
    """Live-telemetry pseudo-label detection loss (Hard-Dedup / W / Z / ALD-Official / ALD-Local)
    and guarded spatial-ignore loss (I / I-Guard / I-Disjoint).

    Tracks exact full-stream TAL denominators:
      - S_all = sum_j t_j                   (official full assigned target-score denominator)
      - S_act = sum_j 1[w_j > 0] * t_j      (active-masked positive target-score denominator)
      - S_w   = sum_j w_j * t_j             (unnormalized TAL-weighted foreground regression mass)
      - r_denom = max(S_all, 1) / max(S_act, 1)
    and executes the RNG-preserving dual-path counterfactual positive-slot hijack probe.
    """

    def __init__(
        self,
        operator: str = "ald_official",
        reg_max: int = 16,
        strides: tuple[int, ...] = (8, 16, 32),
        hyp_box: float = 7.5,
        hyp_cls: float = 0.5,
        hyp_dfl: float = 1.5,
        collect_telemetry: bool = True,
        probe_batches: tuple[int, ...] = (0, 65),
        audit_epochs: tuple[int, ...] = (0, 10, 19),
    ):
        super().__init__()
        self.operator = resolve_operator_code(operator)
        self.reg_max = int(reg_max)
        self.strides = tuple(int(s) for s in strides)
        self.hyp_box = float(hyp_box)
        self.hyp_cls = float(hyp_cls)
        self.hyp_dfl = float(hyp_dfl)
        self.collect_telemetry = bool(collect_telemetry)
        self.probe_batches = tuple(int(b) for b in probe_batches)
        self.audit_epochs = tuple(int(e) for e in audit_epochs)

        self.use_ald = self.operator in ("ald_official", "ald_local", "W", "Z")
        self.use_spatial_ignore = self.operator in ("I", "I_guard05s", "I_disjoint")
        self.official_denom = self.operator != "ald_local"
        self.guard_stride_mult = 0.5 if self.operator == "I_guard05s" else None
        self.guard_inclusive = self.operator == "I_guard05s"

        self.assigner = TaskAlignedAssignerTorch(topk=10, num_classes=1, alpha=0.5, beta=6.0)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.register_buffer("proj", torch.arange(self.reg_max, dtype=torch.float32), persistent=False)

        self.cur_epoch: int = 0
        self.ep_batch_idx: int = 0
        self.n_forward_batches: int = 0
        self.batch_fingerprints: dict[str, dict[str, Any]] = {}
        self.rolling_batch_hash = _RollingSha256()
        self._denom_ratios: list[float] = []
        self.spatial_ignore_stats: dict[str, int] = {
            "n_calls": 0,
            "n_ign_entered_tal": 0,
            "n_pos_slots_masked_by_ign": 0,
            "n_pos_box_non_fg_in_ign_raw": 0,
            "n_pos_box_non_fg_exempt_final": 0,
            "n_ign_blocked_by_pos_guard_non_fg": 0,
            "n_ign_exempt_anchors": 0,
        }
        self.telem: dict[str, Any] = {
            "n_batches": 0,
            "n_fg_total": 0,
            "n_fg_hard1": 0,
            "n_fg_soft": 0,
            "n_fg_zero_gray": 0,
            "sum_target_scores_all": 0.0,
            "sum_target_scores_active": 0.0,
            "sum_weighted_box_dfl_mass": 0.0,
            "sum_unweighted_bg_bce": 0.0,
            "sum_eff_neg_bce_per_denom": 0.0,
            "sum_loss_box_scaled": 0.0,
            "sum_loss_cls_scaled": 0.0,
            "sum_loss_dfl_scaled": 0.0,
            "probe_n_calls": 0,
            "probe_n_fg_pos_without_gray": 0,
            "probe_n_pos_anchors_hijacked_by_gray": 0,
            "probe_n_pos_boxes_active": 0,
            "probe_n_pos_boxes_starved": 0,
            "probe_n_pos_anchors_lost": 0,
        }

    def _decode_bboxes(self, anchor_points: torch.Tensor, pred_distri: torch.Tensor) -> torch.Tensor:
        bsz, n_anc, ch = pred_distri.shape
        dist = pred_distri.view(bsz, n_anc, 4, ch // 4).softmax(dim=3)
        proj = self.proj.to(device=pred_distri.device, dtype=pred_distri.dtype)
        ltrb = torch.matmul(dist, proj)
        lt, rb = ltrb.chunk(2, dim=-1)
        x1y1 = anchor_points.unsqueeze(0) - lt
        x2y2 = anchor_points.unsqueeze(0) + rb
        return torch.cat((x1y1, x2y2), dim=-1)

    def _dfl_loss(self, pred_dist: torch.Tensor, target_ltrb: torch.Tensor) -> torch.Tensor:
        target_ltrb = target_ltrb.clamp_(0.0, self.reg_max - 1.0 - 0.01)
        tl = target_ltrb.long()
        tr = tl + 1
        wl = tr.to(pred_dist.dtype) - target_ltrb
        wr = 1.0 - wl
        ce_l = F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape)
        ce_r = F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape)
        return (ce_l * wl + ce_r * wr).mean(dim=-1, keepdim=True)

    def _preprocess_targets(self, batch: dict[str, Any], bsz: int, imgsz: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        b_idx = batch["batch_idx"].to(device=device, dtype=dtype).view(-1, 1)
        b_cls = batch["cls"].to(device=device, dtype=dtype).view(-1, 1)
        b_box = batch["bboxes"].to(device=device, dtype=dtype).view(-1, 4)
        if b_idx.numel() == 0:
            return torch.zeros((bsz, 0, 1), device=device, dtype=dtype), torch.zeros((bsz, 0, 4), device=device, dtype=dtype)
        counts = torch.bincount(b_idx.long().view(-1), minlength=bsz)
        max_g = int(counts.max().item())
        out_cls = torch.zeros((bsz, max_g, 1), device=device, dtype=dtype)
        out_box = torch.zeros((bsz, max_g, 4), device=device, dtype=dtype)
        cx, cy, bw, bh = b_box.unbind(-1)
        xyxy = torch.stack(((cx - 0.5 * bw) * imgsz, (cy - 0.5 * bh) * imgsz, (cx + 0.5 * bw) * imgsz, (cy + 0.5 * bh) * imgsz), dim=-1)
        for bi in range(bsz):
            sel = (b_idx.view(-1) == bi)
            k = int(sel.sum().item())
            if k > 0:
                out_cls[bi, :k] = b_cls[sel]
                out_box[bi, :k] = xyxy[sel]
        return out_cls, out_box

    def forward(
        self,
        pred_distri_bca: torch.Tensor,
        pred_scores_bna: torch.Tensor,
        batch: dict[str, Any],
        imgsz: int = 640,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute [box_loss, cls_loss, dfl_loss] for a mini-batch of raw anchor predictions.

        Args:
            pred_distri_bca: Raw DFL distribution logits of shape (B, 4 * reg_max, A).
            pred_scores_bna: Raw class logits of shape (B, nc, A).
            batch: Dict with 'batch_idx', 'cls', 'bboxes' (normalized cxcywh), and optional 'im_file'/'img'.
            imgsz: Square input canvas size in pixels (default 640).
        """
        device = pred_scores_bna.device
        dtype = pred_scores_bna.dtype
        pred_distri = pred_distri_bca.permute(0, 2, 1).contiguous()  # (B, A, 4*reg_max)
        pred_scores = pred_scores_bna.permute(0, 2, 1).contiguous()  # (B, A, nc)
        bsz, n_anc, _ = pred_scores.shape

        if torch.is_grad_enabled() and "im_file" in batch and "img" in batch:
            ep = int(self.cur_epoch)
            bi = int(self.ep_batch_idx)
            files = [os.path.basename(str(p)) for p in batch["im_file"]]
            if bi == 0 and ep in self.audit_epochs:
                img_bytes = batch["img"].detach().cpu().contiguous().numpy().tobytes()
                self.batch_fingerprints[f"ep{ep}_b0"] = {
                    "im_files_basenames": files,
                    "img_sha256": hashlib.sha256(img_bytes).hexdigest()[:16],
                    "img_shape": list(batch["img"].shape),
                }
            self.rolling_batch_hash.update((f"{ep}:{bi}:" + "|".join(files) + "\n").encode("utf-8"))
            self.n_forward_batches += 1

        anchor_points, stride_tensor = make_fmap_anchors(imgsz=imgsz, strides=self.strides, device=device, dtype=dtype)
        assert anchor_points.shape[0] == n_anc, f"Anchor count mismatch: {anchor_points.shape[0]} vs {n_anc}"

        gt_cls_enc, gt_bboxes = self._preprocess_targets(batch, bsz=bsz, imgsz=imgsz, device=device, dtype=dtype)
        mask_valid = gt_bboxes.sum(dim=2, keepdim=True) > 0.0
        pred_bboxes = self._decode_bboxes(anchor_points, pred_distri)

        loss = torch.zeros(3, device=device, dtype=dtype)

        if self.use_spatial_ignore:
            is_ign = mask_valid & (gt_cls_enc > 0.75)
            pos_mask_gt = mask_valid & (~is_ign)
            gt_bboxes_pos = torch.where(pos_mask_gt, gt_bboxes, torch.zeros_like(gt_bboxes))
            gt_labels_pos = torch.zeros_like(gt_cls_enc)

            _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
                pred_scores.detach().sigmoid(),
                (pred_bboxes.detach() * stride_tensor).to(gt_bboxes.dtype),
                anchor_points * stride_tensor,
                gt_labels_pos,
                gt_bboxes_pos,
                pos_mask_gt,
            )
            fg_bool = fg_mask.bool()
            n_leak = int((torch.gather(is_ign.squeeze(-1), 1, target_gt_idx) & fg_bool).sum().item()) if (is_ign.any() and fg_bool.any()) else 0
            cls_mask, sp_stats = build_guarded_spatial_ignore_mask(
                anchor_xy_px=anchor_points * stride_tensor,
                stride_1d=stride_tensor.squeeze(-1),
                gt_bboxes_xyxy=gt_bboxes,
                pos_mask_gt=pos_mask_gt,
                ign_mask_gt=is_ign,
                fg_bool=fg_bool,
                guard_stride_mult=self.guard_stride_mult,
                guard_inclusive=self.guard_inclusive,
            )
            with torch.no_grad():
                self.spatial_ignore_stats["n_calls"] += 1
                self.spatial_ignore_stats["n_ign_entered_tal"] += n_leak
                for k in (
                    "n_pos_slots_masked_by_ign",
                    "n_pos_box_non_fg_in_ign_raw",
                    "n_pos_box_non_fg_exempt_final",
                    "n_ign_blocked_by_pos_guard_non_fg",
                    "n_ign_exempt_anchors",
                ):
                    self.spatial_ignore_stats[k] += sp_stats[k]

            target_scores_sum = torch.clamp(target_scores.sum(), min=1.0)
            bce_raw = self.bce(pred_scores, target_scores.to(dtype))
            loss[1] = (bce_raw * cls_mask.unsqueeze(-1).to(dtype)).sum() / target_scores_sum
            anchor_w = torch.ones((bsz, n_anc), device=device, dtype=dtype)
            fg_mask_box = fg_bool
            box_weights = target_scores.sum(dim=-1)[fg_mask_box].unsqueeze(-1)
        else:
            if self.use_ald:
                gt_w = decode_ald_weight(gt_cls_enc)
                gt_labels = torch.zeros_like(gt_cls_enc)
            else:
                gt_w = torch.ones_like(gt_cls_enc)
                gt_labels = gt_cls_enc

            _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
                pred_scores.detach().sigmoid(),
                (pred_bboxes.detach() * stride_tensor).to(gt_bboxes.dtype),
                anchor_points * stride_tensor,
                gt_labels,
                gt_bboxes,
                mask_valid,
            )
            fg_bool = fg_mask.bool()
            if self.use_ald:
                if gt_w.shape[1] > 0:
                    fg_w = torch.gather(gt_w.squeeze(-1), 1, target_gt_idx).to(dtype)
                    anchor_w = torch.where(fg_bool, fg_w, torch.ones_like(fg_w))
                else:
                    anchor_w = torch.ones((bsz, n_anc), device=device, dtype=dtype)
                active_mask = (anchor_w > 1e-6).unsqueeze(-1)
                denom_all = torch.clamp(target_scores.sum(), min=1.0)
                denom_act = torch.clamp((target_scores * active_mask).sum(), min=1.0)
                target_scores_sum = denom_all if self.official_denom else denom_act
                bce_raw = self.bce(pred_scores, target_scores.to(dtype))
                loss[1] = (bce_raw * anchor_w.unsqueeze(-1)).sum() / target_scores_sum
                fg_mask_box = fg_bool & (anchor_w > 1e-6)
                box_weights = (target_scores * anchor_w.unsqueeze(-1)).sum(dim=-1)[fg_mask_box].unsqueeze(-1)
            else:
                anchor_w = torch.ones((bsz, n_anc), device=device, dtype=dtype)
                target_scores_sum = torch.clamp(target_scores.sum(), min=1.0)
                bce_raw = self.bce(pred_scores, target_scores.to(dtype))
                loss[1] = bce_raw.sum() / target_scores_sum
                fg_mask_box = fg_bool
                box_weights = target_scores.sum(dim=-1)[fg_mask_box].unsqueeze(-1)

        if fg_mask_box.any():
            target_bboxes_s = target_bboxes / stride_tensor
            ciou = pairwise_ciou_torch(pred_bboxes[fg_mask_box], target_bboxes_s[fg_mask_box]).unsqueeze(-1)
            loss[0] = ((1.0 - ciou) * box_weights).sum() / target_scores_sum

            anc_fg = anchor_points.unsqueeze(0).expand(bsz, n_anc, 2)[fg_mask_box]
            tgt_fg = target_bboxes_s[fg_mask_box]
            target_ltrb = torch.cat((anc_fg - tgt_fg[:, :2], tgt_fg[:, 2:] - anc_fg), dim=-1)
            dfl_val = self._dfl_loss(pred_distri[fg_mask_box].view(-1, self.reg_max), target_ltrb)
            loss[2] = (dfl_val * box_weights).sum() / target_scores_sum

        loss[0] = loss[0] * self.hyp_box
        loss[1] = loss[1] * self.hyp_cls
        loss[2] = loss[2] * self.hyp_dfl

        if self.collect_telemetry and (not self.use_spatial_ignore) and torch.is_grad_enabled():
            with torch.no_grad():
                bi = int(self.ep_batch_idx)
                ts_all = float(target_scores.detach().float().sum().item())
                if self.use_ald:
                    act_f = (anchor_w > 1e-6).unsqueeze(-1).float()
                    ts_act = float((target_scores.detach().float() * act_f).sum().item())
                    s_w = float((target_scores.detach().float() * anchor_w.detach().unsqueeze(-1).float() * fg_bool.unsqueeze(-1).float()).sum().item())
                else:
                    ts_act = ts_all
                    s_w = float((target_scores.detach().float() * fg_bool.unsqueeze(-1).float()).sum().item())

                bg_bce = float((bce_raw.detach().float() * (~fg_bool).unsqueeze(-1).float()).sum().item())
                denom_val = float(target_scores_sum.detach().item())
                d_ratio = float(max(ts_all, 1.0) / max(ts_act, 1.0))

                self.telem["n_batches"] += 1
                self.telem["n_fg_total"] += int(fg_bool.sum().item())
                self.telem["n_fg_hard1"] += int((fg_bool & (anchor_w > 0.999)).sum().item())
                self.telem["n_fg_soft"] += int((fg_bool & (anchor_w > 1e-6) & (anchor_w <= 0.999)).sum().item())
                self.telem["n_fg_zero_gray"] += int((fg_bool & (anchor_w <= 1e-6)).sum().item())
                self.telem["sum_target_scores_all"] += ts_all
                self.telem["sum_target_scores_active"] += ts_act
                self.telem["sum_weighted_box_dfl_mass"] += s_w
                self.telem["sum_unweighted_bg_bce"] += bg_bce
                self.telem["sum_eff_neg_bce_per_denom"] += bg_bce / max(denom_val, 1.0)
                self.telem["sum_loss_box_scaled"] += float(loss[0].detach().item())
                self.telem["sum_loss_cls_scaled"] += float(loss[1].detach().item())
                self.telem["sum_loss_dfl_scaled"] += float(loss[2].detach().item())
                self._denom_ratios.append(d_ratio)

                # Dual-path counterfactual TAL positive-slot hijack probe (RNG-preserving)
                if self.use_ald and bi in self.probe_batches and gt_w.shape[1] > 0:
                    py_rng = random.getstate()
                    np_rng = np.random.get_state()
                    th_rng = torch.random.get_rng_state()
                    cu_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                    try:
                        mask_gt_pos = (mask_valid & (gt_w > 1e-6)).to(mask_valid.dtype)
                        _, _, _, fg_pos, gt_idx_pos = self.assigner(
                            pred_scores.detach().sigmoid(),
                            (pred_bboxes.detach() * stride_tensor).to(gt_bboxes.dtype),
                            anchor_points * stride_tensor,
                            gt_labels,
                            gt_bboxes,
                            mask_gt_pos,
                        )
                        fg_pos_b = fg_pos.bool()
                        n_pos_wo = int(fg_pos_b.sum().item())
                        n_hijack = int((fg_pos_b & fg_bool & (anchor_w <= 1e-6)).sum().item())
                        pos_act = mask_gt_pos.bool().squeeze(-1)
                        n_boxes_act = int(pos_act.sum().item())
                        n_starved = 0
                        n_anc_lost = 0
                        g_cnt = gt_w.shape[1]
                        for b_i in range(bsz):
                            act_g = torch.nonzero(pos_act[b_i], as_tuple=False).flatten()
                            if len(act_g) == 0:
                                continue
                            cnt_wo = torch.bincount(gt_idx_pos[b_i][fg_pos_b[b_i]], minlength=g_cnt)
                            cnt_w = torch.bincount(target_gt_idx[b_i][fg_bool[b_i]], minlength=g_cnt)
                            wo_sel, w_sel = cnt_wo[act_g], cnt_w[act_g]
                            n_starved += int(((wo_sel > 0) & (w_sel == 0)).sum().item())
                            n_anc_lost += int((wo_sel - w_sel).clamp(min=0).sum().item())

                        self.telem["probe_n_calls"] += 1
                        self.telem["probe_n_fg_pos_without_gray"] += n_pos_wo
                        self.telem["probe_n_pos_anchors_hijacked_by_gray"] += n_hijack
                        self.telem["probe_n_pos_boxes_active"] += n_boxes_act
                        self.telem["probe_n_pos_boxes_starved"] += n_starved
                        self.telem["probe_n_pos_anchors_lost"] += n_anc_lost
                    finally:
                        random.setstate(py_rng)
                        np.random.set_state(np_rng)
                        torch.random.set_rng_state(th_rng)
                        if cu_rng is not None:
                            torch.cuda.set_rng_state_all(cu_rng)

        if torch.is_grad_enabled():
            self.ep_batch_idx += 1

        aux = {
            "fg_bool": fg_bool,
            "target_gt_idx": target_gt_idx,
            "target_scores": target_scores,
            "anchor_points": anchor_points,
            "stride_tensor": stride_tensor,
        }
        return loss, aux

    def finalize_telemetry(self) -> dict[str, Any]:
        """Summarize full-stream TAL denominator ratios, masses, and probe hijack rates."""
        return _summarize_telemetry_dict(self.telem, self._denom_ratios)


def make_ultralytics_criterion(model: Any, operator: str, collect_telemetry: bool = True) -> Any:
    """Create an Ultralytics v8DetectionLoss / E2ELoss criterion bound to a live YOLO model.

    Requires `ultralytics>=8.4.7` to be installed (used during full GPU training in Quickstart B).
    """
    from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
    from ultralytics.utils.tal import make_anchors

    op = resolve_operator_code(operator)
    use_ald = op in ("ald_official", "ald_local", "W", "Z")
    use_spatial_ign = op in ("I", "I_guard05s", "I_disjoint")
    official_denom = op != "ald_local"
    guard_mult = 0.5 if op == "I_guard05s" else None
    guard_inc = op == "I_guard05s"

    class UltralyticsOperatorLoss(v8DetectionLoss):
        def __init__(self, net: Any, tal_topk: int = 10, tal_topk2: int | None = None):
            super().__init__(net, tal_topk=tal_topk, tal_topk2=tal_topk2)
            self.operator = op
            self.cur_epoch = 0
            self.ep_batch_idx = 0
            self.n_forward_batches = 0
            self.batch_fingerprints: dict[str, dict[str, Any]] = {}
            self.rolling_batch_hash = _RollingSha256()
            self._denom_ratios: list[float] = []
            self.spatial_ignore_stats: dict[str, int] = {
                "n_calls": 0,
                "n_ign_entered_tal": 0,
                "n_pos_slots_masked_by_ign": 0,
                "n_pos_box_non_fg_in_ign_raw": 0,
                "n_pos_box_non_fg_exempt_final": 0,
                "n_ign_blocked_by_pos_guard_non_fg": 0,
                "n_ign_exempt_anchors": 0,
            }
            self.telem: dict[str, Any] = {
                "n_batches": 0,
                "n_fg_total": 0,
                "n_fg_hard1": 0,
                "n_fg_soft": 0,
                "n_fg_zero_gray": 0,
                "sum_target_scores_all": 0.0,
                "sum_target_scores_active": 0.0,
                "sum_weighted_box_dfl_mass": 0.0,
                "sum_unweighted_bg_bce": 0.0,
                "sum_eff_neg_bce_per_denom": 0.0,
                "sum_loss_box_scaled": 0.0,
                "sum_loss_cls_scaled": 0.0,
                "sum_loss_dfl_scaled": 0.0,
                "probe_n_calls": 0,
                "probe_n_fg_pos_without_gray": 0,
                "probe_n_pos_anchors_hijacked_by_gray": 0,
                "probe_n_pos_boxes_active": 0,
                "probe_n_pos_boxes_starved": 0,
                "probe_n_pos_anchors_lost": 0,
            }

        def get_assigned_targets_and_loss(self, preds: dict[str, Any], batch: dict[str, Any]):
            loss = torch.zeros(3, device=self.device)
            pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
            pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
            anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)
            dtype = pred_scores.dtype
            batch_size = pred_scores.shape[0]
            imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

            targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_cls_enc, gt_bboxes = targets.split((1, 4), 2)
            mask_valid = gt_bboxes.sum(2, keepdim=True) > 0.0
            pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

            if use_spatial_ign:
                is_ign = mask_valid & (gt_cls_enc > 0.75)
                pos_mask_gt = mask_valid & (~is_ign)
                gt_bboxes_pos = torch.where(pos_mask_gt, gt_bboxes, torch.zeros_like(gt_bboxes))
                gt_labels_pos = torch.zeros_like(gt_cls_enc)
                _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
                    pred_scores.detach().sigmoid(),
                    (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
                    anchor_points * stride_tensor,
                    gt_labels_pos,
                    gt_bboxes_pos,
                    pos_mask_gt,
                )
                fg_bool = fg_mask.bool()
                n_leak = int((torch.gather(is_ign.squeeze(-1), 1, target_gt_idx) & fg_bool).sum().item()) if (is_ign.any() and fg_bool.any()) else 0
                cls_mask, sp_stats = build_guarded_spatial_ignore_mask(
                    anchor_xy_px=anchor_points * stride_tensor,
                    stride_1d=stride_tensor.squeeze(-1),
                    gt_bboxes_xyxy=gt_bboxes,
                    pos_mask_gt=pos_mask_gt,
                    ign_mask_gt=is_ign,
                    fg_bool=fg_bool,
                    guard_stride_mult=guard_mult,
                    guard_inclusive=guard_inc,
                )
                with torch.no_grad():
                    self.spatial_ignore_stats["n_calls"] += 1
                    self.spatial_ignore_stats["n_ign_entered_tal"] += n_leak
                    for k in (
                        "n_pos_slots_masked_by_ign",
                        "n_pos_box_non_fg_in_ign_raw",
                        "n_pos_box_non_fg_exempt_final",
                        "n_ign_blocked_by_pos_guard_non_fg",
                        "n_ign_exempt_anchors",
                    ):
                        self.spatial_ignore_stats[k] += sp_stats[k]
                target_scores_sum = max(target_scores.sum(), 1)
                loss[1] = (self.bce(pred_scores, target_scores.to(dtype)) * cls_mask.unsqueeze(-1).to(dtype)).sum() / target_scores_sum
                if fg_bool.sum():
                    loss[0], loss[2] = self.bbox_loss(
                        pred_distri, pred_bboxes, anchor_points, target_bboxes / stride_tensor,
                        target_scores, target_scores_sum, fg_bool, imgsz, stride_tensor,
                    )
            else:
                gt_w = decode_ald_weight(gt_cls_enc) if use_ald else torch.ones_like(gt_cls_enc)
                gt_labels = torch.zeros_like(gt_cls_enc) if use_ald else gt_cls_enc
                _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
                    pred_scores.detach().sigmoid(),
                    (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
                    anchor_points * stride_tensor,
                    gt_labels,
                    gt_bboxes,
                    mask_valid,
                )
                fg_bool = fg_mask.bool()
                if use_ald:
                    if gt_w.shape[1] > 0:
                        fg_w = torch.gather(gt_w.squeeze(-1), 1, target_gt_idx).to(dtype)
                        anchor_w = torch.where(fg_bool, fg_w, torch.ones_like(fg_w))
                    else:
                        anchor_w = torch.ones((batch_size, pred_scores.shape[1]), device=self.device, dtype=dtype)
                    active_mask = (anchor_w > 1e-6).unsqueeze(-1)
                    denom_all = max(target_scores.sum(), 1)
                    denom_act = max((target_scores * active_mask).sum(), 1)
                    target_scores_sum = denom_all if official_denom else denom_act
                    bce_raw = self.bce(pred_scores, target_scores.to(dtype))
                    loss[1] = (bce_raw * anchor_w.unsqueeze(-1)).sum() / target_scores_sum
                    fg_mask_box = fg_bool & (anchor_w > 1e-6)
                    if fg_mask_box.any():
                        loss[0], loss[2] = self.bbox_loss(
                            pred_distri, pred_bboxes, anchor_points, target_bboxes / stride_tensor,
                            target_scores * anchor_w.unsqueeze(-1), target_scores_sum, fg_mask_box, imgsz, stride_tensor,
                        )
                else:
                    anchor_w = torch.ones((batch_size, pred_scores.shape[1]), device=self.device, dtype=dtype)
                    target_scores_sum = max(target_scores.sum(), 1)
                    bce_raw = self.bce(pred_scores, target_scores.to(dtype))
                    loss[1] = bce_raw.sum() / target_scores_sum
                    if fg_bool.sum():
                        loss[0], loss[2] = self.bbox_loss(
                            pred_distri, pred_bboxes, anchor_points, target_bboxes / stride_tensor,
                            target_scores, target_scores_sum, fg_bool, imgsz, stride_tensor,
                        )

            loss[0] *= self.hyp.box
            loss[1] *= self.hyp.cls
            loss[2] *= self.hyp.dfl

            if collect_telemetry and (not use_spatial_ign) and torch.is_grad_enabled():
                with torch.no_grad():
                    bi = int(self.ep_batch_idx)
                    ts_all = float(target_scores.detach().float().sum().item())
                    if use_ald:
                        act_f = (anchor_w > 1e-6).unsqueeze(-1).float()
                        ts_act = float((target_scores.detach().float() * act_f).sum().item())
                        s_w = float((target_scores.detach().float() * anchor_w.detach().unsqueeze(-1).float() * fg_bool.unsqueeze(-1).float()).sum().item())
                    else:
                        ts_act = ts_all
                        s_w = float((target_scores.detach().float() * fg_bool.unsqueeze(-1).float()).sum().item())
                    bg_bce = float((bce_raw.detach().float() * (~fg_bool).unsqueeze(-1).float()).sum().item())
                    denom_val = float(target_scores_sum.detach().item() if torch.is_tensor(target_scores_sum) else target_scores_sum)
                    self.telem["n_batches"] += 1
                    self.telem["n_fg_total"] += int(fg_bool.sum().item())
                    self.telem["n_fg_hard1"] += int((fg_bool & (anchor_w > 0.999)).sum().item())
                    self.telem["n_fg_soft"] += int((fg_bool & (anchor_w > 1e-6) & (anchor_w <= 0.999)).sum().item())
                    self.telem["n_fg_zero_gray"] += int((fg_bool & (anchor_w <= 1e-6)).sum().item())
                    self.telem["sum_target_scores_all"] += ts_all
                    self.telem["sum_target_scores_active"] += ts_act
                    self.telem["sum_weighted_box_dfl_mass"] += s_w
                    self.telem["sum_unweighted_bg_bce"] += bg_bce
                    self.telem["sum_eff_neg_bce_per_denom"] += bg_bce / max(denom_val, 1.0)
                    self.telem["sum_loss_box_scaled"] += float(loss[0].detach().item())
                    self.telem["sum_loss_cls_scaled"] += float(loss[1].detach().item())
                    self.telem["sum_loss_dfl_scaled"] += float(loss[2].detach().item())
                    self._denom_ratios.append(float(max(ts_all, 1.0) / max(ts_act, 1.0)))

                    if use_ald and bi in (0, 65) and gt_w.shape[1] > 0:
                        py_rng, np_rng, th_rng = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
                        cu_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                        try:
                            mask_gt_pos = mask_valid & (gt_w > 1e-6)
                            _, _, _, fg_pos, gt_idx_pos = self.assigner(
                                pred_scores.detach().sigmoid(),
                                (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
                                anchor_points * stride_tensor,
                                gt_labels,
                                gt_bboxes,
                                mask_gt_pos,
                            )
                            fg_pos_b = fg_pos.bool()
                            n_pos_wo = int(fg_pos_b.sum().item())
                            n_hijack = int((fg_pos_b & fg_bool & (anchor_w <= 1e-6)).sum().item())
                            pos_act = mask_gt_pos.bool().squeeze(-1)
                            n_boxes_act = int(pos_act.sum().item())
                            n_starved = 0
                            n_anc_lost = 0
                            g_cnt = gt_w.shape[1]
                            for b_i in range(batch_size):
                                act_g = torch.nonzero(pos_act[b_i], as_tuple=False).flatten()
                                if len(act_g) == 0:
                                    continue
                                cnt_wo = torch.bincount(gt_idx_pos[b_i][fg_pos_b[b_i]], minlength=g_cnt)
                                cnt_w = torch.bincount(target_gt_idx[b_i][fg_bool[b_i]], minlength=g_cnt)
                                wo_sel, w_sel = cnt_wo[act_g], cnt_w[act_g]
                                n_starved += int(((wo_sel > 0) & (w_sel == 0)).sum().item())
                                n_anc_lost += int((wo_sel - w_sel).clamp(min=0).sum().item())

                            self.telem["probe_n_calls"] += 1
                            self.telem["probe_n_fg_pos_without_gray"] += n_pos_wo
                            self.telem["probe_n_pos_anchors_hijacked_by_gray"] += n_hijack
                            self.telem["probe_n_pos_boxes_active"] += n_boxes_act
                            self.telem["probe_n_pos_boxes_starved"] += n_starved
                            self.telem["probe_n_pos_anchors_lost"] += n_anc_lost
                        finally:
                            random.setstate(py_rng)
                            np.random.set_state(np_rng)
                            torch.random.set_rng_state(th_rng)
                            if cu_rng is not None:
                                torch.cuda.set_rng_state_all(cu_rng)

            return (fg_bool, target_gt_idx, target_bboxes, anchor_points, stride_tensor), loss, loss.detach()

        def finalize_telemetry(self) -> dict[str, Any]:
            return _summarize_telemetry_dict(self.telem, self._denom_ratios)

        def __call__(self, preds: Any, batch: dict[str, Any]):
            if torch.is_grad_enabled() and "im_file" in batch and "img" in batch:
                ep, bi = int(self.cur_epoch), int(self.ep_batch_idx)
                files = [os.path.basename(str(p)) for p in batch["im_file"]]
                if bi == 0 and ep in (0, 10, 19):
                    img_bytes = batch["img"].detach().cpu().contiguous().numpy().tobytes()
                    self.batch_fingerprints[f"ep{ep}_b0"] = {
                        "im_files_basenames": files,
                        "img_sha256": hashlib.sha256(img_bytes).hexdigest()[:16],
                        "img_shape": list(batch["img"].shape),
                    }
                self.rolling_batch_hash.update((f"{ep}:{bi}:" + "|".join(files) + "\n").encode("utf-8"))
                self.n_forward_batches += 1
                res = super().__call__(preds, batch)
                self.ep_batch_idx = bi + 1
                return res
            return super().__call__(preds, batch)

    is_e2e = bool(getattr(model, "end2end", False) or getattr(model.model[-1], "end2end", False))
    if is_e2e:
        class UltralyticsOperatorE2ELoss(E2ELoss):
            def __init__(self, net: Any):
                super().__init__(net, loss_fn=UltralyticsOperatorLoss)

            @property
            def cur_epoch(self) -> int:
                return int(self.o2m.cur_epoch)

            @cur_epoch.setter
            def cur_epoch(self, val: int) -> None:
                self.o2m.cur_epoch = int(val)
                self.o2o.cur_epoch = int(val)

            @property
            def ep_batch_idx(self) -> int:
                return int(self.o2m.ep_batch_idx)

            @ep_batch_idx.setter
            def ep_batch_idx(self, val: int) -> None:
                self.o2m.ep_batch_idx = int(val)
                self.o2o.ep_batch_idx = int(val)

            @property
            def batch_fingerprints(self) -> dict[str, dict[str, Any]]:
                return self.o2m.batch_fingerprints

            @property
            def rolling_batch_hash(self) -> _RollingSha256:
                return self.o2m.rolling_batch_hash

            @property
            def n_forward_batches(self) -> int:
                return int(self.o2m.n_forward_batches)

            @property
            def spatial_ignore_stats(self) -> dict[str, int]:
                return self.o2m.spatial_ignore_stats

            @property
            def telem(self) -> dict[str, Any]:
                return self.o2m.telem

            @property
            def _denom_ratios(self) -> list[float]:
                return self.o2m._denom_ratios

            def finalize_telemetry(self) -> dict[str, Any]:
                return self.o2m.finalize_telemetry()

        return UltralyticsOperatorE2ELoss(model)
    return UltralyticsOperatorLoss(model)


def run_operator_self_tests(verbose: bool = True) -> dict[str, Any]:
    """Execute deterministic PyTorch tensor, autograd, TAL telemetry, deduplication,
    and closed-interval (236, 244) @ stride=8 positive-border guard unit tests.
    """
    # 1. Registry & weight codec lossless round-trip
    assert len(SUPERVISION_OPERATORS) == 9
    for w_val in (0.0, 0.25, 0.375, 0.5, 1.0):
        enc = encode_ald_cls(w_val)
        assert 0.0 <= enc <= 0.50
        dec = float(decode_ald_weight(torch.tensor([enc])).item())
        assert abs(dec - w_val) <= 1e-5, f"ALD weight round-trip error for {w_val}: got {dec}"

    # 2. Greedy self-deduplication & 9-operator pseudo-label generation test
    sample_preds = {
        "img_a": [
            [100.0, 100.0, 200.0, 200.0, 0.90],
            [105.0, 105.0, 202.0, 202.0, 0.72],  # IoU > 0.50 duplicate of box 0
            [300.0, 300.0, 380.0, 380.0, 0.40],  # Disjoint gray-zone box
            [110.0, 110.0, 190.0, 190.0, 0.32],  # Overlapping gray-zone box
        ],
        "img_empty": [],
    }
    unl_recs = [{"id": "img_a"}, {"id": "img_empty"}]
    ded50 = greedy_self_dedup([b for b in sample_preds["img_a"] if b[4] >= 0.50], iou_thr=0.50)
    assert len(ded50) == 1 and abs(float(ded50[0, 4]) - 0.90) < 1e-9

    pl_raw, _, st_raw = build_operator_pseudo_labels("Hard-Raw", unl_recs, sample_preds)
    pl_ded, _, st_ded = build_operator_pseudo_labels("Hard-Dedup", unl_recs, sample_preds)
    pl_ald, _, st_ald = build_operator_pseudo_labels("ALD-Official", unl_recs, sample_preds)
    pl_dis, _, st_dis = build_operator_pseudo_labels("Disjoint-Ignore (I-Disjoint)", unl_recs, sample_preds)
    pl_grd, _, st_grd = build_operator_pseudo_labels("Guarded-Ignore (I-Guard)", unl_recs, sample_preds)
    assert st_raw["n_pos_boxes"] == 2 and st_ded["n_pos_boxes"] == 1
    assert st_ald["n_pos_boxes"] == 1 and st_ald["n_gray_boxes"] == 1
    assert st_grd["n_pos_boxes"] == 1 and st_grd["n_gray_boxes"] == 1
    assert set(pl_raw.keys()) == {"img_a", "img_empty"} and pl_ded["img_empty"] == []
    assert st_dis["n_gray_boxes"] == 1

    # 3. ALDLossV2 live telemetry zero-perturbation & foreground regression mass attenuation test
    torch.manual_seed(20261208)
    bsz, reg_max = 2, 16
    anc_pts, _ = make_fmap_anchors(imgsz=640, strides=(8, 16, 32))
    n_anc = anc_pts.shape[0]
    assert n_anc == 8400

    raw_box_0 = torch.randn(bsz, 4 * reg_max, n_anc) * 0.15
    raw_cls_0 = torch.randn(bsz, 1, n_anc) * 0.15 - 2.0

    batch_ald = {
        "batch_idx": torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32),
        "cls": torch.tensor(
            [[encode_ald_cls(0.45)], [encode_ald_cls(0.0)], [encode_ald_cls(0.40)], [encode_ald_cls(0.0)]],
            dtype=torch.float32,
        ),
        "bboxes": torch.tensor(
            [
                [0.45, 0.45, 0.18, 0.18],
                [0.47, 0.47, 0.18, 0.18],  # Overlapping gray box for hijack probe
                [0.25, 0.25, 0.15, 0.15],
                [0.75, 0.75, 0.14, 0.14],
            ],
            dtype=torch.float32,
        ),
        "im_file": ["img0.jpg", "img1.jpg"],
        "img": torch.zeros(2, 3, 640, 640),
    }

    crit_notel = ALDLossV2(operator="ALD-Official", collect_telemetry=False)
    crit_tel = ALDLossV2(operator="ALD-Official", collect_telemetry=True)

    b_a = raw_box_0.clone().requires_grad_(True)
    s_a = raw_cls_0.clone().requires_grad_(True)
    la, _ = crit_notel(b_a, s_a, batch_ald)
    la.sum().backward()

    b_b = raw_box_0.clone().requires_grad_(True)
    s_b = raw_cls_0.clone().requires_grad_(True)
    lb, _ = crit_tel(b_b, s_b, batch_ald)
    lb.sum().backward()

    loss_diff = float((la.detach() - lb.detach()).abs().max().item())
    grad_box_diff = float((b_a.grad - b_b.grad).abs().max().item())
    grad_cls_diff = float((s_a.grad - s_b.grad).abs().max().item())
    assert loss_diff <= 1e-7 and grad_box_diff <= 1e-7 and grad_cls_diff <= 1e-7, (
        f"Telemetry perturbed forward/backward! loss_diff={loss_diff}, g_box={grad_box_diff}, g_cls={grad_cls_diff}"
    )
    tel_ald = crit_tel.finalize_telemetry()
    assert tel_ald["probe_n_calls"] == 1 and tel_ald["n_batches"] == 1
    assert tel_ald["probe_n_pos_boxes_active"] == 2
    assert tel_ald["mean_target_scores_all_per_batch"] >= tel_ald["mean_target_scores_active_per_batch"]
    assert tel_ald["mean_weighted_box_dfl_mass_per_batch"] < 0.55 * tel_ald["mean_target_scores_active_per_batch"]

    # Verify criterion deepcopy & pickle safety (prevents _hashlib.HASH crashes during checkpointing)
    crit_copied = copy.deepcopy(crit_tel)
    crit_unpickled = pickle.loads(pickle.dumps(crit_tel))
    assert crit_copied.rolling_batch_hash.hexdigest() == crit_tel.rolling_batch_hash.hexdigest()
    assert crit_unpickled.rolling_batch_hash.hexdigest() == crit_tel.rolling_batch_hash.hexdigest()

    # Compare ALD-Local denominator S_act vs ALD-Official denominator S_all on identical tensors
    crit_loc = ALDLossV2(operator="ALD-Local", collect_telemetry=True)
    lloc, _ = crit_loc(raw_box_0.clone().requires_grad_(True), raw_cls_0.clone().requires_grad_(True), batch_ald)
    if tel_ald["n_fg_zero_gray"] > 0:
        assert float(lloc[1].item()) > float(lb[1].item()), "Expected ALD-Local S_act < S_all to amplify cls loss"

    # 4. Closed-interval vs open-interval boundary anchor (236.0, 244.0) @ stride=8 unit test
    # Positive box [240, 240, 360, 360] -> 0.5 * stride (4.0 px) left border lies at x = 236.0!
    # Surrounding gray-zone ignore box [200, 200, 400, 400] covers (236.0, 244.0).
    anc_pts, st_t = make_fmap_anchors(imgsz=640, strides=(8, 16, 32))
    anc_xy = anc_pts * st_t
    st_1d = st_t.squeeze(-1)
    idx_236_244 = torch.where((st_1d == 8.0) & (anc_xy[:, 0] == 236.0) & (anc_xy[:, 1] == 244.0))[0]
    assert len(idx_236_244) == 1, "Failed to locate anchor (236.0, 244.0) at stride=8"
    k_border = int(idx_236_244[0].item())

    # 4-image mixed batch: img0=pure ignore, img1=pos [240,240,360,360] + overlapping ignore [200,200,400,400] + disjoint ignore,
    # img2=pure pos, img3=empty
    specs = [
        ([], [[120.0, 120.0, 300.0, 320.0]]),
        ([[240.0, 240.0, 360.0, 360.0]], [[200.0, 200.0, 400.0, 400.0], [40.0, 40.0, 140.0, 140.0]]),
        ([[100.0, 100.0, 220.0, 240.0]], []),
        ([], []),
    ]
    bf_i, bf_c, bf_b = [], [], []
    bp_i, bp_c, bp_b = [], [], []
    for bi, (pbs, ibs) in enumerate(specs):
        for x1, y1, x2, y2 in pbs:
            box_n = [(x1 + x2) / 1280.0, (y1 + y2) / 1280.0, (x2 - x1) / 640.0, (y2 - y1) / 640.0]
            bf_i.append(float(bi))
            bf_c.append(CLS_POS_STANDARD)
            bf_b.append(box_n)
            bp_i.append(float(bi))
            bp_c.append(CLS_POS_STANDARD)
            bp_b.append(box_n)
        for x1, y1, x2, y2 in ibs:
            box_n = [(x1 + x2) / 1280.0, (y1 + y2) / 1280.0, (x2 - x1) / 640.0, (y2 - y1) / 640.0]
            bf_i.append(float(bi))
            bf_c.append(CLS_SPATIAL_IGNORE)
            bf_b.append(box_n)

    batch_full = {
        "batch_idx": torch.tensor(bf_i, dtype=torch.float32),
        "cls": torch.tensor(bf_c, dtype=torch.float32).view(-1, 1),
        "bboxes": torch.tensor(bf_b, dtype=torch.float32).view(-1, 4),
    }
    batch_pos_only = {
        "batch_idx": torch.tensor(bp_i, dtype=torch.float32),
        "cls": torch.tensor(bp_c, dtype=torch.float32).view(-1, 1),
        "bboxes": torch.tensor(bp_b, dtype=torch.float32).view(-1, 4),
    }

    raw_b4 = torch.randn(4, 4 * reg_max, n_anc) * 0.1
    raw_s4 = torch.randn(4, 1, n_anc) * 0.1 - 1.5

    # Baseline without gray-zone boxes
    crit_closed = ALDLossV2(operator="Guarded-Ignore (I-Guard)")
    b_base, s_base = raw_b4.clone().requires_grad_(True), raw_s4.clone().requires_grad_(True)
    l_base, _ = crit_closed(b_base, s_base, batch_pos_only)
    l_base.sum().backward()

    # Closed-interval 0.5*stride guard (I-Guard)
    crit_closed = ALDLossV2(operator="Guarded-Ignore (I-Guard)")
    b_cl, s_cl = raw_b4.clone().requires_grad_(True), raw_s4.clone().requires_grad_(True)
    l_cl, _ = crit_closed(b_cl, s_cl, batch_full)
    l_cl.sum().backward()

    # Open-interval 0.5*stride guard (explicitly verify (236, 244) slips into ignore under open interval)
    crit_open = ALDLossV2(operator="Guarded-Ignore (I-Guard)")
    crit_open.guard_inclusive = False
    b_op, s_op = raw_b4.clone().requires_grad_(True), raw_s4.clone().requires_grad_(True)
    l_op, _ = crit_open(b_op, s_op, batch_full)
    l_op.sum().backward()

    # Unguarded Spatial-Ignore (I)
    crit_unguarded = ALDLossV2(operator="Spatial-Ignore (I)")
    b_ug, s_ug = raw_b4.clone().requires_grad_(True), raw_s4.clone().requires_grad_(True)
    l_ug, _ = crit_unguarded(b_ug, s_ug, batch_full)
    l_ug.sum().backward()

    g_open_236 = float(s_op.grad[1, 0, k_border].abs().item())
    g_closed_236 = float(s_cl.grad[1, 0, k_border].abs().item())
    g_closed_diff_vs_base = float((s_cl.grad[1, 0, k_border] - s_base.grad[1, 0, k_border]).abs().item())
    box_grad_diff = float((b_cl.grad - b_base.grad).abs().max().item())

    assert g_open_236 == 0.0, f"Expected open-guard gradient at exact border (236, 244) to be 0.0, got {g_open_236}"
    assert g_closed_236 > 0.0 and g_closed_diff_vs_base == 0.0, (
        f"Closed-guard border (236, 244) mismatch vs baseline: grad={g_closed_236}, diff={g_closed_diff_vs_base}"
    )
    assert box_grad_diff <= 1e-7, f"Spatial ignore altered foreground box regression gradients: {box_grad_diff}"
    assert crit_closed.spatial_ignore_stats["n_ign_entered_tal"] == 0
    assert crit_closed.spatial_ignore_stats["n_pos_slots_masked_by_ign"] == 0
    assert crit_closed.spatial_ignore_stats["n_pos_box_non_fg_in_ign_raw"] > 0
    assert crit_closed.spatial_ignore_stats["n_pos_box_non_fg_exempt_final"] == 0
    assert crit_unguarded.spatial_ignore_stats["n_pos_box_non_fg_exempt_final"] > 0

    report = {
        "status": "ALL_SELF_TESTS_PASSED",
        "n_operators_registered": len(SUPERVISION_OPERATORS),
        "telemetry_forward_max_diff": loss_diff,
        "telemetry_grad_max_diff": max(grad_box_diff, grad_cls_diff),
        "ald_demo_S_all": tel_ald["mean_target_scores_all_per_batch"],
        "ald_demo_S_act": tel_ald["mean_target_scores_active_per_batch"],
        "ald_demo_S_w": tel_ald["mean_weighted_box_dfl_mass_per_batch"],
        "boundary_anchor_236_244_stride8": {
            "open_guard_abs_grad": g_open_236,
            "closed_guard_abs_grad": g_closed_236,
            "closed_guard_diff_vs_no_ignore_baseline": g_closed_diff_vs_base,
            "closed_guard_in_box_non_fg_exemptions": crit_closed.spatial_ignore_stats["n_pos_box_non_fg_exempt_final"],
            "unguarded_in_box_non_fg_exemptions": crit_unguarded.spatial_ignore_stats["n_pos_box_non_fg_exempt_final"],
        },
    }
    if verbose:
        print("[SELF-TEST PASS] src.supervision_operators:", json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pseudo-label supervision operators, live ALDLossV2 telemetry, and guarded spatial-ignore masks."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run standalone PyTorch tensor, TAL, autograd gradient, and (236, 244) @ stride=8 unit tests.",
    )
    parser.add_argument(
        "--list-operators",
        action="store_true",
        help="Print the canonical table of all 9 supervision operators and exit.",
    )
    args = parser.parse_args()

    if args.list_operators:
        print(json.dumps(SUPERVISION_OPERATORS, indent=2))
        return
    if args.self_test:
        run_operator_self_tests(verbose=True)
        return
    parser.print_help()


if __name__ == "__main__":
    main()

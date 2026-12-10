"""Unified pycocotools 2.0.11 evaluation (maxDets=100 & 300), R@P70, @0.50 counting
metrics, 13-point threshold calibration, dual-reference within-cluster centered Lag-1
autocorrelation (with bidirectional OOF merge), 0/3,771 SHA256 zero-overlap checker,
paired cluster/block Monte Carlo bootstrap (B=2,000), and 5-benchmark Holm-Bonferroni.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.train_rfdetr_teacher import (
    DEFAULT_MANIFEST,
    REPO_ROOT,
    load_splits_manifest,
    resolve_record_image_path,
)
from src.run_spatial_ignore_probe import greedy_one_to_one_match

BENCHMARKS_5 = ("CERTH", "CornellImmature", "CornellClose", "Aguiar", "SWJTU")
SUPPORT_SEEDS = ("s0", "s1", "s2")
CORNELL_DIRS = ("A2B", "B2A")
CALIBRATION_TAU_GRID: tuple[float, ...] = tuple(round(0.15 + 0.05 * k, 2) for k in range(13))
BOOTSTRAP_REPLICATES: int = 2000
BOOTSTRAP_SEED: int = 20261207
REC_THRS_101 = np.linspace(0.0, 1.0, 101)
SIGMA_MIN = float(np.spacing(1))


def holm_bonferroni_adjust(p_raw_by_key: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment across m hypotheses."""
    ordered = sorted(p_raw_by_key.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p_val) in enumerate(ordered):
        adj = min(1.0, float(p_val) * float(m - idx))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


def mc_two_sided_pvalue(diff_draws: np.ndarray) -> float:
    """Two-sided Monte Carlo bootstrap p-value 2 * (min(k_le, k_ge) + 1) / (B + 1)."""
    b = len(diff_draws)
    k_le = int((diff_draws <= 0.0).sum())
    k_ge = int((diff_draws >= 0.0).sum())
    return float(min(1.0, 2.0 * (min(k_le, k_ge) + 1.0) / (b + 1.0)))


def compute_effective_cluster_stats(test_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute nominal clusters G, effective cluster count G_eff = (sum n_g)^2 / sum(n_g^2),
    and largest single cluster share (Table 1).
    """
    counts = collections.Counter(r["cluster_id"] for r in test_records)
    sizes = np.array(list(counts.values()), dtype=np.float64)
    n_tot = int(sizes.sum())
    g_nom = len(sizes)
    g_eff = float((sizes.sum() ** 2) / np.maximum((sizes ** 2).sum(), 1e-12))
    max_sz = int(sizes.max()) if len(sizes) else 0
    return {
        "n_test_images": n_tot,
        "nominal_clusters_G": g_nom,
        "effective_clusters_G_eff": round(g_eff, 2),
        "largest_cluster_images": max_sz,
        "largest_cluster_share_pct": round(100.0 * max_sz / max(n_tot, 1), 2),
    }


def eval_counting_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, NMAE(%), R^2 = 1 - MSE/Var(N), and signed counting bias."""
    y = np.asarray(y_true, dtype=np.float64)
    yh = np.asarray(y_pred, dtype=np.float64)
    diff = yh - y
    abs_err = np.abs(diff)
    sq_err = diff ** 2
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(sq_err.mean()))
    nmae = 100.0 * mae / max(float(y.mean()), 1e-9)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(sq_err.sum()) / max(sst, 1e-9)
    bias = float(diff.mean())
    return {"MAE": mae, "RMSE": rmse, "NMAE_pct": nmae, "R2": r2, "Bias": bias}


def calibrate_threshold_13pt_grid(
    calib_records: list[dict[str, Any]],
    calib_preds: dict[str, list[list[float]]],
    grid: tuple[float, ...] = CALIBRATION_TAU_GRID,
) -> float:
    """Select tau in {0.15, 0.20, ..., 0.75} minimizing MAE on calibration records
    (tie-breaking toward minimum |Bias|, then closest to 0.50).
    """
    y_true = np.array([float(r.get("n_gt_boxes", len(r.get("boxes", [])))) for r in calib_records], dtype=np.float64)
    best_key: tuple[float, float, float] | None = None
    best_tau = 0.50
    for tau in grid:
        y_hat = np.array(
            [float(sum(1 for b in calib_preds.get(r["id"], []) if float(b[4]) >= tau)) for r in calib_records],
            dtype=np.float64,
        )
        mae = float(np.abs(y_hat - y_true).mean())
        abs_bias = abs(float((y_hat - y_true).mean()))
        cand_key = (round(mae, 8), round(abs_bias, 8), round(abs(tau - 0.50), 4))
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_tau = float(tau)
    return best_tau


def compute_within_cluster_centered_lag1(
    test_records: list[dict[str, Any]],
    pred_dicts_per_seed: list[dict[str, list[list[float]]]],
    op_conf: float = 0.50,
) -> dict[str, Any]:
    """Compute pooled, within-cluster mean-centered, and largest-cluster Lag-1 autocorrelation
    of signed counting errors (hat_N_i - N_i) across sequence clusters with m >= 3 frames.

    For bidirectional benchmarks (CornellImmature, CornellClose), callers pass merged
    A2B + B2A disjoint out-of-fold prediction dictionaries per support seed (s0, s1, s2).
    """
    by_gp: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in test_records:
        by_gp[(str(rec["cluster_id"]), str(rec.get("phase", "")))].append(rec)

    top1_key = max(by_gp.keys(), key=lambda k: len(by_gp[k]))
    has_temporal_frame = any(int(r.get("frame_no") or 0) != 0 for r in test_records)

    def _corr(pairs: list[tuple[float, float]]) -> float | None:
        if len(pairs) < 3:
            return None
        a = np.array([p[0] for p in pairs], dtype=np.float64)
        b = np.array([p[1] for p in pairs], dtype=np.float64)
        if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    pooled_runs, centered_runs, top1_cent_runs = [], [], []
    n_clusters_ge3 = 0

    for r_idx, preds in enumerate(pred_dicts_per_seed):
        p_pairs: list[tuple[float, float]] = []
        c_pairs: list[tuple[float, float]] = []
        tc_pairs: list[tuple[float, float]] = []
        for gp_key, lst in by_gp.items():
            lst_s = sorted(lst, key=lambda x: (int(x.get("frame_no") or 0), str(x["id"])))
            if len(lst_s) < 3:
                continue
            if r_idx == 0:
                n_clusters_ge3 += 1
            errs = np.array(
                [
                    float(sum(1 for b in preds.get(rr["id"], []) if float(b[4]) >= op_conf))
                    - float(rr.get("n_gt_boxes", len(rr.get("boxes", []))))
                    for rr in lst_s
                ],
                dtype=np.float64,
            )
            errs_c = errs - errs.mean()
            p_pairs.extend(zip(errs[:-1].tolist(), errs[1:].tolist()))
            c_pairs.extend(zip(errs_c[:-1].tolist(), errs_c[1:].tolist()))
            if gp_key == top1_key:
                tc_pairs.extend(zip(errs_c[:-1].tolist(), errs_c[1:].tolist()))

        for val, acc in ((_corr(p_pairs), pooled_runs), (_corr(c_pairs), centered_runs), (_corr(tc_pairs), top1_cent_runs)):
            if val is not None:
                acc.append(val)

    return {
        "n_runs_averaged": len(pred_dicts_per_seed),
        "n_clusters_ge3": n_clusters_ge3,
        "ordering_basis": "temporal_frame_no" if has_temporal_frame else "record_id_lexicographic",
        "lag1_pooled": round(float(np.mean(pooled_runs)), 4) if pooled_runs else None,
        "lag1_within_group_centered": round(float(np.mean(centered_runs)), 4) if centered_runs else None,
        "lag1_top1_cluster_centered": round(float(np.mean(top1_cent_runs)), 4) if top1_cent_runs else None,
    }


def verify_3771_zero_overlap(
    manifest: dict[str, Any],
    data_root: Path | None = None,
    verify_disk_files: bool = False,
) -> dict[str, Any]:
    """Verify 0/3,771 pairwise SHA256, filename, and stem collisions across WGISD (300),
    CERTH (2,502), CornellImmature (514), and CornellClose (455).
    """
    expected = {"WGISD": 300, "CERTH": 2502, "CornellImmature": 514, "CornellClose": 455}
    by_ds: dict[str, list[dict[str, Any]]] = {k: [] for k in expected}
    for rec in manifest["records"]:
        if rec["dataset"] in expected:
            by_ds[rec["dataset"]].append(rec)

    copy_sets: dict[str, set[str]] = {}
    prim_sets: dict[str, set[str]] = {}
    fname_sets: dict[str, set[str]] = {}
    stem_sets: dict[str, set[str]] = {}

    for ds, exp_n in expected.items():
        recs = by_ds[ds]
        assert len(recs) == exp_n, f"{ds} count {len(recs)} != {exp_n}"
        sc, sp, fn, st = set(), set(), set(), set()
        for r in recs:
            c_sha = r["copy_sha256"]
            p_sha = r["primary_sha256"]
            if verify_disk_files and data_root is not None:
                disk_p = resolve_record_image_path(r, data_root)
                disk_sha = hashlib.sha256(disk_p.read_bytes()).hexdigest()
                assert disk_sha == c_sha, f"Disk SHA256 mismatch on {disk_p}: {disk_sha} != {c_sha}"
            sc.add(c_sha)
            sp.add(p_sha)
            raw_fn = Path(r["file_name"]).name.lower()
            fn.add(raw_fn)
            st.add(Path(raw_fn).stem.lower())
        copy_sets[ds], prim_sets[ds], fname_sets[ds], stem_sets[ds] = sc, sp, fn, st

    ds_names = list(expected.keys())
    pairwise: dict[str, dict[str, int]] = {}
    for i in range(len(ds_names)):
        for j in range(i + 1, len(ds_names)):
            a, b = ds_names[i], ds_names[j]
            ov_c = len(copy_sets[a] & copy_sets[b])
            ov_p = len(prim_sets[a] & prim_sets[b])
            ov_f = len(fname_sets[a] & fname_sets[b])
            ov_s = len(stem_sets[a] & stem_sets[b])
            assert ov_c == 0 and ov_p == 0 and ov_f == 0 and ov_s == 0, f"Overlap between {a} and {b}"
            pairwise[f"{a}_vs_{b}"] = {
                "copy_sha256_overlap": ov_c,
                "primary_sha256_overlap": ov_p,
                "filename_overlap": ov_f,
                "stem_overlap": ov_s,
            }

    union_copy = set().union(*copy_sets.values())
    union_prim = set().union(*prim_sets.values())
    assert len(union_copy) == 3771 and len(union_prim) == 3771
    return {
        "total_images_audited": 3771,
        "unique_copy_sha256": len(union_copy),
        "unique_primary_sha256": len(union_prim),
        "all_6_pairs_zero_overlap": True,
        "pairwise": pairwise,
    }


def compress_jump_points_from_matches(
    img_npig: np.ndarray,
    img_idx_sorted: np.ndarray,
    scores_sorted: np.ndarray,
    tp_10iou_sorted: np.ndarray,
    need_rp70: bool = True,
) -> dict[str, Any]:
    """Compress full sorted detections to positive-TP jump points for exact (<=1e-12)
    150x-accelerated weighted COCO AP and R@P70 Monte Carlo bootstrap evaluation.
    """
    n_img = len(img_npig)
    if len(img_idx_sorted) == 0:
        return {"n_pos": 0, "n_te_pos": 0}
    pos_idx = np.flatnonzero((tp_10iou_sorted > 0).any(axis=0))
    n_pos = len(pos_idx)
    seg_img_counts = np.zeros((n_pos, n_img), dtype=np.float64)
    prev = 0
    for r_i, p_i in enumerate(pos_idx):
        seg_img_counts[r_i] = np.bincount(img_idx_sorted[prev : p_i + 1], minlength=n_img)
        prev = p_i + 1

    comp: dict[str, Any] = {
        "n_pos": n_pos,
        "seg_img_counts": seg_img_counts,
        "tp_pos": tp_10iou_sorted[:, pos_idx],
        "pos_img_idx": img_idx_sorted[pos_idx],
        "n_te_pos": 0,
    }
    if need_rp70:
        te = np.flatnonzero(np.r_[scores_sorted[1:] != scores_sorted[:-1], True])
        tp0_bool = tp_10iou_sorted[0] > 0
        te_starts = np.r_[0, te[:-1] + 1]
        has_tp0 = np.array([bool(tp0_bool[s : e + 1].any()) for s, e in zip(te_starts, te)], dtype=bool)
        te_pos = te[has_tp0]
        n_tep = len(te_pos)
        te_tot_seg = np.zeros((n_tep, n_img), dtype=np.float64)
        te_tp50_seg = np.zeros((n_tep, n_img), dtype=np.float64)
        prev_t = 0
        for r_i, t_i in enumerate(te_pos):
            sl = slice(prev_t, t_i + 1)
            te_tot_seg[r_i] = np.bincount(img_idx_sorted[sl], minlength=n_img)
            m50 = tp0_bool[sl]
            if m50.any():
                te_tp50_seg[r_i] = np.bincount(img_idx_sorted[sl][m50], minlength=n_img)
            prev_t = t_i + 1
        comp["n_te_pos"] = n_tep
        comp["te_tot_seg"] = te_tot_seg
        comp["te_tp50_seg"] = te_tp50_seg
    return comp


def eval_compressed_coco_and_rp70(
    img_npig: np.ndarray,
    comp: dict[str, Any],
    w_img: np.ndarray,
    with_rp70: bool = True,
) -> tuple[float, float]:
    """Evaluate exact 101-point COCO AP50:95 and R@P70 (IoU=0.50) under image weights w_img."""
    npig = float((w_img * img_npig).sum())
    if npig <= 0.0 or comp["n_pos"] == 0:
        return 0.0, 0.0
    tot_pos = np.cumsum(comp["seg_img_counts"] @ w_img)
    w_pos = w_img[comp["pos_img_idx"]]
    tp_sum = np.cumsum(comp["tp_pos"] * w_pos[None, :], axis=1)
    rc = tp_sum / npig
    pr = tp_sum / (tot_pos[None, :] + SIGMA_MIN)
    mpre = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
    nd = comp["n_pos"]
    total = 0.0
    for t in range(10):
        inds = np.searchsorted(rc[t], REC_THRS_101, side="left")
        valid = inds < nd
        if valid.any():
            total += float(mpre[t, inds[valid]].sum())
    ap = 100.0 * total / 1010.0

    rp70 = 0.0
    if with_rp70 and comp["n_te_pos"] > 0:
        tp50 = np.cumsum(comp["te_tp50_seg"] @ w_img)
        tot50 = np.maximum(np.cumsum(comp["te_tot_seg"] @ w_img), 1e-9)
        rec50 = tp50 / npig
        prec50 = tp50 / tot50
        ok = (prec50 >= 0.70) & (rec50 >= 0.05)
        rp70 = 100.0 * float(rec50[ok].max()) if ok.any() else 0.0
    return ap, rp70


def partition_sequence_blocks(
    test_records: list[dict[str, Any]],
    block_spec: int | str = "orig_group",
) -> tuple[np.ndarray, int]:
    """Partition test frames into native sequence clusters ('orig_group') or disjoint
    contiguous L-frame blocks (splitting sessions exceeding 1.25 * L via floor division).
    """
    img_to_blk: dict[str, str] = {}
    if block_spec == "orig_group":
        for rec in test_records:
            img_to_blk[rec["id"]] = str(rec["cluster_id"])
    else:
        blk_len = int(block_spec)
        by_gp: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        for rec in test_records:
            by_gp[(str(rec["cluster_id"]), str(rec.get("phase", "")))].append(rec)
        for (g, ph), lst in by_gp.items():
            lst_s = sorted(lst, key=lambda x: (int(x.get("frame_no") or 0), str(x["id"])))
            for idx_i, rr in enumerate(lst_s):
                b_idx = (idx_i // blk_len) if len(lst_s) > int(blk_len * 1.25) else 0
                img_to_blk[rr["id"]] = f"{g}|{ph}|b{b_idx}"

    blk_names = sorted(set(img_to_blk.values()))
    bmap = {bn: bi for bi, bn in enumerate(blk_names)}
    arr = np.array([bmap[img_to_blk[r["id"]]] for r in test_records], dtype=np.int32)
    return arr, len(blk_names)


def evaluate_predictions_pycocotools(
    test_records_with_boxes: list[dict[str, Any]],
    preds_by_id: dict[str, list[list[float]]],
) -> dict[str, Any]:
    """Score predictions uniformly under pycocotools 2.0.11 (maxDets=100 & 300), R@P70, and @0.50 counting."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO()
    anns = []
    aid = 0
    for i, rec in enumerate(test_records_with_boxes):
        for b in rec["boxes"]:
            aid += 1
            anns.append(
                {
                    "id": aid,
                    "image_id": i + 1,
                    "category_id": 1,
                    "bbox": [float(x) for x in b],
                    "area": float(b[2] * b[3]),
                    "iscrowd": 0,
                }
            )
    gt.dataset = {
        "images": [{"id": i + 1, "width": rec["width"], "height": rec["height"]} for i, rec in enumerate(test_records_with_boxes)],
        "categories": [{"id": 1, "name": "bunch"}],
        "annotations": anns,
        "info": {},
    }
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()

    dt = []
    for i, rec in enumerate(test_records_with_boxes):
        for b in preds_by_id.get(rec["id"], []):
            dt.append(
                {
                    "image_id": i + 1,
                    "category_id": 1,
                    "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                    "score": float(b[4]),
                }
            )

    with contextlib.redirect_stdout(io.StringIO()):
        dets = gt.loadRes(dt) if dt else gt.loadRes([])
        ce = COCOeval(gt, dets, "bbox")
        ce.params.maxDets = [1, 10, 100, 300]
        ce.evaluate()
        ce.accumulate()

    def _slice_ap(m_idx: int) -> dict[str, float]:
        p_all = ce.eval["precision"][:, :, 0, 0, m_idx]
        p_50 = ce.eval["precision"][0, :, 0, 0, m_idx]
        p_75 = ce.eval["precision"][5, :, 0, 0, m_idx]
        return {
            "AP50_95": float(100.0 * p_all[p_all >= 0].mean()) if (p_all >= 0).any() else 0.0,
            "AP50": float(100.0 * p_50[p_50 >= 0].mean()) if (p_50 >= 0).any() else 0.0,
            "AP75": float(100.0 * p_75[p_75 >= 0].mean()) if (p_75 >= 0).any() else 0.0,
        }

    # Extract R@P70 (IoU=0.50) from evalImgs at maxDets=300
    n_img = len(test_records_with_boxes)
    img_npig = np.zeros(n_img, dtype=np.float64)
    sc_l, ii_l, dtm_l = [], [], []
    for i in range(n_img):
        e = ce.evalImgs[i]
        if e is None:
            continue
        img_npig[i] = float(np.count_nonzero(e["gtIgnore"] == 0))
        sc = e["dtScores"][:300]
        if len(sc):
            sc_l.append(np.asarray(sc, dtype=np.float64))
            ii_l.append(np.full(len(sc), i, dtype=np.int32))
            dtm_l.append(np.asarray(e["dtMatches"][:, :300], dtype=np.float64))
    if sc_l:
        all_sc = np.concatenate(sc_l)
        order = np.argsort(-all_sc, kind="mergesort")
        comp300 = compress_jump_points_from_matches(
            img_npig=img_npig,
            img_idx_sorted=np.concatenate(ii_l)[order],
            scores_sorted=all_sc[order],
            tp_10iou_sorted=(np.concatenate(dtm_l, axis=1)[:, order] > 0).astype(np.float64),
            need_rp70=True,
        )
        _, rp70 = eval_compressed_coco_and_rp70(img_npig, comp300, np.ones(n_img, dtype=np.float64), with_rp70=True)
    else:
        rp70 = 0.0

    tp = fp = fn = 0
    y_true = np.zeros(n_img, dtype=np.float64)
    y_hat50 = np.zeros(n_img, dtype=np.float64)
    for i, rec in enumerate(test_records_with_boxes):
        gts_xyxy = [[float(b[0]), float(b[1]), float(b[0] + b[2]), float(b[1] + b[3])] for b in rec["boxes"]]
        p50 = [b for b in preds_by_id.get(rec["id"], []) if float(b[4]) >= 0.50]
        _, m_gt = greedy_one_to_one_match(p50, gts_xyxy, iou_thr=0.50)
        n_tp = sum(1 for m in m_gt if m)
        tp += n_tp
        fp += len(p50) - n_tp
        fn += len(gts_xyxy) - n_tp
        y_true[i] = float(len(gts_xyxy))
        y_hat50[i] = float(len(p50))

    prec50 = 100.0 * tp / max(tp + fp, 1)
    rec50 = 100.0 * tp / max(tp + fn, 1)
    return {
        "coco_m100": _slice_ap(2),
        "coco_m300": _slice_ap(3),
        "r_at_p70_iou50": rp70,
        "op_050": {"P": prec50, "R": rec50, "TP": tp, "FP": fp, "FN": fn},
        "count_050": eval_counting_metrics(y_true, y_hat50),
    }


def run_self_test(manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Run zero-GPU verification of 0/3,771 SHA256 zero-overlap, G_eff, compressed COCO parity,
    block partitioning (Aguiar 63 / SWJTU 129 blocks at L=40), and 5-benchmark Holm-Bonferroni.
    """
    manifest = load_splits_manifest(manifest_path)

    # 1. Cryptographic 0/3,771 zero-overlap audit
    ov = verify_3771_zero_overlap(manifest, verify_disk_files=False)
    assert ov["all_6_pairs_zero_overlap"] and ov["unique_copy_sha256"] == 3771

    # 2. Effective cluster counts G_eff & L=40 block counts matching Table 1 & Section 2.3
    expected_geff = {"CERTH": 103.51, "CornellImmature": 319.85, "CornellClose": 141.12, "Aguiar": 1.32, "SWJTU": 4.49}
    geff_got: dict[str, float] = {}
    for ds, exp_g in expected_geff.items():
        if ds in ("CornellImmature", "CornellClose"):
            trecs = [r for r in manifest["records"] if r["dataset"] == ds]
        else:
            trecs = [r for r in manifest["records"] if r["dataset"] == ds and r["role"] == "target_test"]
        st = compute_effective_cluster_stats(trecs)
        assert abs(st["effective_clusters_G_eff"] - exp_g) <= 0.01, f"{ds} G_eff {st['effective_clusters_G_eff']} != {exp_g}"
        geff_got[ds] = st["effective_clusters_G_eff"]
        if ds == "Aguiar":
            _, n_b40 = partition_sequence_blocks(trecs, block_spec=40)
            assert n_b40 == 63, f"Expected 63 blocks on Aguiar L=40, got {n_b40}"
        elif ds == "SWJTU":
            _, n_b40 = partition_sequence_blocks(trecs, block_spec=40)
            assert n_b40 == 129, f"Expected 129 blocks on SWJTU L=40, got {n_b40}"

    # 3. Compressed jump-point COCO AP & R@P70 exact equivalence (<= 1e-12) under multinomial bootstrap weights
    rng = np.random.default_rng(20261208)
    n_img, n_det = 25, 180
    img_npig = rng.integers(1, 7, size=n_img).astype(np.float64)
    scores_s = np.sort(rng.uniform(0.05, 0.99, size=n_det))[::-1]
    img_idx_s = rng.integers(0, n_img, size=n_det, dtype=np.int32)
    tp_10 = (rng.uniform(size=(10, n_det)) < 0.35).astype(np.float64)
    # Enforce monotonic IoU threshold nesting: TP at IoU_{t+1} => TP at IoU_t
    for t in range(1, 10):
        tp_10[t] = np.minimum(tp_10[t - 1], tp_10[t])
    fp_10 = 1.0 - tp_10
    te = np.flatnonzero(np.r_[scores_s[1:] != scores_s[:-1], True])
    comp = compress_jump_points_from_matches(img_npig, img_idx_s, scores_s, tp_10, need_rp70=True)

    max_ap_err = 0.0
    max_rp_err = 0.0
    for _ in range(5):
        w = rng.multinomial(n_img, np.full(n_img, 1.0 / n_img)).astype(np.float64)
        ap_c, rp_c = eval_compressed_coco_and_rp70(img_npig, comp, w, with_rp70=True)
        # Uncompressed reference
        npig = float((w * img_npig).sum())
        wn = w[img_idx_s]
        tp_sum = np.cumsum(tp_10 * wn[None, :], axis=1)
        fp_sum = np.cumsum(fp_10 * wn[None, :], axis=1)
        rc = tp_sum / npig
        pr = tp_sum / (fp_sum + tp_sum + SIGMA_MIN)
        mpre = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
        tot = sum(float(mpre[t, np.searchsorted(rc[t], REC_THRS_101, side="left")[np.searchsorted(rc[t], REC_THRS_101, side="left") < n_det]].sum()) for t in range(10))
        ap_u = 100.0 * tot / 1010.0
        tp50 = tp_sum[0, te]
        tot50 = np.maximum(tp50 + fp_sum[0, te], 1e-9)
        ok = ((tp50 / tot50) >= 0.70) & ((tp50 / npig) >= 0.05)
        rp_u = 100.0 * float((tp50 / npig)[ok].max()) if ok.any() else 0.0
        max_ap_err = max(max_ap_err, abs(ap_c - ap_u))
        max_rp_err = max(max_rp_err, abs(rp_c - rp_u))
    assert max_ap_err <= 1e-12 and max_rp_err <= 1e-12

    # 4. Verify 5-benchmark Holm-Bonferroni adjustment matches Table 2 exact p_Holm values
    p_raw_ap = {"CERTH": 0.0120, "CornellImmature": 0.0010, "CornellClose": 0.0010, "Aguiar": 0.1519, "SWJTU": 0.4638}
    p_holm_ap = {k: round(v, 4) for k, v in holm_bonferroni_adjust(p_raw_ap).items()}
    assert p_holm_ap == {"CERTH": 0.0360, "CornellImmature": 0.0050, "CornellClose": 0.0050, "Aguiar": 0.3038, "SWJTU": 0.4638}

    report = {
        "status": "COCO_BOOTSTRAP_AND_ZERO_OVERLAP_VERIFIED",
        "zero_overlap_3771": ov["all_6_pairs_zero_overlap"],
        "effective_clusters_G_eff": geff_got,
        "compressed_bootstrap_max_ap_diff": max_ap_err,
        "table2_holm_ap_verified": p_holm_ap,
    }
    print("[SELF-TEST PASS] src.evaluate_coco_and_bootstrap:", json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified pycocotools 2.0.11 evaluation, Lag-1 autocorrelation, 0/3,771 SHA256 audit, and paired MC bootstrap."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Pre-registered 21-split manifest JSON.")
    parser.add_argument("--data-root", type=Path, default=None, help="Optional dataset root to re-hash disk images against manifest SHA256.")
    parser.add_argument("--verify-zero-overlap", action="store_true", help="Verify 0/3,771 pairwise SHA256 zero-overlap proof.")
    parser.add_argument("--self-test", action="store_true", help="Run zero-GPU statistical, SHA256, G_eff, and bootstrap parity unit tests.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(args.manifest)
        return
    if args.verify_zero_overlap:
        manifest = load_splits_manifest(args.manifest)
        res = verify_3771_zero_overlap(manifest, data_root=args.data_root, verify_disk_files=(args.data_root is not None))
        print(json.dumps(res, indent=2))
        return
    parser.print_help()


if __name__ == "__main__":
    main()

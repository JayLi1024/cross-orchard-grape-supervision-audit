"""Four-configuration progressive spatial-ignore probe on CERTH Split 1 (5 epochs / 660 steps),
pre-registered 5-gate stopping evaluator, and closed 1,996-GT instance-transition ledger.

Progressive configurations (Section 4.2 and Table 4):
  1. Hard-Dedup                    (hard_dedup050 / B1)
  2. Spatial-Ignore (I)            (I)
  3. Guarded-Ignore (I-Guard)      (I_guard05s: single-variable closed 0.5*stride positive guard)
  4. Disjoint-Ignore (I-Disjoint)  (I_disjoint: prune positive-overlapping gray boxes prior to ignore)

Closed 1,996-GT instance state partition at operating threshold tau = 0.50 (IoU >= 0.50):
  - TP_050          : matched at IoU >= 0.50 by a student prediction with c >= 0.50
  - FN_gray_025_050 : unmatched at >= 0.50, matched at IoU >= 0.50 by a prediction in c in [0.25, 0.50)
  - FN_low_010_025  : unmatched above 0.25, matched at IoU >= 0.50 by a prediction in c in [0.10, 0.25)
  - FN_gt_crowded   : unmatched down to 0.10, overlapping an already-detected GT (IoU >= 0.40 or IoMin >= 0.60)
  - FN_deep_miss    : unmatched down to 0.10 and non-crowded
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.supervision_operators import (
    build_operator_pseudo_labels,
    iomin_matrix_np,
    iou_matrix_np,
    make_ultralytics_criterion,
    resolve_operator_code,
)
from src.train_rfdetr_teacher import (
    DEFAULT_MANIFEST,
    REPO_ROOT,
    enrich_records_with_gt_boxes,
    get_split_records,
    load_splits_manifest,
    set_deterministic_seed,
)
from src.run_controlled_operator_matrix import (
    STUDENT_RECIPE,
    build_locked_student_train_dir,
    disable_ultralytics_albumentations,
    predict_yolo_single_image_fp32,
    redirect_ultralytics_dataset_cache,
)

DEFAULT_TABLE4_ARTIFACT = REPO_ROOT / "artifacts" / "table4_spatial_ignore_1996gt_transitions.json"
GT_STATES = ("TP_050", "FN_gray_025_050", "FN_low_010_025", "FN_gt_crowded", "FN_deep_miss")
PROBE_EPOCHS = 5
PROBE_CLOSE_MOSAIC = 2  # 3 Mosaic + 2 Mosaic-free epochs = 660 iterations on CERTH Split 1


def greedy_one_to_one_match(
    preds_xyxy_conf: list[list[float]],
    gts_xyxy: list[list[float]],
    iou_thr: float = 0.50,
) -> tuple[list[int | None], list[bool]]:
    """Confidence-descending greedy 1-to-1 matching at IoU >= iou_thr."""
    n_p, n_g = len(preds_xyxy_conf), len(gts_xyxy)
    if n_p == 0 or n_g == 0:
        return [None] * n_p, [False] * n_g
    order = sorted(range(n_p), key=lambda i: -float(preds_xyxy_conf[i][4]))
    p_boxes = np.asarray([preds_xyxy_conf[i][:4] for i in range(n_p)], dtype=np.float64)
    g_boxes = np.asarray(gts_xyxy, dtype=np.float64)
    ious = iou_matrix_np(p_boxes, g_boxes)
    matched_gt = [False] * n_g
    pred_to_gt: list[int | None] = [None] * n_p
    for pi in order:
        best_iou = iou_thr
        best_gj = -1
        for gj in range(n_g):
            if not matched_gt[gj] and ious[pi, gj] >= best_iou:
                best_iou = float(ious[pi, gj])
                best_gj = gj
        if best_gj >= 0:
            matched_gt[best_gj] = True
            pred_to_gt[pi] = best_gj
    return pred_to_gt, matched_gt


def classify_gt_and_fp_anatomy(
    test_records_with_boxes: list[dict[str, Any]],
    preds_by_id: dict[str, list[list[float]]],
) -> tuple[dict[tuple[str, int], str], dict[str, int]]:
    """Classify every test GT into the 5 mutually exclusive states and partition FPs into loc/part/swap/iso."""
    gt_states: dict[tuple[str, int], str] = {}
    fp_counts = {
        "TP": 0,
        "FP": 0,
        "FN": 0,
        "FP_loc_jitter": 0,
        "FP_part_or_dup": 0,
        "FP_crowded_swap": 0,
        "FP_isolated": 0,
        "sum_abs_err": 0,
    }

    for rec in test_records_with_boxes:
        iid = rec["id"]
        gts = [[float(b[0]), float(b[1]), float(b[0] + b[2]), float(b[1] + b[3])] for b in rec["boxes"]]
        raw_p = preds_by_id.get(iid, [])
        p_hi = [p for p in raw_p if float(p[4]) >= 0.50]
        p_gray = [p for p in raw_p if 0.25 <= float(p[4]) < 0.50]
        p_low = [p for p in raw_p if 0.10 <= float(p[4]) < 0.25]

        pred_to_gt, matched_gt = greedy_one_to_one_match(p_hi, gts, iou_thr=0.50)
        matched_gt_indices = [j for j, m in enumerate(matched_gt) if m]
        matched_gts = [gts[j] for j, m in enumerate(matched_gt) if m]
        unmatched_gts = [gts[j] for j, m in enumerate(matched_gt) if not m]
        tp_boxes = [p_hi[i][:4] for i, g_idx in enumerate(pred_to_gt) if g_idx is not None]

        fp_counts["TP"] += sum(1 for m in matched_gt if m)
        fp_counts["FN"] += sum(1 for m in matched_gt if not m)
        fp_counts["sum_abs_err"] += abs(len(p_hi) - len(gts))

        # Partition FPs with exact precedence: loc_jitter -> part_or_dup -> crowded_swap -> isolated
        ref_part_boxes = gts + tp_boxes
        for pi, g_idx in enumerate(pred_to_gt):
            if g_idx is not None:
                continue
            fp_counts["FP"] += 1
            pb = np.asarray([p_hi[pi][:4]], dtype=np.float64)
            max_iou_unm = float(iou_matrix_np(pb, np.asarray(unmatched_gts, dtype=np.float64)).max()) if unmatched_gts else 0.0
            max_iou_mat = float(iou_matrix_np(pb, np.asarray(matched_gts, dtype=np.float64)).max()) if matched_gts else 0.0
            max_iomin_all = float(iomin_matrix_np(pb, np.asarray(ref_part_boxes, dtype=np.float64)).max()) if ref_part_boxes else 0.0
            if max_iou_unm >= 0.30:
                fp_counts["FP_loc_jitter"] += 1
            elif max_iomin_all >= 0.55:
                fp_counts["FP_part_or_dup"] += 1
            elif max_iou_mat >= 0.30:
                fp_counts["FP_crowded_swap"] += 1
            else:
                fp_counts["FP_isolated"] += 1

        # Partition every GT into one of the 5 closed states
        for j, is_tp in enumerate(matched_gt):
            key = (iid, j)
            if is_tp:
                gt_states[key] = "TP_050"
                continue
            gb = np.asarray([gts[j]], dtype=np.float64)
            if p_gray and float(iou_matrix_np(gb, np.asarray([p[:4] for p in p_gray], dtype=np.float64)).max()) >= 0.50:
                gt_states[key] = "FN_gray_025_050"
            elif p_low and float(iou_matrix_np(gb, np.asarray([p[:4] for p in p_low], dtype=np.float64)).max()) >= 0.50:
                gt_states[key] = "FN_low_010_025"
            else:
                crowded = any(
                    float(iou_matrix_np(gb, np.asarray([gts[mj]], dtype=np.float64))[0, 0]) >= 0.40
                    or float(iomin_matrix_np(gb, np.asarray([gts[mj]], dtype=np.float64))[0, 0]) >= 0.60
                    for mj in matched_gt_indices
                )
                gt_states[key] = "FN_gt_crowded" if crowded else "FN_deep_miss"

    return gt_states, fp_counts


def compute_closed_transition_matrix(
    states_src: dict[tuple[str, int], str],
    states_dst: dict[tuple[str, int], str],
) -> dict[str, Any]:
    """Compute exact 5x5 GT transition matrix and assert zero-residual net_TP conservation."""
    keys = sorted(states_src.keys())
    assert keys == sorted(states_dst.keys()), "GT instance key sets do not match"
    mat = {s1: {s2: 0 for s2 in GT_STATES} for s1 in GT_STATES}
    for k in keys:
        mat[states_src[k]][states_dst[k]] += 1

    tp_src = sum(1 for k in keys if states_src[k] == "TP_050")
    tp_dst = sum(1 for k in keys if states_dst[k] == "TP_050")
    net_tp = tp_dst - tp_src

    d_deep = mat["FN_deep_miss"]["TP_050"] - mat["TP_050"]["FN_deep_miss"]
    d_gray = mat["FN_gray_025_050"]["TP_050"] - mat["TP_050"]["FN_gray_025_050"]
    d_low = mat["FN_low_010_025"]["TP_050"] - mat["TP_050"]["FN_low_010_025"]
    d_crw = mat["FN_gt_crowded"]["TP_050"] - mat["TP_050"]["FN_gt_crowded"]
    assert d_deep + d_gray + d_low + d_crw == net_tp, (
        f"Unclosed GT transition! {d_deep} + {d_gray} + {d_low} + {d_crw} != {net_tp}"
    )

    return {
        "n_gt_instances": len(keys),
        "matrix": mat,
        "net_TP_gain": net_tp,
        "deep_to_TP": mat["FN_deep_miss"]["TP_050"],
        "TP_to_deep": mat["TP_050"]["FN_deep_miss"],
        "gray_to_TP": mat["FN_gray_025_050"]["TP_050"],
        "TP_to_gray": mat["TP_050"]["FN_gray_025_050"],
        "low_to_TP": mat["FN_low_010_025"]["TP_050"],
        "TP_to_low": mat["TP_050"]["FN_low_010_025"],
        "crowded_to_TP": mat["FN_gt_crowded"]["TP_050"],
        "TP_to_crowded": mat["TP_050"]["FN_gt_crowded"],
    }


def evaluate_5gate_stopping_rule(baseline_b1: dict[str, Any], guarded_arm: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the 5 pre-registered hard gates comparing Guarded-Ignore (I-Guard) against Hard-Dedup (B1)."""
    b1_ap = float(baseline_b1["maxDets_300"]["COCO_AP50_95_pct"])
    g_ap = float(guarded_arm["maxDets_300"]["COCO_AP50_95_pct"])
    b1_op = baseline_b1["legacy_eval"]["op_conf_050"]
    g_op = guarded_arm["legacy_eval"]["op_conf_050"]
    b1_cnt = baseline_b1["legacy_eval"]["count_conf_050"]
    g_cnt = guarded_arm["legacy_eval"]["count_conf_050"]

    ap_diff = g_ap - b1_ap
    r50_diff = float(g_op["Recall_pct"]) - float(b1_op["Recall_pct"])
    p50_diff = float(g_op["Precision_pct"]) - float(b1_op["Precision_pct"])
    b1_abs_sum = int(b1_cnt["sum_abs_err"])
    g_abs_sum = int(g_cnt["sum_abs_err"])
    mae_rel_unrounded = 100.0 * (g_abs_sum - b1_abs_sum) / b1_abs_sum
    fp_rel = 100.0 * (int(g_op["FP"]) - int(b1_op["FP"])) / int(b1_op["FP"])

    gates = {
        "1_COCO_AP50_95_maxDets300_diff_pp": {"value": round(ap_diff, 6), "threshold_pp": 1.0, "pass": bool(ap_diff >= 1.0)},
        "2_Recall_050_diff_pp": {"value": round(r50_diff, 4), "threshold_pp": 2.0, "pass": bool(r50_diff >= 2.0)},
        "3_Precision_050_diff_pp": {"value": round(p50_diff, 4), "threshold_pp": -1.0, "pass": bool(p50_diff >= -1.0)},
        "4_MAE_050_rel_change_pct": {
            "value": round(mae_rel_unrounded, 4),
            "exact_ratio": f"{g_abs_sum - b1_abs_sum}/{b1_abs_sum}",
            "threshold_pct": -5.0,
            "pass": bool(mae_rel_unrounded <= -5.0),
        },
        "5_FP_050_rel_change_pct": {"value": round(fp_rel, 4), "threshold_pct": 5.0, "pass": bool(fp_rel <= 5.0)},
    }
    all_passed = all(g["pass"] for g in gates.values())
    return {
        "gates": gates,
        "n_gates_passed": sum(1 for g in gates.values() if g["pass"]),
        "all_5_gates_passed": bool(all_passed),
        "decision": "ADOPT_GUARDED_IGNORE" if all_passed else "RETAIN_ZERO_PRIOR_HARD_DEDUP",
    }


def train_spatial_ignore_probe_arm(
    arm_name: str,
    manifest: dict[str, Any],
    source_student_ckpt: Path,
    teacher_cache_path: Path,
    data_root: Path,
    output_dir: Path,
    workers: int = 4,
) -> dict[str, Any]:
    """Run one 5-epoch (660-step) spatial-ignore probe arm on CERTH Split 1 (s0)."""
    disable_ultralytics_albumentations()
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import unwrap_model

    op = resolve_operator_code(arm_name)
    bundle = get_split_records(manifest, "CERTH_s0")
    teacher_preds = json.loads(teacher_cache_path.read_text(encoding="utf-8"))
    pl_by_id, use_float_cls, _ = build_operator_pseudo_labels(op, bundle["unlabeled_pool"], teacher_preds)

    run_id = f"spatial_probe_{op}_CERTH_s0"
    data_yaml, info = build_locked_student_train_dir(
        run_id=run_id,
        arm=op,
        bundle=bundle,
        pl_by_id=pl_by_id,
        use_float_cls=use_float_cls,
        data_root=data_root,
        work_dir=output_dir,
        dry_only=False,
    )
    assert info["n_train_imgs"] == 2097

    set_deterministic_seed(0)
    model = YOLO(str(source_student_ckpt))
    holder: dict[str, Any] = {"crit": None, "trainer_opt_steps": 0, "actual_opt_steps": 0}

    def on_train_start(trainer: Any) -> None:
        assert len(trainer.train_loader.dataset) == info["n_train_imgs"]
        net = unwrap_model(trainer.model)
        crit = make_ultralytics_criterion(net, operator=op, collect_telemetry=False)
        net.criterion = crit
        holder["crit"] = crit
        orig_tr_step = trainer.optimizer_step
        orig_opt_step = trainer.optimizer.step

        def counted_tr_step(*a: Any, **kw: Any) -> Any:
            holder["trainer_opt_steps"] += 1
            return orig_tr_step(*a, **kw)

        def counted_opt_step(*a: Any, **kw: Any) -> Any:
            holder["actual_opt_steps"] += 1
            return orig_opt_step(*a, **kw)

        trainer.optimizer_step = counted_tr_step
        trainer.optimizer.step = counted_opt_step

    def on_train_epoch_start(trainer: Any) -> None:
        if holder["crit"] is not None:
            holder["crit"].cur_epoch = int(trainer.epoch)
            holder["crit"].ep_batch_idx = 0

    def on_fit_epoch_end(trainer: Any) -> None:
        ema_obj = getattr(trainer, "ema", None)
        if ema_obj is not None and getattr(ema_obj, "ema", None) is not None:
            unwrap_model(ema_obj.ema).criterion = None

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    kw = dict(STUDENT_RECIPE)
    kw["epochs"] = PROBE_EPOCHS
    kw["close_mosaic"] = PROBE_CLOSE_MOSAIC
    kw["workers"] = int(workers)

    t0 = time.perf_counter()
    priv_cache_dir = output_dir / "_student_data" / run_id / "_ul_cache"
    with redirect_ultralytics_dataset_cache(priv_cache_dir):
        model.train(
            data=str(data_yaml),
            seed=0,
            project=str(output_dir / "probe_runs"),
            name=run_id,
            nbs=int(STUDENT_RECIPE["batch"]),
            **kw,
        )
    train_sec = round(time.perf_counter() - t0, 2)
    assert holder["trainer_opt_steps"] == 660, f"Expected 660 steps, got {holder['trainer_opt_steps']}"

    last_pt = output_dir / "probe_runs" / run_id / "weights" / "last.pt"
    preds = predict_yolo_single_image_fp32(YOLO(str(last_pt)), bundle["target_test"], data_root=data_root)
    preds_out = output_dir / "probe_preds"
    preds_out.mkdir(parents=True, exist_ok=True)
    (preds_out / f"{run_id}.json").write_text(json.dumps(preds), encoding="utf-8")
    shutil.rmtree(output_dir / "_student_data" / run_id, ignore_errors=True)

    crit = holder["crit"]
    return {
        "run_id": run_id,
        "operator": op,
        "train_sec": train_sec,
        "trainer_opt_steps": holder["trainer_opt_steps"],
        "actual_opt_steps": holder["actual_opt_steps"],
        "n_forward_batches": int(crit.n_forward_batches),
        "spatial_ignore_stats": dict(crit.spatial_ignore_stats),
        "rolling_batch_sha256": crit.rolling_batch_hash.hexdigest()[:16],
    }


def evaluate_spatial_ignore_probe_predictions(
    manifest: dict[str, Any],
    preds_dir: Path,
    data_root: Path,
    run_logs: list[dict[str, Any]] | None = None,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Score all available probe arms on CERTH Split 1 under pycocotools 2.0.11, evaluate the
    5 pre-registered stopping gates, and close all 1,996 test GT instance transitions.
    """
    from src.evaluate_coco_and_bootstrap import evaluate_predictions_pycocotools

    bundle = get_split_records(manifest, "CERTH_s0")
    test_recs = enrich_records_with_gt_boxes(bundle["target_test"], data_root=data_root)
    n_gts = sum(len(r["boxes"]) for r in test_recs)
    assert n_gts == 1996, f"Expected 1,996 CERTH test GTs, loaded {n_gts}"

    arm_alias = {"hard_dedup050": "B1", "I": "I", "I_guard05s": "I_guard05s", "I_disjoint": "I_disjoint"}
    pycoco_evals: dict[str, Any] = {}
    states_by_arm: dict[str, dict[tuple[str, int], str]] = {}
    fp_by_arm: dict[str, dict[str, int]] = {}

    for op_code, key_lbl in arm_alias.items():
        cands = [preds_dir / f"spatial_probe_{op_code}_CERTH_s0.json", preds_dir / f"{key_lbl}.json"]
        pred_p = next((p for p in cands if p.exists()), None)
        if pred_p is None:
            continue
        preds = json.loads(pred_p.read_text(encoding="utf-8"))
        ev = evaluate_predictions_pycocotools(test_recs, preds)
        st, fpc = classify_gt_and_fp_anatomy(test_recs, preds)
        states_by_arm[key_lbl] = st
        fp_by_arm[key_lbl] = fpc
        pycoco_evals[key_lbl] = {
            "maxDets_300": {"COCO_AP50_95_pct": round(ev["coco_m300"]["AP50_95"], 4)},
            "maxDets_100": {"COCO_AP50_95_pct": round(ev["coco_m100"]["AP50_95"], 4)},
            "r_at_p70_iou50_pct": round(ev["r_at_p70_iou50"], 4),
            "legacy_eval": {
                "op_conf_050": {
                    "Precision_pct": round(ev["op_050"]["P"], 4),
                    "Recall_pct": round(ev["op_050"]["R"], 4),
                    "TP": int(ev["op_050"]["TP"]),
                    "FP": int(ev["op_050"]["FP"]),
                    "FN": int(ev["op_050"]["FN"]),
                },
                "count_conf_050": {
                    "MAE": round(ev["count_050"]["MAE"], 4),
                    "Bias": round(ev["count_050"]["Bias"], 4),
                    "sum_abs_err": int(fpc["sum_abs_err"]),
                },
                "fp_anatomy_050": fpc,
            },
        }

    transitions: dict[str, Any] = {}
    pair_specs = [
        ("B1", "I"),
        ("I", "I_guard05s"),
        ("B1", "I_guard05s"),
        ("I", "I_disjoint"),
        ("I_guard05s", "I_disjoint"),
    ]
    for src_k, dst_k in pair_specs:
        if src_k in states_by_arm and dst_k in states_by_arm:
            tr = compute_closed_transition_matrix(states_by_arm[src_k], states_by_arm[dst_k])
            fp_s, fp_d = fp_by_arm[src_k], fp_by_arm[dst_k]
            tr["delta_FP"] = {
                "total": fp_d["FP"] - fp_s["FP"],
                "part_or_dup": fp_d["FP_part_or_dup"] - fp_s["FP_part_or_dup"],
                "loc_jitter": fp_d["FP_loc_jitter"] - fp_s["FP_loc_jitter"],
                "isolated": fp_d["FP_isolated"] - fp_s["FP_isolated"],
            }
            transitions[f"{src_k} -> {dst_k}"] = tr

    gate_verdict = (
        evaluate_5gate_stopping_rule(pycoco_evals["B1"], pycoco_evals["I_guard05s"])
        if ("B1" in pycoco_evals and "I_guard05s" in pycoco_evals)
        else None
    )
    out = {
        "n_test_images": len(test_recs),
        "n_test_gt_instances": n_gts,
        "run_logs": run_logs or [],
        "pycocotools_evals": pycoco_evals,
        "gt_transitions": transitions,
        "five_gate_stopping_verdict": gate_verdict,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_self_test(table4_artifact: Path = DEFAULT_TABLE4_ARTIFACT) -> dict[str, Any]:
    """Verify the 5-gate stopping evaluator and 1,996-GT transition conservation on frozen Table 4 artifact."""
    art = json.loads(table4_artifact.read_text(encoding="utf-8"))
    evals = art["pycocotools_evals"]
    gate_res = evaluate_5gate_stopping_rule(evals["B1"], evals["I_guard05s"])
    assert gate_res["n_gates_passed"] == 2 and not gate_res["all_5_gates_passed"]
    assert gate_res["gates"]["4_MAE_050_rel_change_pct"]["value"] == -8.7742
    assert gate_res["gates"]["4_MAE_050_rel_change_pct"]["exact_ratio"] == "-68/775"

    # Verify all 5 pairwise transitions close all 1,996 GTs with 0 residual (including -120 + 1 = -119)
    for pair_name, tr in art["gt_transitions"].items():
        mat = tr["matrix"]
        total_gts = sum(mat[s1][s2] for s1 in GT_STATES for s2 in GT_STATES)
        assert total_gts == 1996, f"Expected 1,996 GTs in {pair_name}, got {total_gts}"
        d_deep = mat["FN_deep_miss"]["TP_050"] - mat["TP_050"]["FN_deep_miss"]
        d_gray = mat["FN_gray_025_050"]["TP_050"] - mat["TP_050"]["FN_gray_025_050"]
        d_low = mat["FN_low_010_025"]["TP_050"] - mat["TP_050"]["FN_low_010_025"]
        d_crw = mat["FN_gt_crowded"]["TP_050"] - mat["TP_050"]["FN_gt_crowded"]
        assert d_deep + d_gray + d_low + d_crw == int(tr["net_TP_gain"])

    i_to_disj = art["gt_transitions"]["I -> I_disjoint"]
    assert i_to_disj["net_TP_gain"] == -119 and i_to_disj["crowded_to_TP"] == 1
    taps = art["worker"]["meta"]["taps_stats"]
    assert taps["n_pos_box_non_fg_in_ign_raw"] == 802368 and taps["n_pos_box_non_fg_exempt_final"] == 0

    summary = {
        "status": "SPATIAL_IGNORE_1996GT_AND_5GATES_VERIFIED",
        "n_gates_passed": gate_res["n_gates_passed"],
        "decision": gate_res["decision"],
        "raw_in_box_exposures_intercepted": taps["n_pos_box_non_fg_in_ign_raw"],
        "final_in_box_exemptions": taps["n_pos_box_non_fg_exempt_final"],
        "i_to_disjoint_net_tp": i_to_disj["net_TP_gain"],
    }
    print("[SELF-TEST PASS] src.run_spatial_ignore_probe:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Four-configuration progressive spatial-ignore probe (CERTH Split 1) and 1,996-GT transition analyzer."
    )
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data", help="Root directory containing CERTH and WGISD datasets.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Pre-registered 21-split manifest JSON.")
    parser.add_argument("--source-student-ckpt", type=Path, default=REPO_ROOT / "runs" / "source_init" / "wgisd_yolov8n" / "weights" / "best.pt")
    parser.add_argument("--teacher-cache", type=Path, default=REPO_ROOT / "runs" / "rfdetr_teacher" / "teacher_pool_caches" / "Rf_CERTH_s0.json")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs" / "spatial_ignore_probe")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["Hard-Dedup", "Spatial-Ignore (I)", "Guarded-Ignore (I-Guard)", "Disjoint-Ignore (I-Disjoint)"],
        help="Progressive spatial-ignore configurations to run.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--evaluate-only", action="store_true", help="Evaluate existing prediction JSONs in --preds-dir without training.")
    parser.add_argument("--preds-dir", type=Path, default=None, help="Prediction JSON directory for --evaluate-only (defaults to <output-dir>/probe_preds).")
    parser.add_argument("--self-test", action="store_true", help="Run zero-GPU 5-gate and 1,996-GT transition conservation self-test.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    manifest = load_splits_manifest(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = args.preds_dir or (args.output_dir / "probe_preds")
    run_logs: list[dict[str, Any]] = []

    if not args.evaluate_only:
        for arm_nm in args.arms:
            run_logs.append(
                train_spatial_ignore_probe_arm(
                    arm_name=arm_nm,
                    manifest=manifest,
                    source_student_ckpt=args.source_student_ckpt,
                    teacher_cache_path=args.teacher_cache,
                    data_root=args.data_root,
                    output_dir=args.output_dir,
                    workers=args.workers,
                )
            )

    summary_p = args.output_dir / "spatial_ignore_probe_summary.json"
    summary = evaluate_spatial_ignore_probe_predictions(
        manifest=manifest,
        preds_dir=preds_dir,
        data_root=args.data_root,
        run_logs=run_logs,
        output_json=summary_p,
    )
    print(f"[SPATIAL IGNORE PROBE SUMMARY SAVED] -> {summary_p} (arms={list(summary['pycocotools_evals'].keys())})", flush=True)


if __name__ == "__main__":
    main()

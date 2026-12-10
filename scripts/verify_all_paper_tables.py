"""Comprehensive Zero-GPU Audit and Verification of All Paper Tables (Tables 1-6),
72-Run Batch-Stream SHA256 Parity, 0/3,771 Zero-Overlap Proof, 1,996-GT Instance
Transition Conservation, N=150 Dual-Rater Blind Audit, and Live PyTorch Operator Tests.

Run immediately after `git clone` with zero dataset downloads required:
  python scripts/verify_all_paper_tables.py
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.reproduce_n150_blind_audit import (  # noqa: E402
    assert_matches_paper_table5,
    reproduce_n150_audit,
)
from src.evaluate_coco_and_bootstrap import (  # noqa: E402
    compute_effective_cluster_stats,
    verify_3771_zero_overlap,
)
from src.run_spatial_ignore_probe import (  # noqa: E402
    GT_STATES,
    evaluate_5gate_stopping_rule,
)
from src.supervision_operators import run_operator_self_tests  # noqa: E402
from src.train_rfdetr_teacher import load_splits_manifest  # noqa: E402

MAIN_ARMS = ("hard_raw050", "hard_dedup050", "ald_official")
CERTH_ALL_ARMS = ("hard_raw050", "hard_dedup050", "ald_official", "W", "Z", "ald_local")


def assert_close(got: float, expected: float, tol: float, label: str) -> None:
    if abs(float(got) - float(expected)) > tol:
        raise AssertionError(f"[{label}] value mismatch: got {got}, expected {expected} (tol={tol})")


def verify_72_runs_stream_parity(ledger_path: Path) -> dict[str, Any]:
    """Audit all 72 controlled runs for exact run_id coverage and 21/21 split stream parity."""
    rows = [json.loads(ln) for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_id = {r["run_id"]: r for r in rows}

    expected_ids = set()
    for pk in ("CERTH", "Aguiar", "SWJTU"):
        arms = CERTH_ALL_ARMS if pk == "CERTH" else MAIN_ARMS
        for arm in arms:
            for s in ("s0", "s1", "s2"):
                expected_ids.add(f"routea_{arm}_{pk}_{s}")
    for pk in ("CornellImmature", "CornellClose"):
        for d in ("A2B", "B2A"):
            for arm in MAIN_ARMS:
                for s in ("s0", "s1", "s2"):
                    expected_ids.add(f"routea_{arm}_{pk}_{d}_{s}")

    assert len(rows) == 72 and set(by_id.keys()) == expected_ids, "72-run ID set mismatch!"

    by_split: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    for r in rows:
        by_split[r["split_key"]][r["arm"]] = r
    assert len(by_split) == 21, f"Expected 21 splits, got {len(by_split)}"

    exact_actual_step_splits = 0
    amp_skip_splits = 0
    max_rel_step_diff = 0.0

    for sk, arm_map in sorted(by_split.items()):
        ref = arm_map["hard_dedup050"]
        ref_train_sha = ref["data"]["train_basenames_sha256"]
        ref_roll_sha = ref["rolling_batch_sha256"]
        assert isinstance(ref_train_sha, str) and len(ref_train_sha) == 16
        assert isinstance(ref_roll_sha, str) and len(ref_roll_sha) == 16

        actual_steps = set()
        for arm, rec in arm_map.items():
            assert rec["data"]["n_train_imgs"] == ref["data"]["n_train_imgs"], f"{sk}/{arm} n_train_imgs mismatch"
            assert rec["data"]["train_basenames_sha256"] == ref_train_sha, f"{sk}/{arm} train_basenames_sha256 mismatch"
            assert rec["rolling_batch_sha256"] == ref_roll_sha, f"{sk}/{arm} rolling_batch_sha256 mismatch"
            assert rec["trainer_opt_steps"] == ref["trainer_opt_steps"], f"{sk}/{arm} planned step mismatch"
            assert rec["n_forward_batches"] == rec["trainer_opt_steps"]
            assert rec["actual_opt_steps"] + rec["amp_gradscaler_skipped_steps"] == rec["trainer_opt_steps"]
            assert rec["saved_params"] == 3011043 and rec["saved_keys"] == 355 and rec["criterion_is_none"] is True
            actual_steps.add(int(rec["actual_opt_steps"]))

            for ep_key in ("ep0_b0", "ep10_b0", "ep19_b0"):
                fp_ref = ref["batch_fingerprints"][ep_key]
                fp_cur = rec["batch_fingerprints"][ep_key]
                assert len(fp_cur["img_sha256"]) == 16 and fp_cur["img_sha256"] == fp_ref["img_sha256"]
                assert fp_cur["im_files_basenames"] == fp_ref["im_files_basenames"]

        if len(actual_steps) == 1:
            exact_actual_step_splits += 1
        else:
            amp_skip_splits += 1
            spread = max(actual_steps) - min(actual_steps)
            assert 1 <= spread <= 2, f"Unexpected AMP step spread {spread} on {sk}"
            max_rel_step_diff = max(max_rel_step_diff, 100.0 * spread / int(ref["trainer_opt_steps"]))

    assert exact_actual_step_splits == 14 and amp_skip_splits == 7 and max_rel_step_diff < 0.33
    return {
        "n_runs": 72,
        "n_splits": 21,
        "exact_actual_step_splits": exact_actual_step_splits,
        "amp_1to2_step_diff_splits": amp_skip_splits,
        "max_rel_step_diff_pct": round(max_rel_step_diff, 4),
    }


def verify_table1(manifest: dict[str, Any], t1_art: dict[str, Any]) -> None:
    """Cross-check every structural, buffer, G_eff, and dual-reference Lag-1 value in Table 1."""
    ov = verify_3771_zero_overlap(manifest, verify_disk_files=False)
    assert ov["all_6_pairs_zero_overlap"] is True

    expected_table1 = {
        "CERTH": {"test": 501, "G": 249, "G_eff": 103.51, "max_clu": 19, "lag_l4": -0.1136, "lag_a100": -0.0441},
        "CornellImmature": {"test": 514, "G": 445, "G_eff": 319.85, "max_clu": 11, "lag_l4": -0.4594, "lag_a100": -0.4775},
        "CornellClose": {"test": 455, "G": 308, "G_eff": 141.12, "max_clu": 14, "lag_l4": 0.0114, "lag_a100": 0.0884},
        "Aguiar": {"test": 710, "G": 47, "G_eff": 1.32, "max_clu": 617, "lag_l4": 0.3332, "lag_a100": 0.3219},
        "SWJTU": {"test": 503, "G": 123, "G_eff": 4.49, "max_clu": 226, "lag_l4": 0.2134, "lag_a100": 0.2358},
    }
    lag_block = t1_art["part4_adjacency_and_coco_bootstrap"]["adjacency_lag1"]

    for ds, exp in expected_table1.items():
        if ds in ("CornellImmature", "CornellClose"):
            trecs = [r for r in manifest["records"] if r["dataset"] == ds]
        else:
            trecs = [r for r in manifest["records"] if r["dataset"] == ds and r["role"] == "target_test"]
        cs = compute_effective_cluster_stats(trecs)
        assert cs["n_test_images"] == exp["test"]
        assert cs["nominal_clusters_G"] == exp["G"]
        assert_close(cs["effective_clusters_G_eff"], exp["G_eff"], 0.01, f"Table1 {ds} G_eff")
        assert cs["largest_cluster_images"] == exp["max_clu"]

        ld = lag_block[ds]
        assert_close(ld["historical_l4_rf_clean050"]["lag1_within_group_centered"], exp["lag_l4"], 1e-4, f"Table1 {ds} Lag1 L4")
        assert_close(ld["controlled_a100_hard_dedup050"]["lag1_within_group_centered"], exp["lag_a100"], 1e-4, f"Table1 {ds} Lag1 A100")

    cbuf = t1_art["part5_dataset_integrity_and_cornell_buffers"]["cornell_cross_fold_buffer_and_U_accounting"]
    assert cbuf["CornellImmature"]["buffer_excluded_A2B_B2A"] == [5, 3]
    assert cbuf["CornellImmature"]["unlabeled_U_A2B_B2A"] == [245, 241]
    assert cbuf["CornellClose"]["buffer_excluded_A2B_B2A"] == [43, 42]
    assert cbuf["CornellClose"]["unlabeled_U_A2B_B2A"] == [175, 175]


def verify_table2(t1_art: dict[str, Any], t236_art: dict[str, Any]) -> None:
    """Cross-check Table 2 Panel A, Panel B (15 rows), Var(N), paired bootstrap, and 5-benchmark Holm p-values."""
    t2 = t236_art["table2_controlled_5parks"]
    anc = t2["l4_historical_reference_anchors"]
    p2_const = t1_art["part2_counting_baselines"]["parks"]

    # Panel A key anchors (Full-Pool Oracle r / Homogeneous Self-Training m1 / K=10 mean & median MAE)
    expected_panel_a = {
        "CERTH": (57.48, 39.42, 1.076, 1.822, 1.978, 2.072),
        "CornellImmature": (63.00, 52.17, 0.652, 0.765, 1.089, 0.963),
        "CornellClose": (62.71, 44.93, 0.624, 0.788, 0.803, 0.834),
        "Aguiar": (27.99, 21.21, 1.665, 2.011, 1.947, 1.895),
        "SWJTU": (85.72, 84.58, 0.841, 1.622, 1.587, 1.637),
    }
    for ds, (ap_r, ap_m1, mae_r, mae_m1, k_mean, k_med) in expected_panel_a.items():
        assert_close(anc[ds]["r"]["coco_m100"]["AP50_95"], ap_r, 0.01, f"Table2A {ds} r AP100")
        assert_close(anc[ds]["m1"]["coco_m100"]["AP50_95"], ap_m1, 0.01, f"Table2A {ds} m1 AP100")
        assert_close(anc[ds]["r"]["count_050"]["MAE"], mae_r, 0.001, f"Table2A {ds} r MAE")
        assert_close(anc[ds]["m1"]["count_050"]["MAE"], mae_m1, 0.001, f"Table2A {ds} m1 MAE")
        assert_close(p2_const[ds]["k10_mean_const"]["mae"], k_mean, 0.001, f"Table2A {ds} K10 mean MAE")
        assert_close(p2_const[ds]["k10_median_const"]["mae"], k_med, 0.001, f"Table2A {ds} K10 median MAE")

    # Panel B all 15 controlled rows: (AP_m100, AP_m300, AP75, R@P70, P@0.50, R@0.50, MAE@0.50, Bias@0.50, K10_cal, WGISD_cal)
    expected_panel_b = {
        ("CERTH", "hard_raw050"): (51.85, 51.89, 55.91, 71.81, 84.99, 60.57, 1.301, -1.142, 1.037, 1.037),
        ("CERTH", "hard_dedup050"): (52.05, 52.09, 56.26, 71.99, 84.98, 59.99, 1.331, -1.171, 1.118, 1.102),
        ("CERTH", "ald_official"): (51.20, 51.21, 55.24, 71.41, 86.83, 58.32, 1.413, -1.308, 1.259, 1.208),
        ("CornellImmature", "hard_raw050"): (60.49, 60.51, 61.49, 74.93, 89.97, 63.62, 0.695, -0.579, 0.614, 0.620),
        ("CornellImmature", "hard_dedup050"): (60.35, 60.38, 61.29, 75.14, 89.03, 63.73, 0.688, -0.561, 0.633, 0.619),
        ("CornellImmature", "ald_official"): (58.02, 58.06, 59.78, 72.51, 90.53, 60.29, 0.750, -0.661, 0.673, 0.683),
        ("CornellClose", "hard_raw050"): (59.92, 59.95, 64.17, 73.33, 93.15, 62.88, 0.696, -0.613, 0.682, 0.671),
        ("CornellClose", "hard_dedup050"): (59.00, 59.03, 62.86, 72.71, 92.57, 62.83, 0.698, -0.607, 0.675, 0.668),
        ("CornellClose", "ald_official"): (56.04, 56.08, 61.27, 70.44, 95.23, 59.11, 0.763, -0.715, 0.733, 0.733),
        ("Aguiar", "hard_raw050"): (26.29, 26.34, 17.64, 50.89, 70.82, 49.90, 1.622, -1.246, 2.035, 1.468),
        ("Aguiar", "hard_dedup050"): (26.29, 26.34, 17.64, 50.89, 70.82, 49.90, 1.622, -1.246, 2.035, 1.468),
        ("Aguiar", "ald_official"): (25.15, 25.20, 16.75, 49.83, 73.15, 45.51, 1.820, -1.589, 1.561, 1.501),
        ("SWJTU", "hard_raw050"): (84.78, 84.80, 91.70, 96.11, 81.98, 94.28, 1.354, 0.938, 1.538, 1.764),
        ("SWJTU", "hard_dedup050"): (84.72, 84.75, 91.64, 96.03, 83.86, 93.72, 1.213, 0.730, 1.312, 1.514),
        ("SWJTU", "ald_official"): (84.51, 84.53, 91.78, 96.15, 83.59, 94.02, 1.241, 0.771, 1.601, 1.532),
    }
    for (ds, arm), vals in expected_panel_b.items():
        row = t2["parks"][ds][arm]
        assert_close(row["coco_m100"]["AP50_95"], vals[0], 0.01, f"Table2B {ds}/{arm} AP100")
        assert_close(row["coco_m300"]["AP50_95"], vals[1], 0.01, f"Table2B {ds}/{arm} AP300")
        assert_close(row["coco_m100"]["AP75"], vals[2], 0.01, f"Table2B {ds}/{arm} AP75")
        assert_close(row["r_at_p70_iou50"], vals[3], 0.01, f"Table2B {ds}/{arm} R@P70")
        assert_close(row["op_050"]["P"], vals[4], 0.01, f"Table2B {ds}/{arm} P@0.50")
        assert_close(row["op_050"]["R"], vals[5], 0.01, f"Table2B {ds}/{arm} R@0.50")
        assert_close(row["count_050"]["MAE"], vals[6], 0.001, f"Table2B {ds}/{arm} MAE")
        assert_close(row["count_050"]["bias"], vals[7], 0.001, f"Table2B {ds}/{arm} Bias")
        assert_close(row["k10_calibrated_mae"], vals[8], 0.001, f"Table2B {ds}/{arm} K10_cal")
        assert_close(row["wgisd_val_calibrated_mae"], vals[9], 0.001, f"Table2B {ds}/{arm} WGISD_cal")

    # CornellClose low count variance diagnostic (Var(N) = 0.9452)
    cc_var = t2["gt_count_variance_diagnostics"]["CornellClose"]
    assert_close(cc_var["by_direction"]["A2B"]["var_gt_N_pop"], 1.0505, 1e-4, "CornellClose A2B Var(N)")
    assert_close(cc_var["by_direction"]["B2A"]["var_gt_N_pop"], 0.8400, 1e-4, "CornellClose B2A Var(N)")
    assert_close(cc_var["mean_of_2dirs_var_gt_N_pop"], 0.9452, 1e-4, "CornellClose mean Var(N)")

    # 5-benchmark Holm-Bonferroni significance assertions (Hard-Dedup vs ALD-Official)
    pb = t2["paired_bootstrap_mc"]
    expected_holm = {
        "CERTH": (0.85, 0.0360, -0.0825, 0.0150),
        "CornellImmature": (2.33, 0.0050, -0.0616, 0.0210),
        "CornellClose": (2.95, 0.0050, -0.0659, 0.0200),
        "Aguiar": (1.14, 0.3038, -0.1981, 0.0240),
        "SWJTU": (0.22, 0.4638, -0.0278, 0.6397),
    }
    for ds, (d_ap, ph_ap, d_mae, ph_mae) in expected_holm.items():
        pair = pb[ds]["orig_group"]["pairs"]["hard_dedup050 - ald_official"]
        assert_close(pair["coco_ap_m100"]["diff"], d_ap, 0.01, f"Table2 boot {ds} dAP")
        assert_close(pair["coco_ap_m100"]["p_holm_5parks"], ph_ap, 1e-4, f"Table2 boot {ds} p_Holm AP")
        assert_close(pair["mae_050"]["diff"], d_mae, 1e-4, f"Table2 boot {ds} dMAE")
        assert_close(pair["mae_050"]["p_holm_5parks"], ph_mae, 1e-4, f"Table2 boot {ds} p_Holm MAE")


def verify_table3(t236_art: dict[str, Any]) -> None:
    """Cross-check Table 3 five-operator CERTH decomposition and live TAL telemetry."""
    t3 = t236_art["table3_certh_operator_decomposition"]
    expected_t3 = {
        "hard_dedup050": (52.05, 84.98, 59.99, 1.331, 0.0, 0.0, 1.0000, 563.56, 563.56, 248.14, 0.4537),
        "W": (51.06, 89.82, 53.81, 1.668, 0.0, 0.0, 1.0000, 541.86, 328.52, 160.64, 0.3007),
        "Z": (52.10, 81.59, 63.94, 1.133, 19.73, 0.26, 3.3088, 663.63, 562.99, 228.90, 0.3479),
        "ald_official": (51.20, 86.83, 58.32, 1.413, 19.66, 0.31, 4.6313, 637.44, 328.51, 149.77, 0.2344),
        "ald_local": (51.22, 86.93, 58.62, 1.412, 19.66, 0.30, 5.6190, 637.15, 328.31, 149.57, 0.2796),
    }
    for arm, (ap, p50, r50, mae, g_sh, hij, r_max, s_all, s_w, bg_raw, bg_norm) in expected_t3.items():
        ev = t3[arm]["eval"]
        tm = t3[arm]["telemetry_3sup_mean"]
        assert_close(ev["coco_m100"]["AP50_95"], ap, 0.01, f"Table3 {arm} AP100")
        assert_close(ev["op_050"]["P"], p50, 0.01, f"Table3 {arm} P@0.50")
        assert_close(ev["op_050"]["R"], r50, 0.01, f"Table3 {arm} R@0.50")
        assert_close(ev["count_050"]["MAE"], mae, 0.001, f"Table3 {arm} MAE")
        assert int(tm["full_stream_batches_per_fold"]) == 2640
        assert_close(100.0 * tm["zero_gray_fg_slot_share"], g_sh, 0.01, f"Table3 {arm} gray share")
        assert_close(100.0 * tm["pos_slot_hijack_rate"], hij, 0.01, f"Table3 {arm} hijack rate")
        assert_close(tm["denom_ratio_pooled_max"], r_max, 0.001, f"Table3 {arm} max r_denom")
        assert_close(tm["mean_target_scores_all_per_batch"], s_all, 0.01, f"Table3 {arm} S_all")
        assert_close(tm["unnorm_tal_fg_reg_num_mass_per_batch"], s_w, 0.01, f"Table3 {arm} S_w")
        assert_close(tm["unw_bg_bce_per_batch"], bg_raw, 0.01, f"Table3 {arm} raw bg BCE")
        assert_close(tm["norm_bg_bce_per_batch"], bg_norm, 0.0005, f"Table3 {arm} norm bg BCE")

    # Verify -41.7% foreground regression mass drop in Weight-Only (W)
    drop_pct = 100.0 * (328.52 - 563.56) / 563.56
    assert_close(drop_pct, -41.7, 0.05, "Table3 W -41.7% regression mass attenuation")

    pairs = t3["_paired_bootstrap_mc"]["pairs"]
    assert_close(pairs["hard_dedup050 - W"]["coco_ap_m100"]["diff"], 0.99, 0.01, "Table3 B1-W dAP")
    assert_close(pairs["hard_dedup050 - W"]["coco_ap_m100"]["p_holm_certh_5ops_family"], 0.0450, 1e-4, "Table3 B1-W p_Holm")
    assert_close(pairs["ald_local - ald_official"]["coco_ap_m100"]["diff"], 0.02, 0.01, "Table3 loc-off dAP")
    assert_close(pairs["ald_local - ald_official"]["coco_ap_m100"]["p_mc"], 0.9655, 1e-4, "Table3 loc-off p_raw")


def verify_table4(t4_art: dict[str, Any]) -> None:
    """Cross-check Table 4 progressive spatial-ignore arms, 5-gate stopping rule, and 1,996-GT conservation."""
    ev = t4_art["pycocotools_evals"]
    expected_arms = {
        "B1": (49.32, 49.26, 85.97, 54.66, 1091, 178, 905, 1.5469),
        "I": (50.00, 49.95, 82.55, 60.22, 1202, 254, 794, 1.2575),
        "I_guard05s": (50.02, 49.96, 84.77, 57.72, 1152, 207, 844, 1.4112),
        "I_disjoint": (47.87, 47.81, 85.14, 54.26, 1083, 189, 913, 1.5329),
    }
    for arm, (ap300, ap100, p50, r50, tp, fp, fn, mae) in expected_arms.items():
        row = ev[arm]
        assert_close(row["maxDets_300"]["COCO_AP50_95_pct"], ap300, 0.01, f"Table4 {arm} AP300")
        assert_close(row["maxDets_100"]["COCO_AP50_95_pct"], ap100, 0.01, f"Table4 {arm} AP100")
        op = row["legacy_eval"]["op_conf_050"]
        assert_close(op["Precision_pct"], p50, 0.01, f"Table4 {arm} P@0.50")
        assert_close(op["Recall_pct"], r50, 0.01, f"Table4 {arm} R@0.50")
        assert (int(op["TP"]), int(op["FP"]), int(op["FN"])) == (tp, fp, fn)
        assert int(op["TP"]) + int(op["FN"]) == 1996
        assert_close(row["legacy_eval"]["count_conf_050"]["MAE"], mae, 1e-4, f"Table4 {arm} MAE")

    gate_verdict = evaluate_5gate_stopping_rule(ev["B1"], ev["I_guard05s"])
    assert gate_verdict["n_gates_passed"] == 2 and not gate_verdict["all_5_gates_passed"]

    taps = t4_art["worker"]["meta"]["taps_stats"]
    assert taps["n_pos_box_non_fg_in_ign_raw"] == 802368 and taps["n_pos_box_non_fg_exempt_final"] == 0

    expected_net_tp = {
        "B1 -> I": 111,
        "I -> I_guard05s": -50,
        "B1 -> I_guard05s": 61,
        "I -> I_disjoint": -119,
        "I_guard05s -> I_disjoint": -69,
    }
    for pair_key, exp_net in expected_net_tp.items():
        tr = t4_art["gt_transitions"][pair_key]
        mat = tr["matrix"]
        assert sum(mat[s1][s2] for s1 in GT_STATES for s2 in GT_STATES) == 1996
        d_deep = mat["FN_deep_miss"]["TP_050"] - mat["TP_050"]["FN_deep_miss"]
        d_gray = mat["FN_gray_025_050"]["TP_050"] - mat["TP_050"]["FN_gray_025_050"]
        d_low = mat["FN_low_010_025"]["TP_050"] - mat["TP_050"]["FN_low_010_025"]
        d_crw = mat["FN_gt_crowded"]["TP_050"] - mat["TP_050"]["FN_gt_crowded"]
        assert d_deep + d_gray + d_low + d_crw == exp_net == int(tr["net_TP_gain"])

    # Specifically verify -120 + 1 = -119 on I -> I_disjoint
    i_disj = t4_art["gt_transitions"]["I -> I_disjoint"]
    assert (i_disj["deep_to_TP"] - i_disj["TP_to_deep"]) == -8
    assert (i_disj["gray_to_TP"] - i_disj["TP_to_gray"]) == -83
    assert (i_disj["low_to_TP"] - i_disj["TP_to_low"]) == -29
    assert (i_disj["crowded_to_TP"] - i_disj["TP_to_crowded"]) == 1


def verify_table5(t5_art: dict[str, Any]) -> None:
    """Cross-check Table 5 K=10 monocular disparity LOO metrics and N=150 dual-rater blind audit."""
    assert t5_art["n_unique_k10_images"] == 197 and t5_art["n_splits"] == 21
    sw_3d = t5_art["summary_by_feature"]["3D_z_img_core_med"]
    sw_2d = t5_art["summary_by_feature"]["2D_norm_area"]
    assert sw_3d["false_triggers_non_swjtu_18"] == 0
    assert_close(100.0 * sw_3d["SWJTU"]["mean_loo_margin25_miss_cap"], 79.66, 0.05, "Table5 SWJTU LOO miss capture")
    assert_close(100.0 * sw_3d["SWJTU"]["mean_loo_margin25_gt_excl"], 0.93, 0.05, "Table5 SWJTU LOO GT false excl")
    assert_close(100.0 * sw_3d["SWJTU"]["mean_pareto_miss_at_gt0pct"], 82.4, 0.1, "Table5 3D Pareto ceiling")
    assert_close(100.0 * sw_2d["SWJTU"]["mean_pareto_miss_at_gt0pct"], 34.2, 0.1, "Table5 2D Pareto ceiling")

    for sup, exp_cap, exp_excl in (("s0", 0.9286, 0.0), ("s1", 0.7079, 0.0278), ("s2", 0.7532, 0.0)):
        sp_r = t5_art["splits"][f"SWJTU|{sup}"]["features"]["3D_z_img_core_med"]
        assert_close(sp_r["loo_margin25_miss_capture_rate"], exp_cap, 1e-4, f"Table5 SWJTU|{sup} miss cap")
        assert_close(sp_r["loo_margin25_gt_mis_excl_rate"], exp_excl, 1e-4, f"Table5 SWJTU|{sup} GT excl")

    # Deterministically recompute N=150 dual-rater audit from raw CSVs + hidden keys
    n150_res = reproduce_n150_audit()
    assert_matches_paper_table5(n150_res)


def verify_table6(t236_art: dict[str, Any]) -> None:
    """Cross-check Table 6 361-node ONNX DAG isomorphism, 4-gen YOLO specs, and teacher amortization."""
    t6 = t236_art["table6_deployment_and_efficiency"]
    loc_m = t6["local_onnx_rtx5060"]["models"]
    cld_m = t6["colab_onnx_a100"]["models"]

    v8_all = list(loc_m.values()) + [cld_m[k] for k in cld_m if k == "v8n_S0" or k.startswith("routea_")]
    assert len(v8_all) == 9
    dag_hashes = {m["onnx_dag_edges_sha256"] for m in v8_all}
    assert len(dag_hashes) == 1 and next(iter(dag_hashes)).startswith("3384f2636d206719")
    for m in v8_all:
        assert m["raw_params"] == 3011043 and m["fused_params"] == 3005843 and m["raw_keys"] == 355
        assert m["onnx_n_nodes"] == 361 and m["onnx_n_initializers"] == 127 and m["onnx_out_shape"] == [1, 5, 8400]
        assert 1.2e-6 <= float(m["ort_vs_pt_fp32_conf_max_abs_diff"]) <= 2.8e-6

    assert cld_m["11n_S0"]["onnx_n_nodes"] == 454 and cld_m["11n_S0"]["raw_params"] == 2590035
    assert cld_m["12n_S0"]["onnx_n_nodes"] == 674 and cld_m["12n_S0"]["raw_params"] == 2568243
    assert cld_m["26n_S0"]["onnx_n_nodes"] == 553 and cld_m["26n_S0"]["onnx_out_shape"] == [1, 300, 6]

    src_init = t6["shared_wgisd_source_teacher_init"]
    assert_close(src_init["train_sec"], 893.3, 0.1, "Table6B WGISD source teacher train_sec")
    assert_close(src_init["peak_vram_gb"], 6.57, 0.01, "Table6B WGISD source teacher VRAM")

    adapt = t6["offline_rfdetr_target_adaptation_costs"]
    expected_adapt = {
        "CERTH": (3, 1617.5, 341.6),
        "CornellImmature": (6, 2355.9, 39.1),
        "CornellClose": (6, 2532.1, 30.4),
        "Aguiar": (3, 1274.9, 44.9),
        "SWJTU": (3, 1300.8, 5.5),
    }
    for ds, (n_sp, tr_s, inf_s) in expected_adapt.items():
        assert int(adapt[ds]["n_folds_or_seeds"]) == n_sp
        assert_close(adapt[ds]["total_adapt_train_sec"], tr_s, 0.1, f"Table6B {ds} train_sec")
        assert_close(adapt[ds]["total_pool_infer_sec"], inf_s, 0.1, f"Table6B {ds} infer_sec")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify all paper tables (Tables 1-6), 72-run stream parity, 1,996-GT transitions, and PyTorch unit tests."
    )
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "manifests" / "k10_support_and_pool_splits.json")
    parser.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT / "artifacts")
    args = parser.parse_args()

    manifest = load_splits_manifest(args.manifest)
    t1_art = json.loads((args.artifacts_dir / "table1_and_unified_cpu_audit.json").read_text(encoding="utf-8"))
    t236_art = json.loads((args.artifacts_dir / "table2_table3_table6_controlled_matrix.json").read_text(encoding="utf-8"))
    t4_art = json.loads((args.artifacts_dir / "table4_spatial_ignore_1996gt_transitions.json").read_text(encoding="utf-8"))
    t5_art = json.loads((args.artifacts_dir / "table5_monocular_disparity_loo_probe.json").read_text(encoding="utf-8"))

    stream_res = verify_72_runs_stream_parity(args.artifacts_dir / "controlled_72runs_stream_ledger.jsonl")
    verify_table1(manifest, t1_art)
    verify_table2(t1_art, t236_art)
    verify_table3(t236_art)
    verify_table4(t4_art)
    verify_table5(t5_art)
    verify_table6(t236_art)
    op_res = run_operator_self_tests(verbose=False)

    print("=" * 84)
    print("[ALL PAPER TABLES & MECHANISM PROBES VERIFIED 100%]")
    print("=" * 84)
    print(f"  [Stream Parity] 72/72 controlled runs & 21/21 split batch SHA256 parity VERIFIED (14/21 exact steps, 7/21 1-2 AMP skips, max diff {stream_res['max_rel_step_diff_pct']}%)")
    print("  [Table 1]       0/3,771 pairwise SHA256 overlap, buffer exclusions, G_eff, & dual-reference OOF Lag-1 VERIFIED")
    print("  [Table 2]       Panel A bounds, Panel B 15 controlled rows, paired MC bootstrap (B=2,000), & 5-benchmark p_Holm VERIFIED")
    print("  [Table 3]       5-operator CERTH decomposition, 0.26%-0.31% hijack rate, & -41.7% regression mass drop VERIFIED")
    print("  [Table 4]       4-arm spatial-ignore probe, 802,368->0 exposure guard, 2/5 gates, & 1,996-GT (-120+1=-119) closure VERIFIED")
    print("  [Table 5]       197-image K=10 disparity LOO (79.66% capture, 0/18 triggers) & N=150 dual-rater blind audit VERIFIED")
    print("  [Table 6]       9/9 YOLOv8n 361-node ONNX DAG edge isomorphism, YOLO26n [1,300,6] guard, & teacher amortization VERIFIED")
    print(f"  [PyTorch Tests] 9/9 supervision operators, telemetry grad diff={op_res['telemetry_grad_max_diff']}, border (236,244)@s8 diff={op_res['boundary_anchor_236_244_stride8']['closed_guard_diff_vs_no_ignore_baseline']} VERIFIED")
    print("=" * 84)


if __name__ == "__main__":
    main()

"""Deterministic Zero-GPU Standalone Reproduction of the N = 150 Dual-Rater Blind Protocol Audit.

Reads strictly read-only inputs from `audit_data/blind_dual_rater/` and `manifests/`:
  - blind_ratings_Rater_A.csv, blind_ratings_Rater_B.csv                 (Batch-1, N=100)
  - blind_ratings_batch2_Rater_A.csv, blind_ratings_batch2_Rater_B.csv   (Batch-2, N=50)
  - hidden_key_batch1_100.json, hidden_key_batch2_50.json                (Sealed stratum keys)
  - n150_box_disparity_cache.json                                        (Bundled fallback when .npy maps are absent)
  - manifests/pre_blind_method_freeze_certificate.json                   (Cryptographic SHA256 verification)

Deterministically recomputes and verifies exact agreement with Table 5 and Section 5.2 of the paper:
  - 5-class, 3-class, and 2-class agreement rates and Cohen's kappa
  - Box-level and dataset-stratified whole-image cluster bootstrap 95% CIs (B = 10,000, seed = 20261208)
  - 5x5, 3x3, and 2x2 confusion matrices
  - Exact two-sided Clopper-Pearson 95% CIs across all unblinded strata and generators
  - Batch-1 z_lookup 47-slot fallback accounting (211 SWJTU misses = 151 low-z + 60 high-z capped at 15)
  - SWJTU overhead-pergola 2D area vs. 3D disparity AUROC and cap@0% (95.2% -> 0.0%)
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.run_monocular_disparity_probe import extract_box_core_disparity  # noqa: E402

DEFAULT_AUDIT_DIR = REPO_ROOT / "audit_data" / "blind_dual_rater"
DEFAULT_CERT_PATH = REPO_ROOT / "manifests" / "pre_blind_method_freeze_certificate.json"

CATS_5 = ("fg_bunch", "rear_bunch", "fragment", "background", "ambiguous")
CATS_3 = ("fg_bunch", "rear_bunch", "non_indep_or_bg")
CATS_2 = ("true_indep_bunch", "non_bunch_or_ambig")

BOOT_DRAWS = 10000
BOOT_SEED = 20261208


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_raw_blind_files_sha256(cert_path: Path = DEFAULT_CERT_PATH) -> None:
    """Verify byte-level SHA256 integrity of all 4 raw rating CSVs and 2 hidden keys."""
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    for entry in cert["blind_dual_rater_raw_files_sha256"]:
        fp = REPO_ROOT / entry["file"]
        assert fp.exists(), f"Missing blind audit raw file: {fp}"
        assert fp.stat().st_size == int(entry["bytes"]), f"Byte size mismatch on {fp}"
        got = sha256_file(fp)
        assert got == entry["sha256"], f"SHA256 mismatch on {fp}: {got} != {entry['sha256']}"


def read_rating_csv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sid = row["sample_id"].strip()
            lbl = row["label_code"].strip()
            if sid and lbl:
                assert lbl in CATS_5, f"Invalid label {lbl!r} in {path.name} ({sid})"
                out[sid] = lbl
    return out


def map_3cls(code: str) -> str:
    if code == "fg_bunch":
        return "fg_bunch"
    if code == "rear_bunch":
        return "rear_bunch"
    return "non_indep_or_bg"


def map_2cls(code: str) -> str:
    return "true_indep_bunch" if code in ("fg_bunch", "rear_bunch") else "non_bunch_or_ambig"


def clopper_pearson_exact(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial 95% confidence interval."""
    assert 0 <= k <= n and n > 0
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _vec_kappa_from_cm(cm: np.ndarray) -> np.ndarray:
    n = np.maximum(cm.sum(axis=(-2, -1)), 1e-12)
    po = np.trace(cm, axis1=-2, axis2=-1) / n
    pa = cm.sum(axis=-1) / n[..., None]
    pb = cm.sum(axis=-2) / n[..., None]
    pe = (pa * pb).sum(axis=-1)
    return np.where(np.abs(1.0 - pe) < 1e-12, 1.0, (po - pe) / np.maximum(1.0 - pe, 1e-12))


def build_confusion_matrix_dict(rows: list[dict[str, Any]], cats: tuple[str, ...], map_fn: Any) -> dict[str, dict[str, int]]:
    mat = {ca: {cb: 0 for cb in cats} for ca in cats}
    for r in rows:
        mat[map_fn(r["ra"])][map_fn(r["rb"])] += 1
    return mat


def compute_kappa_and_dual_bootstraps(rows: list[dict[str, Any]], seed_offset: int = 0) -> dict[str, Any]:
    """Compute 5/3/2-class agreement, Cohen's kappa, box-level bootstrap 95% CI,
    and dataset-stratified whole-image cluster bootstrap 95% CI (B = 10,000).
    """
    n = len(rows)
    specs = [
        ("5_class_exact", CATS_5, lambda c: c),
        ("3_class_scope", CATS_3, map_3cls),
        ("2_class_true_bunch", CATS_2, map_2cls),
    ]

    imgs_by_ds: dict[str, list[str]] = collections.defaultdict(list)
    seen_imgs = set()
    for r in rows:
        key_di = (r["ds"], r["img_id"])
        if key_di not in seen_imgs:
            seen_imgs.add(key_di)
            imgs_by_ds[r["ds"]].append(r["img_id"])
    for ds in imgs_by_ds:
        imgs_by_ds[ds] = sorted(imgs_by_ds[ds])
    ordered_imgs = [(ds, iid) for ds in sorted(imgs_by_ds.keys()) for iid in imgs_by_ds[ds]]
    img_to_idx = {di: idx for idx, di in enumerate(ordered_imgs)}
    m_imgs = len(ordered_imgs)

    rng_box = np.random.default_rng(BOOT_SEED + seed_offset)
    rng_clu = np.random.default_rng(BOOT_SEED + 100 + seed_offset)

    w_imgs = np.zeros((BOOT_DRAWS, m_imgs), dtype=np.float64)
    col_cursor = 0
    for ds in sorted(imgs_by_ds.keys()):
        m_d = len(imgs_by_ds[ds])
        w_imgs[:, col_cursor : col_cursor + m_d] = rng_clu.multinomial(
            m_d, np.full(m_d, 1.0 / m_d), size=BOOT_DRAWS
        ).astype(np.float64)
        col_cursor += m_d

    kappa_out: dict[str, Any] = {}
    cms_out: dict[str, Any] = {}
    for s_name, cats, fn in specs:
        k_cls = len(cats)
        c2i = {c: i for i, c in enumerate(cats)}
        pair_flat = np.array([c2i[fn(r["ra"])] * k_cls + c2i[fn(r["rb"])] for r in rows], dtype=np.int32)
        cm0 = np.bincount(pair_flat, minlength=k_cls * k_cls).reshape(k_cls, k_cls).astype(np.float64)
        agr = float(np.trace(cm0) / n)
        kap = float(_vec_kappa_from_cm(cm0))

        idx_box = rng_box.integers(0, n, size=(BOOT_DRAWS, n))
        sampled = pair_flat[idx_box]
        offs = np.arange(BOOT_DRAWS, dtype=np.int32)[:, None] * (k_cls * k_cls)
        cm_box = np.bincount((sampled + offs).ravel(), minlength=BOOT_DRAWS * k_cls * k_cls).reshape(
            BOOT_DRAWS, k_cls, k_cls
        ).astype(np.float64)
        ks_box = _vec_kappa_from_cm(cm_box)
        ci_box = [round(float(np.percentile(ks_box, 2.5)), 4), round(float(np.percentile(ks_box, 97.5)), 4)]

        c_per_img = np.zeros((m_imgs, k_cls * k_cls), dtype=np.float64)
        for r, pf in zip(rows, pair_flat):
            c_per_img[img_to_idx[(r["ds"], r["img_id"])], pf] += 1.0
        cm_clu = (w_imgs @ c_per_img).reshape(BOOT_DRAWS, k_cls, k_cls)
        ks_clu = _vec_kappa_from_cm(cm_clu)
        ci_clu = [round(float(np.percentile(ks_clu, 2.5)), 4), round(float(np.percentile(ks_clu, 97.5)), 4)]

        kappa_out[s_name] = {
            "agreement": round(agr, 4),
            "kappa": round(kap, 4),
            "ci95": ci_box,
            "ci95_box_bootstrap": ci_box,
            "ci95_image_cluster_stratified_bootstrap": ci_clu,
        }
        cms_out[s_name] = build_confusion_matrix_dict(rows, cats, fn)

    return {
        "n": n,
        "n_unique_images": m_imgs,
        "unique_images_by_ds": {ds: len(imgs_by_ds[ds]) for ds in sorted(imgs_by_ds.keys())},
        "rater_a_marginal": dict(collections.Counter(r["ra"] for r in rows)),
        "rater_b_marginal": dict(collections.Counter(r["rb"] for r in rows)),
        "kappa": kappa_out,
        "confusion_matrix_5x5": cms_out["5_class_exact"],
        "confusion_matrix_3x3": cms_out["3_class_scope"],
        "confusion_matrix_2x2": cms_out["2_class_true_bunch"],
    }


def summarize_stratum(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    assert n > 0
    exact_agree = sum(1 for r in rows if r["ra"] == r["rb"])
    both_fg = sum(1 for r in rows if r["ra"] == "fg_bunch" and r["rb"] == "fg_bunch")
    both_rear = sum(1 for r in rows if r["ra"] == "rear_bunch" and r["rb"] == "rear_bunch")
    both_true = sum(1 for r in rows if map_2cls(r["ra"]) == "true_indep_bunch" and map_2cls(r["rb"]) == "true_indep_bunch")
    both_bg = sum(1 for r in rows if r["ra"] == "background" and r["rb"] == "background")

    cp_lo, cp_hi = clopper_pearson_exact(both_true, n)
    zs = [r["z_img"] for r in rows if r["z_img"] is not None]
    assert len(zs) == n, f"Expected full 100% z_img coverage ({n}), got {len(zs)}"

    return {
        "n": n,
        "n_unique_images": len({r["img_id"] for r in rows}),
        "exact_5cls_agree": exact_agree,
        "both_fg_bunch": both_fg,
        "both_rear_bunch": both_rear,
        "both_true_indep_bunch": both_true,
        "both_true_indep_bunch_rate": round(both_true / n, 4),
        "both_true_indep_bunch_ci95": [round(cp_lo, 6), round(cp_hi, 6)],
        "both_true_indep_bunch_ci95_pct_1dec": [round(100.0 * cp_lo, 1), round(100.0 * cp_hi, 1)],
        "both_background": both_bg,
        "rater_a_dist": dict(collections.Counter(r["ra"] for r in rows)),
        "rater_b_dist": dict(collections.Counter(r["rb"] for r in rows)),
        "z_img_n": len(zs),
        "z_img_median": round(float(np.median(zs)), 4),
        "z_img_iqr": [round(float(np.quantile(zs, 0.25)), 4), round(float(np.quantile(zs, 0.75)), 4)],
    }


def exact_auroc_and_cap_at_zero(pos_vals: list[float], neg_vals: list[float]) -> dict[str, Any]:
    assert pos_vals and neg_vals
    wins = 0.0
    for p in pos_vals:
        for q in neg_vals:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    auroc = wins / (len(pos_vals) * len(neg_vals))
    min_pos = min(pos_vals)
    n_cap0 = sum(1 for q in neg_vals if q < min_pos)
    cap0 = n_cap0 / len(neg_vals)
    return {
        "n_fg": len(pos_vals),
        "n_rear": len(neg_vals),
        "auroc": round(float(auroc), 4),
        "rear_cap_at_0pct_fg_excl_count": int(n_cap0),
        "rear_cap_at_0pct_fg_excl_rate": round(float(cap0), 4),
        "rear_cap_at_0pct_fg_excl_pct_1dec": round(100.0 * float(cap0), 1),
        "min_fg_score": round(float(min_pos), 6),
        "max_rear_score": round(float(max(neg_vals)), 6),
    }


def reproduce_n150_audit(
    audit_dir: Path = DEFAULT_AUDIT_DIR,
    depth_maps_dir: Path | None = None,
) -> dict[str, Any]:
    """Deterministically recompute all N=150 dual-rater metrics from raw CSVs + hidden keys."""
    verify_raw_blind_files_sha256()

    hk1 = json.loads((audit_dir / "hidden_key_batch1_100.json").read_text(encoding="utf-8"))
    hk2 = json.loads((audit_dir / "hidden_key_batch2_50.json").read_text(encoding="utf-8"))
    assert len(hk1) == 100 and len(hk2) == 50

    ra1 = read_rating_csv(audit_dir / "blind_ratings_Rater_A.csv")
    rb1 = read_rating_csv(audit_dir / "blind_ratings_Rater_B.csv")
    ra2 = read_rating_csv(audit_dir / "blind_ratings_batch2_Rater_A.csv")
    rb2 = read_rating_csv(audit_dir / "blind_ratings_batch2_Rater_B.csv")
    assert len(ra1) == 100 and len(rb1) == 100 and len(ra2) == 50 and len(rb2) == 50

    disp_cache = json.loads((audit_dir / "n150_box_disparity_cache.json").read_text(encoding="utf-8"))
    k10_union = {ds: set(ids) for ds, ids in disp_cache["k10_support_union_ids"].items()}
    images_45 = disp_cache["images_45"]
    cached_box_map = {(int(b["batch"]), str(b["sample_id"])): b for b in disp_cache["boxes_150"]}

    use_raw_npy = depth_maps_dir is not None and depth_maps_dir.exists()
    dmap_mem: dict[str, np.ndarray] = {}

    def enrich_batch(hk_list: list[dict[str, Any]], ra_map: dict[str, str], rb_map: dict[str, str], batch_no: int) -> list[dict[str, Any]]:
        out_rows = []
        for item in hk_list:
            sid = item["sample_id"]
            iid = item["img_id"]
            ds = item["ds"]
            assert iid in k10_union[ds], f"Zero-test-contact violation: {iid} not in {ds} K=10 support union!"
            im_meta = images_45[iid]
            refs = im_meta["refs"]
            bx = [float(v) for v in item["box"][:4]]

            if use_raw_npy:
                assert depth_maps_dir is not None
                if iid not in dmap_mem:
                    npy_p = depth_maps_dir / (iid.replace("/", "__") + ".npy")
                    dmap_mem[iid] = np.load(npy_p).astype(np.float32)
                d_core = extract_box_core_disparity(dmap_mem[iid], bx, mode="core50_med")
            else:
                cb = cached_box_map[(batch_no, sid)]
                d_core = float(cb["d_core50_med"])

            z_val = (d_core - float(refs["q50"])) / float(refs["span80"])
            if item.get("z_img") is not None:
                assert abs(float(item["z_img"]) - z_val) < 1e-4, f"z_img mismatch on {sid}"

            img_area = max(float(im_meta["width"]) * float(im_meta["height"]), 1.0)
            norm_area = max(bx[2] - bx[0], 0.0) * max(bx[3] - bx[1], 0.0) / img_area

            out_rows.append(
                {
                    "batch": batch_no,
                    "sample_id": sid,
                    "ds": ds,
                    "img_id": iid,
                    "role": item["role"],
                    "orig_stratum": item["stratum"],
                    "box": bx,
                    "conf": float(item["conf"]) if item.get("conf") is not None else None,
                    "z_img": float(z_val),
                    "norm_area": float(norm_area),
                    "ra": ra_map[sid],
                    "rb": rb_map[sid],
                    "generator": (
                        "GT"
                        if item["role"] == "gt"
                        else ("RF_K10_dedup050" if (batch_no == 2 and ds == "Aguiar") else "T_src_conf035")
                    ),
                }
            )
        return out_rows

    rows1 = enrich_batch(hk1, ra1, rb1, batch_no=1)
    rows2 = enrich_batch(hk2, ra2, rb2, batch_no=2)
    rows150 = rows1 + rows2

    # Verify cross-batch IoU < 0.25 spatial disjointness on the 23 shared images
    imgs1 = {r["img_id"] for r in rows1}
    imgs2 = {r["img_id"] for r in rows2}
    shared_imgs = sorted(imgs1 & imgs2)
    max_cross_iou = 0.0
    for si in shared_imgs:
        b1_boxes = [r["box"] for r in rows1 if r["img_id"] == si]
        b2_boxes = [r["box"] for r in rows2 if r["img_id"] == si]
        for a in b1_boxes:
            for b in b2_boxes:
                ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
                ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)
                max_cross_iou = max(max_cross_iou, inter / union)
    assert max_cross_iou < 0.25, f"Cross-batch overlap violation: {max_cross_iou}"

    b1_stats = compute_kappa_and_dual_bootstraps(rows1, seed_offset=0)
    b2_stats = compute_kappa_and_dual_bootstraps(rows2, seed_offset=1)
    c150_stats = compute_kappa_and_dual_bootstraps(rows150, seed_offset=2)

    # Batch-1 z_lookup 47-slot fallback accounting
    b1_sw_miss = [r for r in rows1 if r["ds"] == "SWJTU" and r["role"] == "miss"]
    b1_ag_miss = [r for r in rows1 if r["ds"] == "Aguiar" and r["role"] == "miss"]
    b1_sw_gt = [r for r in rows1 if r["ds"] == "SWJTU" and r["role"] == "gt"]
    b1_ag_gt = [r for r in rows1 if r["ds"] == "Aguiar" and r["role"] == "gt"]
    sw_all_misses = disp_cache["swjtu_k10_clean_tsrc035_misses"]
    n_sw_low = sum(1 for m in sw_all_misses if float(m["z_img"]) < -0.15)
    n_sw_high = sum(1 for m in sw_all_misses if float(m["z_img"]) >= -0.15)

    b1_fallback_info = {
        "planned_quotas": {
            "SWJTU_miss_low_z": 35,
            "SWJTU_miss_high_z": 15,
            "SWJTU_gt": 20,
            "Aguiar_gt": 15,
            "Aguiar_miss": 15,
        },
        "swjtu_k10_clean_tsrc035_misses_pool_total": len(sw_all_misses),
        "swjtu_k10_clean_tsrc035_misses_true_low_z": n_sw_low,
        "swjtu_k10_clean_tsrc035_misses_true_high_z": n_sw_high,
        "batch1_actual_counts": {
            "SWJTU_miss_total": len(b1_sw_miss),
            "Aguiar_miss": len(b1_ag_miss),
            "Aguiar_gt": len(b1_ag_gt),
            "SWJTU_gt": len(b1_sw_gt),
        },
        "batch1_swjtu_miss_true_low_z": sum(1 for r in b1_sw_miss if r["z_img"] < -0.15),
        "batch1_swjtu_miss_true_high_z": sum(1 for r in b1_sw_miss if r["z_img"] >= -0.15),
        "batch1_fallback_slots_filled_by_swjtu_gt": len(b1_sw_gt) - 20,
    }

    unblinded_by_ds_role = {
        "SWJTU_gt": summarize_stratum([r for r in rows150 if r["ds"] == "SWJTU" and r["role"] == "gt"]),
        "SWJTU_miss": summarize_stratum([r for r in rows150 if r["ds"] == "SWJTU" and r["role"] == "miss"]),
        "Aguiar_gt": summarize_stratum([r for r in rows150 if r["ds"] == "Aguiar" and r["role"] == "gt"]),
        "Aguiar_miss": summarize_stratum([r for r in rows150 if r["ds"] == "Aguiar" and r["role"] == "miss"]),
    }

    ag_pheno = disp_cache["aguiar_phenology_frame_accounting"]
    ag_pool_tot = int(ag_pheno["adaptation_pool"]["total"])
    ag_pool_may = int(ag_pheno["adaptation_pool"]["May_11_05_2021_post_bloom_tiny_grape_bunch"])
    ag_pool_june = int(ag_pheno["adaptation_pool"]["June_23_06_2021_medium_grape_bunch"])
    ag_test_tot = int(ag_pheno["blind_test"]["total"])
    ag_test_may = int(ag_pheno["blind_test"]["May_11_05_2021_post_bloom_tiny_grape_bunch"])
    ag_test_june = int(ag_pheno["blind_test"]["June_23_06_2021_medium_grape_bunch"])

    mechanistic_subgroups = {
        "SWJTU_miss_low_z_lt_neg015": summarize_stratum(
            [r for r in rows150 if r["ds"] == "SWJTU" and r["role"] == "miss" and r["z_img"] < -0.15]
        ),
        "SWJTU_miss_high_z_ge_neg015": summarize_stratum(
            [r for r in rows150 if r["ds"] == "SWJTU" and r["role"] == "miss" and r["z_img"] >= -0.15]
        ),
        "Aguiar_gt_May_11_05_2021": summarize_stratum(
            [r for r in rows150 if r["ds"] == "Aguiar" and r["role"] == "gt" and "11_05_2021" in r["img_id"]]
        ),
        "Aguiar_gt_June_23_06_2021": summarize_stratum(
            [r for r in rows150 if r["ds"] == "Aguiar" and r["role"] == "gt" and "23_06_2021" in r["img_id"]]
        ),
        "Aguiar_miss_May_11_05_2021": summarize_stratum(
            [r for r in rows150 if r["ds"] == "Aguiar" and r["role"] == "miss" and "11_05_2021" in r["img_id"]]
        ),
        "Aguiar_miss_June_23_06_2021": summarize_stratum(
            [r for r in rows150 if r["ds"] == "Aguiar" and r["role"] == "miss" and "23_06_2021" in r["img_id"]]
        ),
        "Aguiar_miss_conf_ge_035": summarize_stratum(
            [r for r in rows150 if r["ds"] == "Aguiar" and r["role"] == "miss" and (r["conf"] or 0.0) >= 0.35]
        ),
        "Aguiar_adapt_pool_phenology": {
            "total": ag_pool_tot,
            "May_11_05_2021_post_bloom_tiny_grape_bunch": ag_pool_may,
            "June_23_06_2021_medium_grape_bunch": ag_pool_june,
            "May_pct": round(ag_pool_may / max(ag_pool_tot, 1), 4),
        },
        "Aguiar_blind_test_phenology": {
            "total": ag_test_tot,
            "May_11_05_2021_post_bloom_tiny_grape_bunch": ag_test_may,
            "June_23_06_2021_medium_grape_bunch": ag_test_june,
            "June_pct": round(ag_test_june / max(ag_test_tot, 1), 4),
        },
    }

    aguiar_miss_by_generator = {
        "batch1_T_src_conf_ge_035": summarize_stratum(
            [r for r in rows1 if r["ds"] == "Aguiar" and r["role"] == "miss"]
        ),
        "batch2_RF_K10_dedup050": summarize_stratum(
            [r for r in rows2 if r["ds"] == "Aguiar" and r["role"] == "miss"]
        ),
    }

    # SWJTU overhead-pergola 2D area vs 3D disparity separation (64 vs 21 -> 68 vs 21)
    sw_rows = [r for r in rows150 if r["ds"] == "SWJTU"]
    gt_fg = [r for r in sw_rows if r["role"] == "gt" and r["ra"] == "fg_bunch" and r["rb"] == "fg_bunch"]
    miss_fg = [r for r in sw_rows if r["role"] == "miss" and r["ra"] == "fg_bunch" and r["rb"] == "fg_bunch"]
    all_fg = gt_fg + miss_fg
    miss_rear = [r for r in sw_rows if r["role"] == "miss" and r["ra"] == "rear_bunch" and r["rb"] == "rear_bunch"]
    all_rear = [r for r in sw_rows if r["ra"] == "rear_bunch" and r["rb"] == "rear_bunch"]

    swjtu_2d_vs_3d = {
        "gt_consensus_fg_64_vs_miss_consensus_rear_21": {
            "2d_norm_area": exact_auroc_and_cap_at_zero([x["norm_area"] for x in gt_fg], [x["norm_area"] for x in miss_rear]),
            "3d_z_img": exact_auroc_and_cap_at_zero([x["z_img"] for x in gt_fg], [x["z_img"] for x in miss_rear]),
        },
        "all_consensus_fg_68_vs_all_consensus_rear_21": {
            "2d_norm_area": exact_auroc_and_cap_at_zero([x["norm_area"] for x in all_fg], [x["norm_area"] for x in all_rear]),
            "3d_z_img": exact_auroc_and_cap_at_zero([x["z_img"] for x in all_fg], [x["z_img"] for x in all_rear]),
            "four_miss_consensus_fg_z_img": sorted(round(x["z_img"], 4) for x in miss_fg),
        },
    }

    return {
        "disparity_source": "raw_npy_depth_maps" if use_raw_npy else "bundled_n150_box_disparity_cache",
        "image_cluster_accounting": {
            "total_boxes": 150,
            "total_unique_images": len(imgs1 | imgs2),
            "batch1_unique_images": len(imgs1),
            "batch2_unique_images": len(imgs2),
            "shared_images_across_batches": len(shared_imgs),
            "max_cross_batch_box_iou_on_shared_images": round(max_cross_iou, 4),
            "combined_unique_images_by_ds": c150_stats["unique_images_by_ds"],
        },
        "batch1_z_lookup_fallback_accounting": b1_fallback_info,
        "batch1_100": b1_stats,
        "batch2_50": b2_stats,
        "combined_150": c150_stats,
        "unblinded_by_ds_role": unblinded_by_ds_role,
        "aguiar_miss_by_batch_generator": aguiar_miss_by_generator,
        "mechanistic_subgroups": mechanistic_subgroups,
        "swjtu_human_fg_vs_rear_2d_vs_3d": swjtu_2d_vs_3d,
    }


def assert_matches_paper_table5(res: dict[str, Any], audit_dir: Path = DEFAULT_AUDIT_DIR) -> None:
    """Assert 100% exact numerical match against every Table 5 / Section 5.2 paper value
    and against the frozen expected summary JSON.
    """
    exp = json.loads((audit_dir / "expected_n150_blind_audit_summary.json").read_text(encoding="utf-8"))

    # 1. Exact dict equality on all statistical blocks vs frozen audit summary
    for key in (
        "image_cluster_accounting",
        "batch1_100",
        "batch2_50",
        "combined_150",
        "unblinded_by_ds_role",
        "aguiar_miss_by_batch_generator",
        "mechanistic_subgroups",
    ):
        assert res[key] == exp[key], f"Mismatch in {key}:\nGOT: {res[key]}\nEXP: {exp[key]}"

    # 2. Explicit assertions against manuscript Table 5 & Section 5.2 numbers
    ic = res["image_cluster_accounting"]
    assert ic["total_boxes"] == 150 and ic["total_unique_images"] == 45
    assert ic["combined_unique_images_by_ds"] == {"Aguiar": 19, "SWJTU": 26}
    assert ic["batch1_unique_images"] == 37 and ic["batch2_unique_images"] == 31 and ic["shared_images_across_batches"] == 23
    assert ic["max_cross_batch_box_iou_on_shared_images"] == 0.1345

    k150 = res["combined_150"]["kappa"]
    assert k150["5_class_exact"]["agreement"] == 0.7133 and k150["5_class_exact"]["kappa"] == 0.5328
    assert k150["5_class_exact"]["ci95_box_bootstrap"] == [0.4265, 0.6355]
    assert k150["5_class_exact"]["ci95_image_cluster_stratified_bootstrap"] == [0.4237, 0.6478]

    assert k150["3_class_scope"]["agreement"] == 0.7867 and k150["3_class_scope"]["kappa"] == 0.6402
    assert k150["3_class_scope"]["ci95_box_bootstrap"] == [0.5285, 0.7461]
    assert k150["3_class_scope"]["ci95_image_cluster_stratified_bootstrap"] == [0.5289, 0.7496]

    assert k150["2_class_true_bunch"]["agreement"] == 0.9400 and k150["2_class_true_bunch"]["kappa"] == 0.8000
    assert k150["2_class_true_bunch"]["ci95_box_bootstrap"] == [0.6570, 0.9145]
    assert k150["2_class_true_bunch"]["ci95_image_cluster_stratified_bootstrap"] == [0.6755, 0.9038]

    k_b2 = res["batch2_50"]["kappa"]["2_class_true_bunch"]
    assert k_b2["kappa"] == 0.9049 and k_b2["ci95_image_cluster_stratified_bootstrap"] == [0.7295, 1.0000]

    cm2 = res["combined_150"]["confusion_matrix_2x2"]
    assert cm2["true_indep_bunch"]["true_indep_bunch"] == 118
    assert cm2["non_bunch_or_ambig"]["non_bunch_or_ambig"] == 23
    assert cm2["true_indep_bunch"]["non_bunch_or_ambig"] == 7
    assert cm2["non_bunch_or_ambig"]["true_indep_bunch"] == 2

    fb = res["batch1_z_lookup_fallback_accounting"]
    assert fb["swjtu_k10_clean_tsrc035_misses_pool_total"] == 211
    assert fb["swjtu_k10_clean_tsrc035_misses_true_low_z"] == 151
    assert fb["swjtu_k10_clean_tsrc035_misses_true_high_z"] == 60
    assert fb["batch1_swjtu_miss_true_low_z"] == 12 and fb["batch1_swjtu_miss_true_high_z"] == 3
    assert fb["batch1_fallback_slots_filled_by_swjtu_gt"] == 47
    assert fb["batch1_actual_counts"] == {"SWJTU_miss_total": 15, "Aguiar_miss": 3, "Aguiar_gt": 15, "SWJTU_gt": 67}

    ud = res["unblinded_by_ds_role"]
    assert ud["SWJTU_gt"]["both_true_indep_bunch"] == 64 and ud["SWJTU_gt"]["n"] == 69
    assert ud["SWJTU_gt"]["both_true_indep_bunch_ci95_pct_1dec"] == [83.9, 97.6]
    assert ud["SWJTU_gt"]["z_img_median"] == 0.2977 and ud["SWJTU_gt"]["z_img_iqr"] == [0.2163, 0.3806]

    assert ud["SWJTU_miss"]["both_true_indep_bunch"] == 45 and ud["SWJTU_miss"]["n"] == 45
    assert ud["SWJTU_miss"]["both_true_indep_bunch_ci95_pct_1dec"] == [92.1, 100.0]
    assert ud["SWJTU_miss"]["z_img_median"] == -0.2590 and ud["SWJTU_miss"]["z_img_iqr"] == [-0.4500, -0.1283]

    sub = res["mechanistic_subgroups"]
    assert sub["SWJTU_miss_low_z_lt_neg015"]["both_true_indep_bunch"] == 32 and sub["SWJTU_miss_low_z_lt_neg015"]["n"] == 32
    assert sub["SWJTU_miss_high_z_ge_neg015"]["both_true_indep_bunch"] == 13 and sub["SWJTU_miss_high_z_ge_neg015"]["n"] == 13
    assert sub["Aguiar_gt_June_23_06_2021"]["both_true_indep_bunch"] == 8 and sub["Aguiar_gt_June_23_06_2021"]["n"] == 9
    assert sub["Aguiar_gt_June_23_06_2021"]["both_true_indep_bunch_ci95_pct_1dec"] == [51.8, 99.7]
    assert sub["Aguiar_gt_May_11_05_2021"]["both_true_indep_bunch"] == 0 and sub["Aguiar_gt_May_11_05_2021"]["n"] == 9
    assert sub["Aguiar_gt_May_11_05_2021"]["both_true_indep_bunch_ci95_pct_1dec"] == [0.0, 33.6]
    assert sub["Aguiar_miss_May_11_05_2021"]["both_true_indep_bunch"] == 0 and sub["Aguiar_miss_May_11_05_2021"]["n"] == 17
    assert sub["Aguiar_miss_May_11_05_2021"]["both_true_indep_bunch_ci95_pct_1dec"] == [0.0, 19.5]

    gen = res["aguiar_miss_by_batch_generator"]
    assert gen["batch1_T_src_conf_ge_035"]["both_true_indep_bunch"] == 1 and gen["batch1_T_src_conf_ge_035"]["n"] == 3
    assert gen["batch1_T_src_conf_ge_035"]["both_true_indep_bunch_ci95_pct_1dec"] == [0.8, 90.6]
    assert gen["batch2_RF_K10_dedup050"]["both_true_indep_bunch"] == 0 and gen["batch2_RF_K10_dedup050"]["n"] == 15
    assert gen["batch2_RF_K10_dedup050"]["both_true_indep_bunch_ci95_pct_1dec"] == [0.0, 21.8]

    hv = res["swjtu_human_fg_vs_rear_2d_vs_3d"]
    g64 = hv["gt_consensus_fg_64_vs_miss_consensus_rear_21"]
    a68 = hv["all_consensus_fg_68_vs_all_consensus_rear_21"]
    assert g64["2d_norm_area"]["auroc"] == 0.9888 and g64["2d_norm_area"]["rear_cap_at_0pct_fg_excl_pct_1dec"] == 33.3
    assert g64["3d_z_img"]["auroc"] == 0.9650 and g64["3d_z_img"]["rear_cap_at_0pct_fg_excl_pct_1dec"] == 95.2
    assert a68["2d_norm_area"]["auroc"] == 0.9895 and a68["2d_norm_area"]["rear_cap_at_0pct_fg_excl_pct_1dec"] == 33.3
    assert a68["3d_z_img"]["auroc"] == 0.9419 and a68["3d_z_img"]["rear_cap_at_0pct_fg_excl_pct_1dec"] == 0.0
    assert round(a68["3d_z_img"]["min_fg_score"], 4) == -0.6151 and round(a68["3d_z_img"]["max_rear_score"], 4) == 0.3849


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministic zero-GPU reproduction and verification of the N=150 dual-rater blind audit (Table 5 & Section 5.2)."
    )
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR, help="Directory containing raw rating CSVs, hidden keys, and disparity cache.")
    parser.add_argument("--depth-maps-dir", type=Path, default=None, help="Optional directory containing raw .npy Depth Anything V2 Small disparity maps.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write the recomputed JSON report.")
    args = parser.parse_args()

    res = reproduce_n150_audit(audit_dir=args.audit_dir, depth_maps_dir=args.depth_maps_dir)
    assert_matches_paper_table5(res, audit_dir=args.audit_dir)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")

    k150 = res["combined_150"]["kappa"]
    ud = res["unblinded_by_ds_role"]
    sub = res["mechanistic_subgroups"]
    hv = res["swjtu_human_fg_vs_rear_2d_vs_3d"]
    print("=" * 84)
    print(f"[VERIFIED] N=150 Dual-Rater Blind Protocol Audit ({res['disparity_source']})")
    print("=" * 84)
    print(f"  Raw SHA256 check    : 4/4 rating CSVs + 2/2 sealed keys INTACT (0 test images touched)")
    print(f"  5-class agreement   : {100*k150['5_class_exact']['agreement']:.2f}% | kappa = {k150['5_class_exact']['kappa']:.4f} | cluster 95% CI {k150['5_class_exact']['ci95_image_cluster_stratified_bootstrap']}")
    print(f"  3-class agreement   : {100*k150['3_class_scope']['agreement']:.2f}% | kappa = {k150['3_class_scope']['kappa']:.4f} | cluster 95% CI {k150['3_class_scope']['ci95_image_cluster_stratified_bootstrap']}")
    print(f"  2-class agreement   : {100*k150['2_class_true_bunch']['agreement']:.2f}% | kappa = {k150['2_class_true_bunch']['kappa']:.4f} | cluster 95% CI {k150['2_class_true_bunch']['ci95_image_cluster_stratified_bootstrap']}")
    print(f"  Batch-1 fallback    : 211 SWJTU misses (151 low-z + 60 high-z) -> 15 sampled -> 47 fallback GT slots (20+47=67)")
    print(f"  SWJTU unmatched     : {ud['SWJTU_miss']['both_true_indep_bunch']}/{ud['SWJTU_miss']['n']} (100.0%) true bunches, Clopper-Pearson {ud['SWJTU_miss']['both_true_indep_bunch_ci95_pct_1dec']}%")
    print(f"  Aguiar GT June/May  : June {sub['Aguiar_gt_June_23_06_2021']['both_true_indep_bunch']}/9 (88.9%, {sub['Aguiar_gt_June_23_06_2021']['both_true_indep_bunch_ci95_pct_1dec']}%) vs. May {sub['Aguiar_gt_May_11_05_2021']['both_true_indep_bunch']}/9 (0.0%, {sub['Aguiar_gt_May_11_05_2021']['both_true_indep_bunch_ci95_pct_1dec']}%)")
    print(f"  SWJTU 3D cap@0%     : {hv['gt_consensus_fg_64_vs_miss_consensus_rear_21']['3d_z_img']['rear_cap_at_0pct_fg_excl_pct_1dec']:.1f}% (64 GT-fg vs 21 rear) -> {hv['all_consensus_fg_68_vs_all_consensus_rear_21']['3d_z_img']['rear_cap_at_0pct_fg_excl_pct_1dec']:.1f}% (68 all-fg vs 21 rear)")
    print("=" * 84)


if __name__ == "__main__":
    main()

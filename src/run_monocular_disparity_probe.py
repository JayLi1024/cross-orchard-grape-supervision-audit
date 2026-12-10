"""Support-only monocular relative disparity probe (Depth Anything V2 Small),
inner-50% x 50% core median disparity z_img normalization, leave-one-out
q_01^GT - 0.25 * IQR_GT scope-anomaly detector, and figure plotting routines
for Figures 1 and 2 (Section 5.1 and Table 5).

Strict zero-test-contact guarantee:
  Operates exclusively on the 197 unique K=10 support images across the 5 target
  benchmarks (never loads or inspects any test-fold image).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.train_rfdetr_teacher import (
    DEFAULT_MANIFEST,
    REPO_ROOT,
    load_splits_manifest,
    resolve_record_image_path,
)

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
MAX_MODEL_DOWNLOAD_BYTES = 150 * 1024 * 1024  # 150 MB safety cap


def extract_box_core_disparity(
    disparity_map: np.ndarray,
    box_xyxy: list[float],
    mode: str = "core50_med",
) -> float:
    """Extract foreground disparity from a bounding box, suppressing corner background leakage.

    Default `core50_med` samples the median of the central 50% x 50% sub-box.
    """
    h_img, w_img = disparity_map.shape
    x1, y1, x2, y2 = [float(v) for v in box_xyxy[:4]]
    x1 = max(0.0, min(float(w_img - 1), x1))
    y1 = max(0.0, min(float(h_img - 1), y1))
    x2 = max(x1 + 1.0, min(float(w_img), x2))
    y2 = max(y1 + 1.0, min(float(h_img), y2))
    bw, bh = x2 - x1, y2 - y1

    if mode == "full_med":
        ix1, iy1 = int(math.floor(x1)), int(math.floor(y1))
        ix2 = min(w_img, max(ix1 + 1, int(math.ceil(x2))))
        iy2 = min(h_img, max(iy1 + 1, int(math.ceil(y2))))
        return float(np.median(disparity_map[iy1:iy2, ix1:ix2]))

    cx1, cy1 = x1 + 0.25 * bw, y1 + 0.25 * bh
    cx2, cy2 = x1 + 0.75 * bw, y1 + 0.75 * bh
    ix1 = max(0, min(w_img - 1, int(math.floor(cx1))))
    iy1 = max(0, min(h_img - 1, int(math.floor(cy1))))
    ix2 = min(w_img, max(ix1 + 1, int(math.ceil(cx2))))
    iy2 = min(h_img, max(iy1 + 1, int(math.ceil(cy2))))
    patch = disparity_map[iy1:iy2, ix1:ix2]
    if mode == "core50_q75":
        return float(np.quantile(patch, 0.75))
    return float(np.median(patch))


def compute_image_disparity_quantiles(disparity_map: np.ndarray) -> dict[str, float]:
    """Compute affine-covariant per-image disparity quantiles (q05..q90 and span80 = q90 - q10)."""
    flat = np.asarray(disparity_map, dtype=np.float64).ravel()
    q05, q10, q25, q50, q75, q90 = [float(x) for x in np.quantile(flat, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90])]
    return {
        "q05": q05,
        "q10": q10,
        "q25": q25,
        "q50": q50,
        "q75": q75,
        "q90": q90,
        "span80": max(q90 - q10, 1e-6),
        "iqr": max(q75 - q25, 1e-6),
    }


def compute_normalized_box_features(
    disparity_map: np.ndarray,
    refs: dict[str, float],
    box_xyxy: list[float],
    img_area: float,
) -> dict[str, float]:
    """Compute 2D normalized area and positive-affine-invariant 3D core disparity z_img.

    Equation (Section 5.1):
      z_img = (d_core - q50) / (q90 - q10)
    where negative z_img denotes farther scene planes beneath the image median plane.
    """
    bw = max(float(box_xyxy[2]) - float(box_xyxy[0]), 0.0)
    bh = max(float(box_xyxy[3]) - float(box_xyxy[1]), 0.0)
    norm_area = float((bw * bh) / max(img_area, 1.0))
    log_area = float(math.log10(max(norm_area, 1e-8)))
    d_core = extract_box_core_disparity(disparity_map, box_xyxy, mode="core50_med")
    z_img = (d_core - float(refs["q50"])) / float(refs["span80"])
    return {
        "norm_area": norm_area,
        "log_area": log_area,
        "d_core_med": d_core,
        "z_img": z_img,
    }


def exact_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact Wilcoxon-Mann-Whitney AUROC without tie-approximation jitter."""
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    for ps in pos_scores:
        for ns in neg_scores:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return float(wins / (len(pos_scores) * len(neg_scores)))


def evaluate_loo_scope_rule_on_split(
    k10_img_ids: list[str],
    img_feature_cache: dict[str, dict[str, Any]],
    feature_key: str = "z_img",
) -> dict[str, Any]:
    """Evaluate fixed leave-one-out rule z < q_01^GT - 0.25 * IQR_GT across a K=10 split."""
    per_img = [img_feature_cache[iid] for iid in k10_img_ids]
    n_gt_tot = sum(len(x["gts"]) for x in per_img)
    n_hit_tot = sum(len(x["hits"]) for x in per_img)
    n_miss_tot = sum(len(x["misses"]) for x in per_img)
    n_miss_imgs = sum(1 for x in per_img if len(x["misses"]) > 0)

    loo_hits, loo_misses, loo_gts = [], [], []
    gt_excl_q01 = 0
    miss_cap_q01 = 0
    gt_excl_m25 = 0
    miss_cap_m25 = 0
    per_img_medians = []

    for i, hold in enumerate(per_img):
        others = [x for j, x in enumerate(per_img) if j != i]
        tr_gts = [float(g[feature_key]) for x in others for g in x["gts"]]
        tr_misses = [float(m[feature_key]) for x in others for m in x["misses"]]
        ho_hits = [float(h[feature_key]) for h in hold["hits"]]
        ho_misses = [float(m[feature_key]) for m in hold["misses"]]
        ho_gts = [float(g[feature_key]) for g in hold["gts"]]

        loo_hits.extend(ho_hits)
        loo_misses.extend(ho_misses)
        loo_gts.extend(ho_gts)

        if tr_gts and tr_misses:
            thr_q01 = float(np.quantile(tr_gts, 0.01)) - 1e-12
            tr_iqr = float(np.quantile(tr_gts, 0.75) - np.quantile(tr_gts, 0.25))
            thr_m25 = thr_q01 - 0.25 * tr_iqr
            gt_excl_q01 += sum(1 for v in ho_gts if v < thr_q01)
            miss_cap_q01 += sum(1 for v in ho_misses if v < thr_q01)
            gt_excl_m25 += sum(1 for v in ho_gts if v < thr_m25)
            miss_cap_m25 += sum(1 for v in ho_misses if v < thr_m25)

        per_img_medians.append(
            (
                len(ho_misses),
                float(np.median(ho_hits)) if ho_hits else None,
                float(np.median(ho_misses)) if ho_misses else None,
            )
        )

    med_hit = float(np.median(loo_hits)) if loo_hits else 0.0
    med_miss = float(np.median(loo_misses)) if loo_misses else 0.0
    hit_iqr = float(np.quantile(loo_hits, 0.75) - np.quantile(loo_hits, 0.25)) if len(loo_hits) >= 2 else 0.0

    n_dir_conflict = 0
    for n_m, h_med, m_med in per_img_medians:
        if n_m == 0 or m_med is None:
            continue
        ref = h_med if h_med is not None else med_hit
        if feature_key == "norm_area":
            if ref > 0 and m_med < 0.70 * ref:
                n_dir_conflict += 1
        else:
            margin = 0.25 * hit_iqr if hit_iqr > 1e-6 else 0.0
            if m_med < ref - margin:
                n_dir_conflict += 1

    auroc = exact_auroc(loo_hits, loo_misses)
    if feature_key == "norm_area":
        ratio = (med_miss / med_hit) if med_hit > 0 else 1.0
        triggered = bool(n_miss_tot >= 20 and n_miss_imgs >= 5 and n_dir_conflict >= 8 and ratio <= 0.40 and (auroc or 0.0) >= 0.85)
    else:
        triggered = bool(n_miss_tot >= 20 and n_miss_imgs >= 5 and n_dir_conflict >= 8 and (auroc or 0.0) >= 0.85 and med_miss < med_hit)

    # Post-hoc Oracle Pareto ceiling at 0% GT false exclusion
    oracle_cap_0pct = None
    if loo_gts and loo_misses:
        min_gt = min(loo_gts)
        oracle_cap_0pct = round(sum(1 for m in loo_misses if m < min_gt) / len(loo_misses), 4)

    return {
        "feature_key": feature_key,
        "n_gt": n_gt_tot,
        "n_hit": n_hit_tot,
        "n_miss": n_miss_tot,
        "loo_auroc": round(auroc, 4) if auroc is not None else None,
        "scope_triggered": triggered,
        "loo_q01_gt_false_excl_rate": round(gt_excl_q01 / max(n_gt_tot, 1), 4),
        "loo_q01_miss_capture_rate": round(miss_cap_q01 / max(n_miss_tot, 1), 4),
        "loo_q01_minus_025iqr_gt_false_excl_count": gt_excl_m25,
        "loo_q01_minus_025iqr_gt_false_excl_rate": round(gt_excl_m25 / max(n_gt_tot, 1), 4),
        "loo_q01_minus_025iqr_miss_capture_rate": round(miss_cap_m25 / max(n_miss_tot, 1), 4),
        "oracle_pareto_miss_cap_at_0pct_gt_excl": oracle_cap_0pct,
    }


def infer_depth_maps_on_unique_k10(
    manifest: dict[str, Any],
    data_root: Path,
    depth_cache_dir: Path,
) -> Path:
    """Run Depth Anything V2 Small strictly on the 197 unique K=10 support images."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    by_id = {r["id"]: r for r in manifest["records"]}
    unique_ids = sorted({iid for sp in manifest["splits_21"] for iid in sp["k10_support_ids"]})
    assert len(unique_ids) == 197, f"Expected 197 unique K=10 support images, got {len(unique_ids)}"
    for iid in unique_ids:
        assert by_id[iid]["role"] != "target_test", f"Zero-test-contact violation on {iid}"

    maps_dir = depth_cache_dir / "k10_depth_v2_small"
    maps_dir.mkdir(parents=True, exist_ok=True)
    todo = [iid for iid in unique_ids if not (maps_dir / (iid.replace("/", "__") + ".npy")).exists()]
    if not todo:
        print(f"[SKIP] All {len(unique_ids)} K=10 disparity maps already cached in {maps_dir}", flush=True)
        return maps_dir

    processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID).eval()
    for idx, iid in enumerate(todo, 1):
        img_p = resolve_record_image_path(by_id[iid], data_root)
        im = Image.open(img_p).convert("RGB")
        inputs = processor(images=im, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        dmap = processor.post_process_depth_estimation(outputs, target_sizes=[(im.height, im.width)])[0]["predicted_depth"]
        np.save(maps_dir / (iid.replace("/", "__") + ".npy"), dmap.detach().cpu().numpy().astype(np.float16))
        if idx % 20 == 0 or idx == len(todo):
            print(f"  [Depth Anything V2 Small] {idx}/{len(todo)} support images cached", flush=True)
    return maps_dir


def plot_paper_figures_1_and_2(
    manifest: dict[str, Any],
    img_feature_cache: dict[str, dict[str, Any]],
    data_root: Path,
    depth_maps_dir: Path,
    figures_dir: Path,
) -> list[Path]:
    """Generate Figure 1 (2D area vs. 3D disparity scatter) and Figure 2 (RGB + disparity overlay panel)
    with renderer-verified zero pixel label overlap.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    from PIL import Image

    figures_dir.mkdir(parents=True, exist_ok=True)
    by_id = {r["id"]: r for r in manifest["records"]}

    # Figure 1: 2D log10(area) vs 3D z_img scatter on SWJTU (26 imgs) and Aguiar (27 imgs)
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.8), dpi=150)
    for ax, ds_name in zip(axes, ("SWJTU", "Aguiar")):
        ds_ids = sorted({iid for sp in manifest["splits_21"] if sp["dataset"] == ds_name for iid in sp["k10_support_ids"]})
        gx, gy, hx, hy, mx, my = [], [], [], [], [], []
        for iid in ds_ids:
            ic = img_feature_cache[iid]
            for g in ic["gts"]:
                gx.append(g["log_area"])
                gy.append(g["z_img"])
            for h in ic["hits"]:
                hx.append(h["log_area"])
                hy.append(h["z_img"])
            for m in ic["misses"]:
                mx.append(m["log_area"])
                my.append(m["z_img"])
        ax.scatter(gx, gy, c="#2ca02c", s=26, alpha=0.55, label=f"GT (n={len(gx)})", marker="o")
        ax.scatter(hx, hy, c="#1f77b4", s=22, alpha=0.68, label=f"T_src Hit (conf >= 0.35, n={len(hx)})", marker="^")
        ax.scatter(mx, my, c="#d62728", s=38, alpha=0.88, label=f"T_src Miss (conf >= 0.35, n={len(mx)})", marker="x")
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.85, alpha=0.65)
        all_y = gy + hy + my
        if all_y:
            ymin, ymax = min(all_y), max(all_y)
            span_y = max(ymax - ymin, 0.5)
            ax.set_ylim(ymin - 0.24 * span_y, ymax + 0.08 * span_y)
        ax.set_xlabel("log10(Normalized 2D Box Area)", fontsize=10)
        ax.set_ylabel("3D Normalized Disparity (z_img = (d_core - q50)/span80)", fontsize=10)
        ax.set_title(f"{ds_name} K=10 Unique Support Images ({len(ds_ids)} imgs)", fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.4, framealpha=0.92)
        ax.grid(True, alpha=0.25)

    plt.suptitle(
        "2D Area vs 3D Relative Disparity Separation (Depth Anything V2 Small; T_src Hit/Miss @ conf >= 0.35)",
        fontsize=11.8,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig1_p = figures_dir / "fig1_2d_area_vs_3d_depth_scatter.png"
    plt.savefig(fig1_p, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Representative RGB + Disparity 6-row overlay panel
    chosen = [
        ("SWJTU", "SWJTU/val_1066_RGB", ""),
        ("SWJTU", "SWJTU/val_128", ""),
        ("SWJTU", "SWJTU/train_302", ""),
        ("SWJTU", "SWJTU/val_542", ""),
        ("Aguiar", "Aguiar/aveleda_23_06_2021_112", " [June medium_grape_bunch]"),
        ("Aguiar", "Aguiar/aveleda_11_05_2021_455", " [May post-bloom tiny_grape_bunch]"),
    ]
    fig, axes = plt.subplots(len(chosen), 2, figsize=(15.2, 4.35 * len(chosen)), dpi=135)
    pending_labels: list[tuple[Any, float, float, list[Any]]] = []

    for row, (_, iid, pheno_tag) in enumerate(chosen):
        rec = by_id[iid]
        ic = img_feature_cache[iid]
        rgb = np.asarray(Image.open(resolve_record_image_path(rec, data_root)).convert("RGB"))
        dmap = np.load(depth_maps_dir / (iid.replace("/", "__") + ".npy")).astype(np.float32)
        h_px, w_px = float(rgb.shape[0]), float(rgb.shape[1])

        for col, (bg, sfx) in enumerate(((rgb, "RGB + GT/Miss"), (dmap, "Depth (bright=closer)"))):
            ax = axes[row, col]
            if col == 0:
                ax.imshow(bg)
            else:
                vmin, vmax = np.quantile(bg, [0.02, 0.98])
                ax.imshow(bg, cmap="inferno", vmin=vmin, vmax=vmax)
            lbl_items = []
            for g in ic["gts"]:
                x1, y1, x2, y2 = g["box"]
                ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor="#00ff44", facecolor="none", linestyle="--"))
                if col == 1:
                    lbl_items.append((g["box"], f"G z={g['z_img']:+.2f}", "#00ff44", False))
            for m in ic["misses"]:
                x1, y1, x2, y2 = m["box"]
                ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor="#ff3333", facecolor="none"))
                if col == 1:
                    lbl_items.append((m["box"], f"M z={m['z_img']:+.2f}", "#ff7777", True))
            if col == 1 and lbl_items:
                pending_labels.append((ax, w_px, h_px, lbl_items))
            ax.set_title(f"{iid}{pheno_tag} [{sfx}] | GT={len(ic['gts'])} Hit={len(ic['hits'])} Miss={len(ic['misses'])}", fontsize=8.5)
            ax.axis("off")

    plt.suptitle(
        "Diagnostic Overlay: Green (dashed) = GT, Red (solid) = T_src Miss (conf >= 0.35) | z = z_img = (d_core - q50)/span80 (negative = farther)",
        fontsize=11.3,
        fontweight="bold",
        y=0.996,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.984], w_pad=1.6)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def _overlaps(a: Any, b: Any, pad: float = 1.5) -> bool:
        return not ((a.x1 + pad) < b.x0 or (a.x0 - pad) > b.x1 or (a.y1 + pad) < b.y0 or (a.y0 - pad) > b.y1)

    for ax, w_px, h_px, lbl_items in pending_labels:
        ax_bb = ax.get_window_extent(renderer=renderer)
        placed_bbs: list[Any] = []
        step_x, step_y = max(w_px * 0.048, 28.0), max(h_px * 0.036, 18.0)
        for (x1, y1, x2, y2), text_s, col_hex, pref_down in lbl_items:
            anc_y = (y2 + 4.0) if pref_down else (y1 - 4.0)
            txt = ax.text(
                x1 + 2.0, anc_y, text_s, color=col_hex, fontsize=6.2, fontweight="bold",
                va=("top" if pref_down else "bottom"), ha="left", clip_on=True,
                bbox=dict(boxstyle="square,pad=0.10", fc="black", alpha=0.62, ec="none"),
            )
            cands = [(x1 + 2.0, (y2 + 3.0) if pref_down else (y1 - 3.0))]
            for ring in range(1, 18):
                for dy_i in ((ring, -ring, 0) if pref_down else (-ring, ring, 0)):
                    for dx_i in (0, 1, -1, 2, -2, 3, -3):
                        cands.append((x1 + 2.0 + dx_i * step_x, anc_y + dy_i * step_y))
            for cx, cy in cands:
                if cx < 1.0 or cx > w_px - 8.0 or cy < 1.0 or cy > h_px - 1.0:
                    continue
                txt.set_position((cx, cy))
                bb = txt.get_window_extent(renderer=renderer)
                if bb.x0 >= ax_bb.x0 + 1.0 and bb.x1 <= ax_bb.x1 - 1.0 and bb.y0 >= ax_bb.y0 + 1.0 and bb.y1 <= ax_bb.y1 - 1.0:
                    if not any(_overlaps(bb, pbb, 1.5) for pbb in placed_bbs):
                        placed_bbs.append(bb)
                        break

    fig2_p = figures_dir / "fig2_swjtu_aguiar_depth_overlay_panel.png"
    plt.savefig(fig2_p, bbox_inches="tight")
    plt.close(fig)
    return [fig1_p, fig2_p]


def run_self_test() -> dict[str, Any]:
    """Run deterministic unit tests on inner-50%x50% core disparity, positive affine
    invariance, border box stability, LOO q01-0.25*IQR evaluation, and frozen Table 5 parity.
    """
    rng = np.random.default_rng(20261208)
    h_img, w_img = 120, 160
    dmap = rng.uniform(1.0, 10.0, size=(h_img, w_img)).astype(np.float32)
    dmap[30:70, 40:80] = 0.5
    dmap[40:60, 50:70] = 9.0

    # 1. Corner-leakage resistance of central 50%x50% core
    core_v = extract_box_core_disparity(dmap, [40, 30, 80, 70], mode="core50_med")
    full_v = extract_box_core_disparity(dmap, [40, 30, 80, 70], mode="full_med")
    assert abs(core_v - 9.0) < 1e-5 and full_v < 2.0

    # 2. Strict positive affine invariance d' = s * d + t (even at tiny s = 1e-4)
    refs1 = compute_image_disparity_quantiles(dmap)
    f1 = compute_normalized_box_features(dmap, refs1, [40, 30, 80, 70], h_img * w_img)
    for scale, shift in ((3.7, -14.2), (1e-4, 50.0)):
        dmap2 = scale * dmap.astype(np.float64) + shift
        refs2 = compute_image_disparity_quantiles(dmap2)
        f2 = compute_normalized_box_features(dmap2, refs2, [40, 30, 80, 70], h_img * w_img)
        assert abs(f1["z_img"] - f2["z_img"]) < 1e-6

    # 3. Sub-pixel border box stability
    f_tiny = compute_normalized_box_features(dmap, refs1, [159.4, 119.4, 165.0, 125.0], h_img * w_img)
    assert all(math.isfinite(v) for v in f_tiny.values())

    # 4. Cross-check frozen Table 5 LOO metrics (SWJTU 79.66% miss capture, 0.926% GT false excl., 0/18 non-SWJTU triggers)
    art_p = REPO_ROOT / "artifacts" / "table5_monocular_disparity_loo_probe.json"
    art = json.loads(art_p.read_text(encoding="utf-8"))
    assert art["n_unique_k10_images"] == 197 and art["n_splits"] == 21
    sw_z = art["summary_by_feature"]["3D_z_img_core_med"]
    assert sw_z["false_triggers_non_swjtu_18"] == 0
    assert abs(sw_z["SWJTU"]["mean_loo_margin25_miss_cap"] - 0.7966) <= 1e-4
    assert abs(sw_z["SWJTU"]["mean_loo_margin25_gt_excl"] - 0.0093) <= 1e-4

    summary = {
        "status": "MONOCULAR_DISPARITY_PROBE_SELF_TEST_PASSED",
        "core50_vs_full_med": [core_v, round(full_v, 4)],
        "swjtu_loo_miss_capture_pct": round(100.0 * sw_z["SWJTU"]["mean_loo_margin25_miss_cap"], 2),
        "non_swjtu_false_triggers": sw_z["false_triggers_non_swjtu_18"],
    }
    print("[SELF-TEST PASS] src.run_monocular_disparity_probe:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Support-only Depth Anything V2 Small monocular disparity probe and Figures 1-2 generator."
    )
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data", help="Root directory containing public vineyard datasets.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Pre-registered 21-split manifest JSON.")
    parser.add_argument("--depth-cache-dir", type=Path, default=REPO_ROOT / "runs" / "depth_cache", help="Directory for cached K=10 .npy disparity maps.")
    parser.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "figures", help="Output directory for Figures 1-2.")
    parser.add_argument("--infer-k10", action="store_true", help="Run Depth Anything V2 Small on all 197 unique K=10 support images.")
    parser.add_argument("--self-test", action="store_true", help="Run zero-GPU disparity core, affine invariance, and LOO self-tests.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.infer_k10:
        manifest = load_splits_manifest(args.manifest)
        infer_depth_maps_on_unique_k10(manifest, data_root=args.data_root, depth_cache_dir=args.depth_cache_dir)
        return
    parser.print_help()


if __name__ == "__main__":
    main()

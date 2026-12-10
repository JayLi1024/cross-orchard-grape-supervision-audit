"""Two-stage RF-DETR-Base offline teacher initialization, K=10 target adaptation,
and unlabeled adaptation pool pseudo-label caching.

Protocol specification (Section 2.3 and Table 6 Panel B):
  1. Shared WGISD Source Initialization (24 epochs on 217 training images,
     validation selection on 25 WGISD validation images with patience 7,
     batch_size=4, grad_accum_steps=4, lr=1e-4, lr_encoder=1.5e-4, lr_drop=18,
     warmup_epochs=1.0, EMA decay 0.993).
  2. Target K=10 Adaptation across all 21 pre-frozen splits (12 epochs on the
     shared 307-row unit-weight co-training manifest: 217 WGISD training images
     + 9x-oversampled target K=10 support images = 90 rows, target share 0.30;
     batch_size=4, grad_accum_steps=4, lr=1e-4, lr_encoder=5e-5, lr_drop=9,
     early_stopping=False, selecting terminal epoch-12 EMA weights).
  3. Offline Unlabeled Pool Labeling at confidence floor 0.01 (retaining 0-box
     entries so all downstream supervision operators share identical image streams).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "manifests" / "k10_support_and_pool_splits.json"


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_oversample_factor(n_target: int, n_source: int, target_share: float = 0.30) -> int:
    """Compute integer oversampling factor matching target share in co-training.

    For n_target=10, n_source=217, target_share=0.30: round(0.3*217 / (0.7*10)) = 9
    -> 217 + 9 * 10 = 307 labeled co-training rows per epoch.
    """
    return max(1, int(round(target_share * n_source / ((1.0 - target_share) * max(n_target, 1)))))


def resolve_record_image_path(rec: dict[str, Any], data_root: Path) -> Path:
    """Resolve standardized `<DATA_ROOT>/...` relative path to a local Path."""
    rel = str(rec["rel_path"]).replace("<DATA_ROOT>/", "").replace("<DATA_ROOT>\\", "")
    return data_root / rel


def resolve_yolo_label_path(img_path: Path) -> Path:
    """Map `<DATA_ROOT>/<DS>/images/<stem>.<ext>` to `<DATA_ROOT>/<DS>/labels/<stem>.txt`."""
    return img_path.parent.parent / "labels" / f"{img_path.stem}.txt"


def load_record_gt_boxes_xywh(rec: dict[str, Any], data_root: Path | None = None) -> list[list[float]]:
    """Return ground-truth bounding boxes in pixel `[x, y, w, h]` format for a manifest record.

    If `rec` already carries an in-memory `"boxes"` list, returns it directly; otherwise reads
    the standardized single-class YOLO `.txt` label (`0 cx cy w h`) under `data_root`.
    """
    if "boxes" in rec and rec["boxes"] is not None:
        return [[float(v) for v in b[:4]] for b in rec["boxes"]]
    if data_root is None:
        raise ValueError(f"data_root is required to load disk YOLO labels for {rec.get('id')!r}")
    img_p = resolve_record_image_path(rec, data_root)
    lbl_p = resolve_yolo_label_path(img_p)
    boxes: list[list[float]] = []
    if not lbl_p.exists():
        return boxes
    w_f, h_f = float(rec["width"]), float(rec["height"])
    for ln in lbl_p.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) >= 5:
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            boxes.append([(cx - 0.5 * bw) * w_f, (cy - 0.5 * bh) * h_f, bw * w_f, bh * h_f])
    return boxes


def enrich_records_with_gt_boxes(records: list[dict[str, Any]], data_root: Path) -> list[dict[str, Any]]:
    """Return shallow-copied manifest records populated with pixel `[x, y, w, h]` `"boxes"`."""
    out: list[dict[str, Any]] = []
    for rec in records:
        rc = dict(rec)
        rc["boxes"] = load_record_gt_boxes_xywh(rec, data_root=data_root)
        out.append(rc)
    return out


def link_or_copy_file(src: Path, dst: Path) -> None:
    """Create a symlink when permitted by OS privileges, falling back to file copy on Windows."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_splits_manifest(manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Load the pre-registered 21-split K=10 support/pool/test manifest."""
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def get_split_records(manifest: dict[str, Any], split_key: str) -> dict[str, Any]:
    """Extract source_train, source_val, support_k10, unlabeled_pool, and test records for one split."""
    splits_by_key = {s["split_key"]: s for s in manifest["splits_21"]}
    if split_key not in splits_by_key:
        raise KeyError(f"Unknown split_key {split_key!r}. Valid keys: {sorted(splits_by_key)}")
    sp = splits_by_key[split_key]
    ds = sp["dataset"]

    recs = manifest["records"]
    by_id = {r["id"]: r for r in recs}
    src_train = sorted([r for r in recs if r["dataset"] == "WGISD" and r["role"] == "source_train"], key=lambda r: r["id"])
    src_val = sorted([r for r in recs if r["dataset"] == "WGISD" and r["role"] == "source_val"], key=lambda r: r["id"])
    src_test = sorted([r for r in recs if r["dataset"] == "WGISD" and r["role"] == "source_test"], key=lambda r: r["id"])
    assert len(src_train) == 217 and len(src_val) == 25 and len(src_test) == 58

    k_ids = list(sp["k10_support_ids"])
    k_set = set(k_ids)
    k_recs = [by_id[i] for i in k_ids]
    assert len(k_recs) == 10

    if ds in ("CornellImmature", "CornellClose"):
        fold_def = manifest["cornell_bidirectional_folds"][ds][sp["direction"]]
        excl_set = set(fold_def["buffer_excluded_ids"])
        pool_recs = sorted(
            [r for r in recs if r["dataset"] == ds and r["fold"] == fold_def["pool_fold"] and r["id"] not in excl_set],
            key=lambda r: r["id"],
        )
        test_recs = sorted(
            [r for r in recs if r["dataset"] == ds and r["fold"] == fold_def["test_fold"]],
            key=lambda r: r["id"],
        )
    else:
        pool_recs = sorted(
            [r for r in recs if r["dataset"] == ds and r["role"] == "adaptation_pool"],
            key=lambda r: r["id"],
        )
        test_recs = sorted(
            [r for r in recs if r["dataset"] == ds and r["role"] == "target_test"],
            key=lambda r: r["id"],
        )

    unl_recs = [r for r in pool_recs if r["id"] not in k_set]
    assert len(unl_recs) == int(sp["n_unlabeled_pool"])
    assert len(test_recs) == int(sp["n_test_images"])

    # Zero-leakage assertions
    test_ids = {r["id"] for r in test_recs}
    unl_ids = {r["id"] for r in unl_recs}
    assert k_set.isdisjoint(test_ids), f"Support/test leakage in {split_key}"
    assert unl_ids.isdisjoint(test_ids), f"Unlabeled/test leakage in {split_key}"
    assert k_set.isdisjoint(unl_ids), f"Support/unlabeled overlap in {split_key}"

    rep = compute_oversample_factor(len(k_recs), len(src_train), target_share=0.30)
    co_train_labeled = list(src_train) + list(k_recs) * rep
    assert len(co_train_labeled) == 307

    return {
        "split_meta": sp,
        "src_train": src_train,
        "src_val": src_val,
        "src_test": src_test,
        "k10_support": k_recs,
        "unlabeled_pool": unl_recs,
        "target_test": test_recs,
        "oversample_factor": rep,
        "co_train_307": co_train_labeled,
    }


def build_rfdetr_yolo_dir_source(manifest: dict[str, Any], data_root: Path, work_dir: Path) -> Path:
    """Materialize WGISD source dataset directory (217 train / 25 valid / 58 test) for RF-DETR."""
    ds_dir = work_dir / "_rfdetr_data" / "wgisd_source"
    shutil.rmtree(ds_dir, ignore_errors=True)
    recs = manifest["records"]
    split_roles = [("train", "source_train", 217), ("valid", "source_val", 25), ("test", "source_test", 58)]

    for split_name, role_name, exp_n in split_roles:
        img_d = ds_dir / split_name / "images"
        lbl_d = ds_dir / split_name / "labels"
        img_d.mkdir(parents=True, exist_ok=True)
        lbl_d.mkdir(parents=True, exist_ok=True)
        sub = sorted([r for r in recs if r["dataset"] == "WGISD" and r["role"] == role_name], key=lambda r: r["id"])
        assert len(sub) == exp_n
        for idx, rec in enumerate(sub):
            src_img = resolve_record_image_path(rec, data_root)
            src_lbl = resolve_yolo_label_path(src_img)
            if not src_img.exists():
                raise FileNotFoundError(f"Missing WGISD image: {src_img}")
            ext = src_img.suffix or ".jpg"
            stem = f"{idx:04d}_{src_img.stem}"
            link_or_copy_file(src_img, img_d / f"{stem}{ext}")
            if src_lbl.exists():
                shutil.copy2(src_lbl, lbl_d / f"{stem}.txt")
            else:
                (lbl_d / f"{stem}.txt").write_text("", encoding="utf-8")

    (ds_dir / "data.yaml").write_text("names:\n  0: bunch\n", encoding="utf-8")
    return ds_dir


def build_rfdetr_yolo_dir_target_k10(split_bundle: dict[str, Any], data_root: Path, work_dir: Path) -> Path:
    """Materialize 307-row co-training directory (217 WGISD + 9x target K=10) for RF-DETR adaptation."""
    sk = split_bundle["split_meta"]["split_key"]
    ds_dir = work_dir / "_rfdetr_data" / f"k10_{sk}"
    shutil.rmtree(ds_dir, ignore_errors=True)
    for split_name in ("train", "valid", "test"):
        (ds_dir / split_name / "images").mkdir(parents=True, exist_ok=True)
        (ds_dir / split_name / "labels").mkdir(parents=True, exist_ok=True)

    for idx, rec in enumerate(split_bundle["co_train_307"]):
        src_img = resolve_record_image_path(rec, data_root)
        src_lbl = resolve_yolo_label_path(src_img)
        if not src_img.exists():
            raise FileNotFoundError(f"Missing co-training image: {src_img}")
        ext = src_img.suffix or ".jpg"
        stem = f"{idx:04d}_{src_img.stem}"
        link_or_copy_file(src_img, ds_dir / "train" / "images" / f"{stem}{ext}")
        shutil.copy2(src_lbl, ds_dir / "train" / "labels" / f"{stem}.txt")

    # Populate valid/test placeholders strictly with K=10 support images (early_stopping=False, run_test=False)
    for split_name in ("valid", "test"):
        for idx, rec in enumerate(sorted(split_bundle["k10_support"], key=lambda r: r["id"])):
            src_img = resolve_record_image_path(rec, data_root)
            src_lbl = resolve_yolo_label_path(src_img)
            ext = src_img.suffix or ".jpg"
            stem = f"k_{idx:02d}_{src_img.stem}"
            link_or_copy_file(src_img, ds_dir / split_name / "images" / f"{stem}{ext}")
            shutil.copy2(src_lbl, ds_dir / split_name / "labels" / f"{stem}.txt")

    (ds_dir / "data.yaml").write_text("names:\n  0: bunch\n", encoding="utf-8")
    return ds_dir


def rfdetr_predict_records(
    model: Any,
    records: list[dict[str, Any]],
    data_root: Path,
    batch_size: int = 8,
    score_floor: float = 0.01,
) -> dict[str, list[list[float]]]:
    """Run offline RF-DETR inference at floor 0.01, returning {img_id: [[x1, y1, x2, y2, conf], ...]}."""
    out: dict[str, list[list[float]]] = {}
    paths = [str(resolve_record_image_path(r, data_root)) for r in records]
    for st in range(0, len(records), batch_size):
        sub_recs = records[st : st + batch_size]
        sub_paths = paths[st : st + batch_size]
        dets = model.predict(sub_paths, threshold=score_floor)
        if not isinstance(dets, list):
            dets = [dets]
        for rec, det in zip(sub_recs, dets):
            keep = det.class_id == 0
            xyxy = det.xyxy[keep]
            conf = det.confidence[keep]
            order = np.argsort(-conf, kind="stable")
            boxes: list[list[float]] = []
            for j in order:
                x1, y1, x2, y2 = [round(float(v), 2) for v in xyxy[j]]
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2, round(float(conf[j]), 5)])
            out[rec["id"]] = boxes
    return out


def cache_source_teacher_k10_support_preds(
    manifest: dict[str, Any],
    source_ckpt: Path,
    data_root: Path,
    output_dir: Path,
) -> Path:
    """Cache Source-Initialized Teacher (T_src) predictions strictly on the 197 unique K=10 support images."""
    from rfdetr import RFDETRBase

    out_p = output_dir / "source_teacher_k10_preds.json"
    if out_p.exists():
        return out_p
    by_id = {r["id"]: r for r in manifest["records"]}
    unique_ids = sorted({iid for sp in manifest["splits_21"] for iid in sp["k10_support_ids"]})
    assert len(unique_ids) == 197
    k10_recs = [by_id[iid] for iid in unique_ids]
    for rec in k10_recs:
        assert rec["role"] != "target_test", f"Zero-test-contact violation on {rec['id']}"
    m_src = RFDETRBase(pretrain_weights=str(source_ckpt))
    preds = rfdetr_predict_records(m_src, k10_recs, data_root=data_root, batch_size=8, score_floor=0.01)
    out_p.write_text(json.dumps(preds), encoding="utf-8")
    print(f"[SOURCE TEACHER K=10 CACHE] 197 unique support images cached -> {out_p}", flush=True)
    return out_p


def train_source_rfdetr(manifest: dict[str, Any], data_root: Path, output_dir: Path, num_workers: int = 2) -> Path:
    """Train shared WGISD RF-DETR-Base source teacher (24 epochs, patience 7) and cache K=10 T_src predictions."""
    from rfdetr import RFDETRBase

    out_dir = output_dir / "wgisd_rfdetr_base"
    best_ckpt = out_dir / "checkpoint_best_total.pth"
    if best_ckpt.exists():
        print(f"[SKIP] Existing WGISD source teacher checkpoint found: {best_ckpt}", flush=True)
        cache_source_teacher_k10_support_preds(manifest, best_ckpt, data_root=data_root, output_dir=output_dir)
        return best_ckpt

    ds_dir = build_rfdetr_yolo_dir_source(manifest, data_root=data_root, work_dir=output_dir)
    set_deterministic_seed(0)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model = RFDETRBase()
    model.train(
        dataset_file="yolo",
        dataset_dir=str(ds_dir),
        output_dir=str(out_dir),
        epochs=24,
        batch_size=4,
        grad_accum_steps=4,
        lr=1e-4,
        lr_encoder=1.5e-4,
        lr_drop=18,
        warmup_epochs=1.0,
        use_ema=True,
        ema_decay=0.993,
        ema_tau=50,
        early_stopping=True,
        early_stopping_patience=7,
        num_workers=num_workers,
        seed=0,
        tensorboard=False,
        run_test=False,
    )
    elapsed = round(time.perf_counter() - t0, 1)
    peak_gb = round(torch.cuda.max_memory_reserved() / 1e9, 2) if torch.cuda.is_available() else 0.0
    assert best_ckpt.exists(), f"Expected source checkpoint not produced: {best_ckpt}"
    print(f"[SOURCE TEACHER DONE] ckpt={best_ckpt} train_sec={elapsed}s peak_vram={peak_gb}GB", flush=True)
    cache_source_teacher_k10_support_preds(manifest, best_ckpt, data_root=data_root, output_dir=output_dir)
    return best_ckpt


def train_target_k10_and_label_pool(
    manifest: dict[str, Any],
    split_key: str,
    source_ckpt: Path,
    data_root: Path,
    output_dir: Path,
    num_workers: int = 2,
) -> Path:
    """Fine-tune RF-DETR-Base for 12 epochs on 307 co-training rows and label unlabeled pool U at 0.01."""
    from rfdetr import RFDETRBase

    bundle = get_split_records(manifest, split_key)
    sp = bundle["split_meta"]
    seed = int(str(sp["support_seed"])[1:])
    run_dir = output_dir / f"rfdetr_k10_{split_key}"
    last_ema_ckpt = run_dir / "last_ema.pth"
    cache_dir = output_dir / "teacher_pool_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pred_out = cache_dir / f"Rf_{split_key}.json"

    if pred_out.exists() and last_ema_ckpt.exists():
        print(f"[SKIP] Existing pool cache found for {split_key}: {pred_out}", flush=True)
        return pred_out

    ds_dir = build_rfdetr_yolo_dir_target_k10(bundle, data_root=data_root, work_dir=output_dir)
    set_deterministic_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model = RFDETRBase(pretrain_weights=str(source_ckpt))
    model.train(
        dataset_file="yolo",
        dataset_dir=str(ds_dir),
        output_dir=str(run_dir),
        epochs=12,
        batch_size=4,
        grad_accum_steps=4,
        lr=1e-4,
        lr_encoder=5e-5,
        lr_drop=9,
        warmup_epochs=1.0,
        use_ema=True,
        ema_decay=0.993,
        ema_tau=40,
        early_stopping=False,
        num_workers=num_workers,
        seed=seed,
        tensorboard=False,
        run_test=False,
    )
    train_sec = round(time.perf_counter() - t0, 1)
    peak_gb = round(torch.cuda.max_memory_reserved() / 1e9, 2) if torch.cuda.is_available() else 0.0

    # Extract terminal epoch-12 (0-indexed epoch 11) 0.993 EMA weights without validation selection
    raw_last = torch.load(run_dir / "checkpoint.pth", map_location="cpu", weights_only=False)
    assert int(raw_last["epoch"]) == 11, f"Expected terminal epoch 11, got {raw_last.get('epoch')}"
    torch.save({"model": raw_last["ema_model"], "args": raw_last["args"]}, last_ema_ckpt)
    for extra_p in run_dir.glob("checkpoint*.pth"):
        if extra_p.name != "last_ema.pth":
            extra_p.unlink(missing_ok=True)
    del model, raw_last
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t1 = time.perf_counter()
    m_inf = RFDETRBase(pretrain_weights=str(last_ema_ckpt))
    preds = rfdetr_predict_records(m_inf, bundle["unlabeled_pool"], data_root=data_root, batch_size=8, score_floor=0.01)
    infer_sec = round(time.perf_counter() - t1, 1)
    pred_out.write_text(json.dumps(preds), encoding="utf-8")
    n_boxes = sum(len(v) for v in preds.values())
    print(
        f"[K=10 TEACHER DONE] {split_key}: train={train_sec}s infer={infer_sec}s "
        f"(U={len(bundle['unlabeled_pool'])}, boxes={n_boxes}) peak_vram={peak_gb}GB -> {pred_out}",
        flush=True,
    )
    return pred_out


def run_self_test(manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Verify all 21 split co-training manifests (307 rows = 217 WGISD + 9x10) and zero leakage on CPU."""
    manifest = load_splits_manifest(manifest_path)
    assert len(manifest["splits_21"]) == 21
    checked = []
    for sp in manifest["splits_21"]:
        sk = sp["split_key"]
        bundle = get_split_records(manifest, sk)
        assert len(bundle["co_train_307"]) == 307
        assert bundle["oversample_factor"] == 9
        checked.append(
            {
                "split_key": sk,
                "n_support": len(bundle["k10_support"]),
                "n_unlabeled_pool": len(bundle["unlabeled_pool"]),
                "n_test": len(bundle["target_test"]),
                "co_train_rows": len(bundle["co_train_307"]),
            }
        )
    summary = {"status": "TEACHER_MANIFEST_SELF_TEST_PASSED", "n_splits_verified": len(checked)}
    print("[SELF-TEST PASS] src.train_rfdetr_teacher:", json.dumps(summary), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Two-stage RF-DETR-Base source initialization, K=10 adaptation, and offline pool labeling."
    )
    parser.add_argument(
        "--stage",
        choices=("source", "adapt", "all"),
        default="all",
        help="Pipeline stage: 'source' (WGISD 24-ep init), 'adapt' (K=10 12-ep + pool labeling), or 'all'.",
    )
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data", help="Root directory containing public vineyard datasets.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to pre-registered 21-split manifest JSON.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs" / "rfdetr_teacher", help="Directory for checkpoints and pool caches.")
    parser.add_argument("--source-ckpt", type=Path, default=None, help="Explicit WGISD source checkpoint (optional for --stage adapt).")
    parser.add_argument("--split", type=str, default=None, help="Specific split_key (e.g., CERTH_s0) or omit to run all 21 splits.")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader worker count.")
    parser.add_argument("--self-test", action="store_true", help="Run zero-GPU 21-split co-training manifest and leakage self-test.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(args.manifest)
        return

    manifest = load_splits_manifest(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    src_ckpt = args.source_ckpt
    if args.stage in ("source", "all"):
        src_ckpt = train_source_rfdetr(manifest, data_root=args.data_root, output_dir=args.output_dir, num_workers=args.workers)

    if args.stage in ("adapt", "all"):
        if src_ckpt is None:
            src_ckpt = args.output_dir / "wgisd_rfdetr_base" / "checkpoint_best_total.pth"
        if not src_ckpt.exists():
            raise FileNotFoundError(f"Missing WGISD source checkpoint: {src_ckpt}. Run --stage source first.")
        target_splits = [args.split] if args.split else [s["split_key"] for s in manifest["splits_21"]]
        for sk in target_splits:
            train_target_k10_and_label_pool(
                manifest=manifest,
                split_key=sk,
                source_ckpt=src_ckpt,
                data_root=args.data_root,
                output_dir=args.output_dir,
                num_workers=args.workers,
            )


if __name__ == "__main__":
    main()

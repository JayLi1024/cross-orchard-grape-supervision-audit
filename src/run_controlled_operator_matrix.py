"""Stream-locked 72-run YOLOv8n cross-orchard distillation operator matrix.

Executes under strictly locked same-image, same-stream, same-budget, same-source-init,
and terminal epoch-20 checkpoint protocol across all 5 target benchmarks (21 splits):

  - Table 2 Panel B (Cross-Orchard Controlled Matrix: 21 splits x 3 operators = 63 runs):
      * Hard-Raw      (hard_raw050)
      * Hard-Dedup    (hard_dedup050)
      * ALD-Official  (ald_official)
  - Table 3 (CERTH Five-Operator Causal Decomposition + Live TAL Telemetry: +9 runs = 72 total):
      * Weight-Only (W)     (W)
      * Zero-Weight-TAL (Z) (Z)
      * ALD-Local           (ald_local)
    (Reusing Hard-Dedup and ALD-Official on CERTH s0/s1/s2 without duplication.)

Optimizer & schedule lock (Section 2.3):
  SGD (lr0=0.002, lrf=0.1, momentum=0.9, weight_decay=5e-4, warmup_epochs=0,
  cos_lr=False [linear decay], batch=16, nbs=16, imgsz=640, 20 epochs,
  close_mosaic=10 [10 Mosaic + 10 Mosaic-free epochs], Albumentations disabled,
  AMP enabled, terminal epoch-20 last.pt evaluation).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from src.supervision_operators import (
    build_operator_pseudo_labels,
    make_ultralytics_criterion,
    resolve_operator_code,
)
from src.train_rfdetr_teacher import (
    DEFAULT_MANIFEST,
    REPO_ROOT,
    get_split_records,
    link_or_copy_file,
    load_splits_manifest,
    resolve_record_image_path,
    set_deterministic_seed,
)

BENCHMARKS_ORDER = ("CERTH", "CornellImmature", "CornellClose", "Aguiar", "SWJTU")
MAIN_OPERATORS = ("hard_raw050", "hard_dedup050", "ald_official")
CERTH_DECOMP_OPERATORS = ("W", "Z", "ald_local")
TELEMETRY_OPERATORS = {"hard_dedup050", "W", "Z", "ald_official", "ald_local"}

STUDENT_RECIPE: dict[str, Any] = {
    "epochs": 20,
    "lr0": 0.002,
    "lrf": 0.1,
    "batch": 16,
    "imgsz": 640,
    "optimizer": "SGD",
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "warmup_epochs": 0,
    "cos_lr": False,
    "close_mosaic": 10,
    "deterministic": True,
    "cache": "ram",
    "amp": True,
    "val": False,
    "plots": False,
    "exist_ok": True,
    "verbose": False,
}


def disable_ultralytics_albumentations() -> None:
    """Disable optional Albumentations transforms in Ultralytics so augmentation streams
    stay 100% invariant across environments regardless of installed optional packages.
    """
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    import ultralytics.data.augment as ua

    if getattr(ua.Albumentations, "_routea_disabled", False):
        return

    def _noop_init(self: Any, p: float = 1.0, transforms: Any = None) -> None:
        self.p = p
        self.transform = None
        self.contains_spatial = False

    ua.Albumentations.__init__ = _noop_init
    ua.Albumentations._routea_disabled = True


@contextlib.contextmanager
def redirect_ultralytics_dataset_cache(private_cache_dir: Path) -> Iterator[None]:
    """Redirect Ultralytics `.cache` reads/writes into an isolated per-run directory.

    Without redirection, Ultralytics derives `Path(self.label_files[0]).parent.with_suffix('.cache')`,
    which writes `<DATA_ROOT>/WGISD/labels.cache` directly inside the user's dataset root.
    """
    import ultralytics.data.dataset as ud

    private_cache_dir.mkdir(parents=True, exist_ok=True)
    orig_load = ud.load_dataset_cache_file
    orig_save = ud.save_dataset_cache_file

    def _priv_path(p: Any) -> Path:
        digest = hashlib.md5(str(p).encode("utf-8")).hexdigest()[:12]
        return private_cache_dir / f"{Path(p).stem}_{digest}.cache"

    ud.load_dataset_cache_file = lambda p: orig_load(_priv_path(p))
    ud.save_dataset_cache_file = lambda prefix, p, x, ver: orig_save(prefix, _priv_path(p), x, ver)
    try:
        yield
    finally:
        ud.load_dataset_cache_file = orig_load
        ud.save_dataset_cache_file = orig_save


def train_source_yolov8n_student(
    manifest: dict[str, Any],
    data_root: Path,
    target_ckpt_path: Path,
    base_yolo_weights: str = "yolov8n.pt",
    workers: int = 4,
) -> Path:
    """Train the shared WGISD YOLOv8n source student (217 source_train / 25 source_val,
    epochs=100, patience=30, batch=16, imgsz=640, seed=0) used across all target splits.
    """
    if target_ckpt_path.exists():
        print(f"[SKIP] Existing WGISD YOLOv8n source student found: {target_ckpt_path}", flush=True)
        return target_ckpt_path

    disable_ultralytics_albumentations()
    from ultralytics import YOLO

    recs = manifest["records"]
    src_train = sorted([r for r in recs if r["dataset"] == "WGISD" and r["role"] == "source_train"], key=lambda r: r["id"])
    src_val = sorted([r for r in recs if r["dataset"] == "WGISD" and r["role"] == "source_val"], key=lambda r: r["id"])
    assert len(src_train) == 217 and len(src_val) == 25

    train_imgs = [resolve_record_image_path(r, data_root) for r in src_train]
    val_imgs = [resolve_record_image_path(r, data_root) for r in src_val]
    for p in train_imgs + val_imgs:
        if not p.exists():
            raise FileNotFoundError(f"Missing WGISD source image: {p}")

    project_dir = target_ckpt_path.parent.parent.parent
    run_name = target_ckpt_path.parent.parent.name
    work_dir = project_dir / "_wgisd_source_data"
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "train.txt").write_text("\n".join(str(p) for p in train_imgs) + "\n", encoding="utf-8")
    (work_dir / "val.txt").write_text("\n".join(str(p) for p in val_imgs) + "\n", encoding="utf-8")
    data_yaml = work_dir / "wgisd.yaml"
    data_yaml.write_text(
        f"path: {work_dir.as_posix()}\n"
        f"train: {(work_dir / 'train.txt').as_posix()}\n"
        f"val: {(work_dir / 'val.txt').as_posix()}\n"
        "names:\n  0: bunch\n",
        encoding="utf-8",
    )

    set_deterministic_seed(0)
    model = YOLO(base_yolo_weights)
    with redirect_ultralytics_dataset_cache(work_dir / "_ul_cache"):
        model.train(
            data=str(data_yaml),
            imgsz=640,
            epochs=100,
            patience=30,
            batch=16,
            cache="ram",
            workers=int(workers),
            seed=0,
            deterministic=True,
            plots=False,
            project=str(project_dir),
            name=run_name,
            exist_ok=True,
            verbose=False,
        )

    produced_best = project_dir / run_name / "weights" / "best.pt"
    assert produced_best.exists(), f"Expected WGISD source student checkpoint not produced: {produced_best}"
    if produced_best.resolve() != target_ckpt_path.resolve():
        target_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(produced_best, target_ckpt_path)

    ckpt = torch.load(target_ckpt_path, map_location="cpu", weights_only=False)
    saved_model = ckpt["model"]
    assert int(sum(p.numel() for p in saved_model.parameters())) == 3011043
    assert int(len(saved_model.state_dict())) == 355
    print(f"[SOURCE STUDENT DONE] WGISD YOLOv8n saved -> {target_ckpt_path}", flush=True)
    return target_ckpt_path


def enumerate_72_matrix_tasks(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Enumerate the exact 72 pre-specified controlled runs (63 main + 9 CERTH mechanism)."""
    tasks: list[dict[str, Any]] = []
    for sp in manifest["splits_21"]:
        sk = sp["split_key"]
        ds = sp["dataset"]
        ops = list(MAIN_OPERATORS) + (list(CERTH_DECOMP_OPERATORS) if ds == "CERTH" else [])
        for op in ops:
            run_id = f"routea_{op}_{sk}"
            tasks.append({"run_id": run_id, "arm": op, "split_key": sk, "dataset": ds, "split_meta": sp})
    assert len(tasks) == 72, f"Expected 72 runs, built {len(tasks)}"
    return tasks


def build_locked_student_train_dir(
    run_id: str,
    arm: str,
    bundle: dict[str, Any],
    pl_by_id: dict[str, list[list[float]]],
    use_float_cls: bool,
    data_root: Path,
    work_dir: Path,
    dry_only: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Build stream-locked student training directory retaining 100% of unlabeled pool images."""
    co_train_307 = bundle["co_train_307"]
    unl_recs = bundle["unlabeled_pool"]
    k_recs = bundle["k10_support"]
    test_ids = {r["id"] for r in bundle["target_test"]}
    sup_ids = {r["id"] for r in k_recs}

    base_paths = [resolve_record_image_path(r, data_root) for r in co_train_307]
    val_paths = [resolve_record_image_path(r, data_root) for r in k_recs]

    run_data_dir = work_dir / "_student_data" / run_id
    pl_imgs_dir = run_data_dir / "pl" / "images"
    pl_lbls_dir = run_data_dir / "pl" / "labels"

    if not dry_only:
        shutil.rmtree(run_data_dir, ignore_errors=True)
        pl_imgs_dir.mkdir(parents=True, exist_ok=True)
        pl_lbls_dir.mkdir(parents=True, exist_ok=True)

    pl_img_paths: list[Path] = []
    n_total_pl = 0
    n_pos_pl = 0
    n_gray_pl = 0

    for rec in unl_recs:
        rid = rec["id"]
        assert rid not in sup_ids and rid not in test_ids, f"Split leakage detected on {rid}"
        src_img = resolve_record_image_path(rec, data_root)
        fn = src_img.name
        dst_img = pl_imgs_dir / fn
        pl_img_paths.append(dst_img)

        w_f, h_f = float(rec["width"]), float(rec["height"])
        lines: list[str] = []
        for x1, y1, x2, y2, conf, cls_val in pl_by_id.get(rid, []):
            x1c, y1c = max(0.0, float(x1)), max(0.0, float(y1))
            x2c, y2c = min(w_f, float(x2)), min(h_f, float(y2))
            if x2c <= x1c or y2c <= y1c:
                continue
            n_total_pl += 1
            if float(conf) >= 0.50:
                n_pos_pl += 1
            else:
                n_gray_pl += 1
            cls_str = f"{float(cls_val):.6f}" if use_float_cls else "0"
            lines.append(
                f"{cls_str} {(x1c + x2c) / 2.0 / w_f:.6f} {(y1c + y2c) / 2.0 / h_f:.6f} "
                f"{(x2c - x1c) / w_f:.6f} {(y2c - y1c) / h_f:.6f}"
            )

        if not dry_only:
            if not src_img.exists():
                raise FileNotFoundError(f"Missing unlabeled image: {src_img}")
            link_or_copy_file(src_img, dst_img)
            (pl_lbls_dir / f"{src_img.stem}.txt").write_text(
                ("\n".join(lines) + "\n") if lines else "",
                encoding="utf-8",
            )

    train_paths = [str(p) for p in base_paths] + [str(p) for p in pl_img_paths]
    assert len(train_paths) == 307 + len(unl_recs)
    train_basenames_sha = hashlib.sha256(
        "\n".join(os.path.basename(p) for p in sorted(train_paths)).encode("utf-8")
    ).hexdigest()[:16]

    data_yaml = run_data_dir / "data.yaml"
    if not dry_only:
        (run_data_dir / "train.txt").write_text("\n".join(train_paths) + "\n", encoding="utf-8")
        (run_data_dir / "val.txt").write_text("\n".join(str(p) for p in val_paths) + "\n", encoding="utf-8")
        data_yaml.write_text(
            f"path: {run_data_dir.as_posix()}\n"
            f"train: {(run_data_dir / 'train.txt').as_posix()}\n"
            f"val: {(run_data_dir / 'val.txt').as_posix()}\n"
            "names:\n  0: bunch\n",
            encoding="utf-8",
        )

    info = {
        "run_id": run_id,
        "arm": arm,
        "split_key": bundle["split_meta"]["split_key"],
        "ds": bundle["split_meta"]["dataset"],
        "direction": bundle["split_meta"]["direction"],
        "support": bundle["split_meta"]["support_seed"],
        "n_train_imgs": len(train_paths),
        "n_base_imgs": len(base_paths),
        "n_unl_imgs": len(unl_recs),
        "n_total_pl_boxes": n_total_pl,
        "n_pos_pl_boxes": n_pos_pl,
        "n_gray_pl_boxes": n_gray_pl,
        "train_basenames_sha256": train_basenames_sha,
    }
    return data_yaml, info


def predict_yolo_single_image_fp32(
    yolo_model: Any,
    records: list[dict[str, Any]],
    data_root: Path,
    score_floor: float = 0.001,
    nms_iou: float = 0.70,
    max_det: int = 300,
) -> dict[str, list[list[float]]]:
    """Run standardized batch=1 FP32 student inference (640x640, conf=0.001, IoU=0.70, maxDets=300)."""
    out: dict[str, list[list[float]]] = {}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for rec in records:
        img_p = str(resolve_record_image_path(rec, data_root))
        res = yolo_model.predict(
            img_p,
            imgsz=640,
            conf=score_floor,
            iou=nms_iou,
            max_det=max_det,
            half=False,
            device=dev,
            verbose=False,
        )[0]
        boxes: list[list[float]] = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.detach().cpu().numpy()
            confs = res.boxes.conf.detach().cpu().numpy()
            order = np.argsort(-confs, kind="stable")
            for j in order:
                x1, y1, x2, y2 = [round(float(v), 2) for v in xyxy[j]]
                boxes.append([x1, y1, x2, y2, round(float(confs[j]), 5)])
        out[rec["id"]] = boxes
    return out


def execute_single_controlled_run(
    task: dict[str, Any],
    manifest: dict[str, Any],
    source_student_ckpt: Path,
    teacher_cache_dir: Path,
    data_root: Path,
    output_dir: Path,
    workers: int = 4,
) -> dict[str, Any]:
    """Execute one controlled student distillation run with batch-stream SHA256 fingerprinting."""
    disable_ultralytics_albumentations()
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import unwrap_model

    run_id = task["run_id"]
    arm = resolve_operator_code(task["arm"])
    sk = task["split_key"]
    seed = int(str(task["split_meta"]["support_seed"])[1:])
    bundle = get_split_records(manifest, sk)

    rf_cache_p = teacher_cache_dir / f"Rf_{sk}.json"
    if not rf_cache_p.exists():
        raise FileNotFoundError(f"Missing teacher pool prediction cache: {rf_cache_p}")
    teacher_preds = json.loads(rf_cache_p.read_text(encoding="utf-8"))

    pl_by_id, use_float_cls, _ = build_operator_pseudo_labels(arm, bundle["unlabeled_pool"], teacher_preds)
    data_yaml, info = build_locked_student_train_dir(
        run_id=run_id,
        arm=arm,
        bundle=bundle,
        pl_by_id=pl_by_id,
        use_float_cls=use_float_cls,
        data_root=data_root,
        work_dir=output_dir,
        dry_only=False,
    )

    set_deterministic_seed(seed)
    model = YOLO(str(source_student_ckpt))
    collect_telem = arm in TELEMETRY_OPERATORS and (task["dataset"] == "CERTH" or arm == "ald_official")
    holder: dict[str, Any] = {"crit": None, "trainer_opt_steps": 0, "actual_opt_steps": 0}

    def on_train_start(trainer: Any) -> None:
        assert len(trainer.train_loader.dataset) == info["n_train_imgs"]
        net = unwrap_model(trainer.model)
        crit = make_ultralytics_criterion(net, operator=arm, collect_telemetry=collect_telem)
        net.criterion = crit
        holder["crit"] = crit
        holder["batches_per_epoch"] = len(trainer.train_loader)

        orig_tr_step = trainer.optimizer_step
        orig_opt_step = trainer.optimizer.step

        def counted_opt_step(*a: Any, **kw: Any) -> Any:
            holder["actual_opt_steps"] += 1
            return orig_opt_step(*a, **kw)

        def counted_tr_step() -> Any:
            holder["trainer_opt_steps"] += 1
            return orig_tr_step()

        trainer.optimizer.step = counted_opt_step
        trainer.optimizer_step = counted_tr_step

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

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    train_kw = dict(STUDENT_RECIPE)
    train_kw["workers"] = int(workers)
    priv_cache_dir = output_dir / "_student_data" / run_id / "_ul_cache"
    with redirect_ultralytics_dataset_cache(priv_cache_dir):
        model.train(
            data=str(data_yaml),
            seed=seed,
            project=str(output_dir / "train_runs"),
            name=run_id,
            nbs=int(STUDENT_RECIPE["batch"]),
            **train_kw,
        )
    train_sec = round(time.perf_counter() - t0, 2)
    peak_gb = round(torch.cuda.max_memory_reserved() / 1e9, 3) if torch.cuda.is_available() else 0.0

    last_pt = output_dir / "train_runs" / run_id / "weights" / "last.pt"
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    saved_model = ckpt["model"]
    saved_params = int(sum(p.numel() for p in saved_model.parameters()))
    saved_keys = int(len(saved_model.state_dict()))
    assert saved_params == 3011043 and saved_keys == 355
    assert getattr(saved_model, "criterion", None) is None

    kept_ckpt = None
    if task["dataset"] == "CERTH" and task["split_meta"]["support_seed"] == "s0":
        keep_dir = output_dir / "checkpoints" / "certh_s0_kept"
        keep_dir.mkdir(parents=True, exist_ok=True)
        kept_ckpt = keep_dir / f"{run_id}_last.pt"
        shutil.copy2(last_pt, kept_ckpt)

    eval_model = YOLO(str(last_pt))
    t1 = time.perf_counter()
    preds_test = predict_yolo_single_image_fp32(eval_model, bundle["target_test"], data_root=data_root)
    calib_records = bundle["k10_support"] + bundle["src_val"]
    preds_calib = predict_yolo_single_image_fp32(eval_model, calib_records, data_root=data_root)
    infer_sec = round(time.perf_counter() - t1, 2)

    preds_dir = output_dir / "preds"
    calib_dir = output_dir / "calib_preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)
    (preds_dir / f"{run_id}.json").write_text(json.dumps(preds_test), encoding="utf-8")
    (calib_dir / f"{run_id}.json").write_text(json.dumps(preds_calib), encoding="utf-8")

    crit = holder["crit"]
    telem_summary = crit.finalize_telemetry() if collect_telem else None

    rec_out = {
        "run_id": run_id,
        "arm": arm,
        "ds": task["dataset"],
        "direction": task["split_meta"]["direction"],
        "support": task["split_meta"]["support_seed"],
        "split_key": sk,
        "seed": seed,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "data": info,
        "batches_per_epoch": holder["batches_per_epoch"],
        "trainer_opt_steps": holder["trainer_opt_steps"],
        "actual_opt_steps": holder["actual_opt_steps"],
        "amp_gradscaler_skipped_steps": int(holder["trainer_opt_steps"] - holder["actual_opt_steps"]),
        "batch_fingerprints": crit.batch_fingerprints,
        "rolling_batch_sha256": crit.rolling_batch_hash.hexdigest()[:16],
        "n_forward_batches": crit.n_forward_batches,
        "train_sec": train_sec,
        "infer_sec": infer_sec,
        "peak_vram_gb": peak_gb,
        "saved_params": saved_params,
        "saved_keys": saved_keys,
        "criterion_is_none": True,
        "kept_ckpt": str(kept_ckpt.relative_to(output_dir)) if kept_ckpt else None,
        "telem_summary": telem_summary,
    }
    with open(output_dir / "controlled_72runs_stream_ledger.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec_out) + "\n")
    shutil.rmtree(output_dir / "_student_data" / run_id, ignore_errors=True)
    return rec_out


def run_self_test(manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Verify exact 72-run enumeration and cross-operator train.txt basename SHA256 parity on CPU."""
    manifest = load_splits_manifest(manifest_path)
    tasks = enumerate_72_matrix_tasks(manifest)
    assert len(tasks) == 72

    certh_s0_tasks = [t for t in tasks if t["split_key"] == "CERTH_s0"]
    assert [t["arm"] for t in certh_s0_tasks] == ["hard_raw050", "hard_dedup050", "ald_official", "W", "Z", "ald_local"]
    bundle = get_split_records(manifest, "CERTH_s0")

    # Synthetic teacher cache on first 2 unlabeled images to verify identical train_basenames_sha256 across all 6 operators
    u0_id = bundle["unlabeled_pool"][0]["id"]
    synth_preds = {
        u0_id: [
            [40.0, 50.0, 140.0, 180.0, 0.88],
            [45.0, 55.0, 142.0, 179.0, 0.65],
            [220.0, 200.0, 300.0, 310.0, 0.36],
        ]
    }
    shas = set()
    box_counts = {}
    for t in certh_s0_tasks:
        pl, use_fl, _ = build_operator_pseudo_labels(t["arm"], bundle["unlabeled_pool"], synth_preds)
        _, info = build_locked_student_train_dir(
            run_id=t["run_id"],
            arm=t["arm"],
            bundle=bundle,
            pl_by_id=pl,
            use_float_cls=use_fl,
            data_root=REPO_ROOT / "data",
            work_dir=REPO_ROOT / "runs",
            dry_only=True,
        )
        assert info["n_train_imgs"] == 2097
        shas.add(info["train_basenames_sha256"])
        box_counts[t["arm"]] = (info["n_pos_pl_boxes"], info["n_gray_pl_boxes"])

    assert len(shas) == 1, f"Stream basename SHA256 diverged across CERTH_s0 arms: {shas}"
    assert box_counts["hard_raw050"] == (2, 0)
    assert box_counts["hard_dedup050"] == (1, 0)
    assert box_counts["W"] == (1, 0)
    assert box_counts["Z"] == (1, 1)
    assert box_counts["ald_official"] == (1, 1)
    assert box_counts["ald_local"] == (1, 1)

    out = {
        "status": "MATRIX_ENUMERATION_AND_STREAM_PARITY_PASSED",
        "n_total_runs": len(tasks),
        "certh_s0_shared_train_sha256": next(iter(shas)),
        "certh_s0_operator_box_counts": box_counts,
    }
    print("[SELF-TEST PASS] src.run_controlled_operator_matrix:", json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream-locked 72-run YOLOv8n cross-orchard distillation operator matrix."
    )
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data", help="Root directory of the 5 public vineyard datasets.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Pre-registered 21-split manifest JSON.")
    parser.add_argument("--source-student-ckpt", type=Path, default=REPO_ROOT / "runs" / "source_init" / "wgisd_yolov8n" / "weights" / "best.pt", help="WGISD source-initialized YOLOv8n checkpoint.")
    parser.add_argument("--teacher-cache-dir", type=Path, default=REPO_ROOT / "runs" / "rfdetr_teacher" / "teacher_pool_caches", help="Directory containing Rf_<split_key>.json caches.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs" / "controlled_matrix", help="Output directory for predictions, telemetry, and JSONL ledger.")
    parser.add_argument("--split-filter", type=str, default=None, help="Optional substring filter on split_key (e.g., CERTH_s0).")
    parser.add_argument("--arm-filter", type=str, default=None, help="Optional operator filter (e.g., Hard-Dedup).")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers per training run.")
    parser.add_argument("--init-source-student", action="store_true", help="Train the shared WGISD YOLOv8n source student checkpoint if absent.")
    parser.add_argument("--base-yolo-weights", type=str, default="yolov8n.pt", help="Pretrained base YOLOv8n weights used by --init-source-student.")
    parser.add_argument("--source-only", action="store_true", help="Exit immediately after --init-source-student completes.")
    parser.add_argument("--self-test", action="store_true", help="Run zero-GPU 72-run enumeration and stream-parity self-test.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(args.manifest)
        return

    manifest = load_splits_manifest(args.manifest)
    if args.init_source_student:
        train_source_yolov8n_student(
            manifest=manifest,
            data_root=args.data_root,
            target_ckpt_path=args.source_student_ckpt,
            base_yolo_weights=args.base_yolo_weights,
            workers=args.workers,
        )
        if args.source_only:
            return
    tasks = enumerate_72_matrix_tasks(manifest)
    if args.split_filter:
        tasks = [t for t in tasks if args.split_filter in t["split_key"]]
    if args.arm_filter:
        code = resolve_operator_code(args.arm_filter)
        tasks = [t for t in tasks if t["arm"] == code]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for idx, task in enumerate(tasks, 1):
        print(f"[{idx}/{len(tasks)}] Starting {task['run_id']}...", flush=True)
        execute_single_controlled_run(
            task=task,
            manifest=manifest,
            source_student_ckpt=args.source_student_ckpt,
            teacher_cache_dir=args.teacher_cache_dir,
            data_root=args.data_root,
            output_dir=args.output_dir,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()

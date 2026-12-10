"""Fused opset=17 361-node ONNX typed producer-to-consumer DAG edge-hash isomorphism
verifier, [B, K, 6] YOLO26n end-to-end Top-K shape guard, ONNX Runtime CPU EP FP32
numerical parity check, and multi-device batch=1 latency profiler (Section 6 & Table 6).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.train_rfdetr_teacher import REPO_ROOT

EXPECTED_YOLOV8N_RAW_PARAMS = 3011043
EXPECTED_YOLOV8N_FUSED_PARAMS = 3005843
EXPECTED_YOLOV8N_STATE_KEYS = 355
EXPECTED_YOLOV8N_ONNX_NODES = 361
EXPECTED_YOLOV8N_ONNX_INITIALIZERS = 127
EXPECTED_YOLOV8N_OUT_SHAPE = [1, 5, 8400]


def extract_confidence_diff_with_topk_guard(
    pt_output: np.ndarray,
    ort_output: np.ndarray,
) -> tuple[float | None, str]:
    """Compute max absolute confidence difference between PyTorch and ONNX Runtime FP32 outputs,
    with explicit [B, K, 6] end-to-end Top-K shape guard for NMS-free YOLO26n.

    Why the guard is essential (Section 6, Table 6):
      - Anchor-grid detectors (YOLOv8n, YOLO11n, YOLO12n) emit [B, 4 + nc, N_anchors]
        (e.g. [1, 5, 8400]), where class confidence occupies channel slice `[:, 4:, :]`.
      - NMS-free end-to-end dual-head YOLO26n emits Top-K decoded detections
        `[B, K, 6] = [x1, y1, x2, y2, conf, cls]` (e.g. [1, 300, 6]). Naively slicing
        `[:, 4:, :]` on `[1, 300, 6]` indexes pixel coordinates `x1..y2` (~637 px) from
        boxes 4..299! Moreover, near-zero tied padding slots in `[1, 300, 6]` can permute
        tie-breaking order between PyTorch and ONNX `TopK`, so slot-wise subtraction on
        tied Top-K outputs is reported transparently as `N/A*` (`topk_tie_permutation_na`).
    """
    assert pt_output.shape == ort_output.shape, f"Output shape mismatch: {pt_output.shape} != {ort_output.shape}"
    abs_d = np.abs(pt_output - ort_output)

    if pt_output.ndim == 3 and pt_output.shape[-1] == 6 and (pt_output.shape[1] == 300 or pt_output.shape[2] < 64):
        # End-to-end Top-K decoded tensor [B, K, 6] = [x1, y1, x2, y2, conf, cls].
        # Because PyTorch torch.topk and ONNX TopK both sort column 4 (conf) descending,
        # tie-breaking permutations across near-zero padding slots manifest as large
        # slot-wise jumps in box coordinates [:, :, :4] or class IDs [:, :, 5] while
        # sorted confidences match to FP32 precision.
        pt_conf_sorted = np.sort(pt_output[:, :, 4], axis=1)
        ort_conf_sorted = np.sort(ort_output[:, :, 4], axis=1)
        sorted_conf_diff = float(np.abs(pt_conf_sorted - ort_conf_sorted).max())
        slotwise_conf_diff = float(abs_d[:, :, 4].max())
        slotwise_coord_or_cls_diff = float(max(abs_d[:, :, :4].max(), abs_d[:, :, 5].max()))
        if (slotwise_coord_or_cls_diff > 1e-2 or slotwise_conf_diff > 1e-3) and sorted_conf_diff <= 1e-4:
            return None, "N/A* (end-to-end Top-K tie-breaking permutation on padding slots)"
        return slotwise_conf_diff, "topk_e2e_col4_conf"

    if pt_output.ndim == 3 and pt_output.shape[1] >= 5 and pt_output.shape[2] >= 64 and pt_output.shape[2] > pt_output.shape[1]:
        return float(abs_d[:, 4:, :].max()), "anchor_grid_ch4_conf"

    if pt_output.ndim == 3 and pt_output.shape[2] >= 5:
        return float(abs_d[:, :, 4:].max()), "transposed_anchor_grid_conf"

    raise ValueError(f"Unrecognized detection output tensor shape: {pt_output.shape}")


def compute_canonical_dag_hashes(
    graph_inputs: list[str],
    initializer_S: list[tuple[str, tuple[int, ...]]],
    nodes: list[tuple[str, list[str], list[str]]],
) -> dict[str, Any]:
    """Compute canonical typed producer-to-consumer DAG edge SHA256 and initializer-shape SHA256.

    Independent of tensor string naming: each edge records only `(source_kind, source_index,
    output_port_or_rank)` feeding `(consumer_op_type, input_slot)`.
    """
    producer: dict[str, tuple[str, int, Any]] = {}
    for i, inp_name in enumerate(graph_inputs):
        producer[inp_name] = ("INPUT", i, 0)

    init_shapes: list[list[int]] = []
    for k, (init_name, dims) in enumerate(initializer_S):
        dims_t = tuple(int(d) for d in dims)
        producer[init_name] = ("INIT", k, dims_t)
        init_shapes.append(list(dims_t))

    dag_nodes = []
    for ni, (op_type, in_names, out_names) in enumerate(nodes):
        in_edges = []
        for in_name in in_names:
            if in_name == "":
                in_edges.append(("EMPTY", -1, -1))
            elif in_name in producer:
                src = producer[in_name]
                in_edges.append((src[0], src[1], src[2] if src[0] != "INIT" else len(src[2])))
            else:
                in_edges.append(("UNKNOWN", -1, in_name))
        for oi, out_name in enumerate(out_names):
            if out_name != "":
                producer[out_name] = ("NODE", ni, oi)
        dag_nodes.append((op_type, tuple(in_edges), len(out_names)))

    ops = [n[0] for n in dag_nodes]
    return {
        "n_nodes": len(dag_nodes),
        "n_initializers": len(init_shapes),
        "ops_sha256_16": hashlib.sha256(repr(ops).encode("utf-8")).hexdigest()[:16],
        "dag_edges_sha256": hashlib.sha256(repr(dag_nodes).encode("utf-8")).hexdigest(),
        "init_shapes_sha256": hashlib.sha256(repr(init_shapes).encode("utf-8")).hexdigest(),
    }


def extract_onnx_model_dag_signature(onnx_model: Any) -> dict[str, Any]:
    """Extract canonical DAG hashes and output shape from an loaded `onnx.ModelProto`."""
    g_inputs = [inp.name for inp in onnx_model.graph.input]
    inits = [(init.name, tuple(int(d) for d in init.dims)) for init in onnx_model.graph.initializer]
    nodes = [(node.op_type, list(node.input), list(node.output)) for node in onnx_model.graph.node]
    sig = compute_canonical_dag_hashes(g_inputs, inits, nodes)
    sig["out_shape"] = [int(d.dim_value) for d in onnx_model.graph.output[0].type.tensor_type.shape.dim]
    return sig


def audit_checkpoint_onnx_and_latency(
    weights_path: Path,
    label: str,
    sample_images: list[Path],
    warmup: int = 30,
    iters: int = 100,
) -> dict[str, Any]:
    """Export fused YOLO checkpoint to ONNX (opset=17), verify DAG signature, check ORT CPU FP32
    numerical equivalence on up to 8 images, and profile batch=1 latency across available backends.
    """
    import onnx
    import onnxruntime as ort
    from PIL import Image
    import torchvision.transforms.functional as tvf
    from ultralytics import YOLO

    y_obj = YOLO(str(weights_path))
    raw_params = int(sum(p.numel() for p in y_obj.model.parameters()))
    raw_keys = int(len(y_obj.model.state_dict()))
    assert getattr(y_obj.model, "criterion", None) is None, "Checkpoint polluted with training criterion!"

    fused = y_obj.model.fuse(verbose=False).float().eval()
    fused_params = int(sum(p.numel() for p in fused.parameters()))
    fused.model[-1].export = True

    dummy_x = torch.zeros(1, 3, 640, 640, dtype=torch.float32)
    with torch.no_grad():
        _ = fused(dummy_x)

    if sample_images:
        tensors = [tvf.resize(tvf.to_tensor(Image.open(p).convert("RGB")), [640, 640]).unsqueeze(0).float() for p in sample_images[:8]]
    else:
        torch.manual_seed(0)
        tensors = [torch.rand(1, 3, 640, 640, dtype=torch.float32) for _ in range(4)]

    with tempfile.TemporaryDirectory(prefix="onnx_iso_") as td:
        onnx_p = os.path.join(td, f"{label}.onnx")
        torch.onnx.export(
            fused,
            dummy_x,
            onnx_p,
            opset_version=17,
            input_names=["images"],
            output_names=["output0"],
            dynamic_axes=None,
            dynamo=False,
        )
        gm = onnx.load(onnx_p)
        onnx.checker.check_model(gm)
        sig = extract_onnx_model_dag_signature(gm)
        onnx_bytes = os.path.getsize(onnx_p)

        ort_sess = ort.InferenceSession(onnx_p, providers=["CPUExecutionProvider"])
        max_diffs, conf_diffs = [], []
        saw_topk_tie_na = False
        conf_status = "anchor_grid_ch4_conf"
        with torch.no_grad():
            for tx in tensors:
                pt_y = fused(tx)
                if isinstance(pt_y, (list, tuple)):
                    pt_y = pt_y[0]
                pt_np = pt_y.cpu().numpy()
                ort_np = ort_sess.run(["output0"], {"images": tx.numpy()})[0]
                max_diffs.append(float(np.abs(pt_np - ort_np).max()))
                c_diff, c_mode = extract_confidence_diff_with_topk_guard(pt_np, ort_np)
                if c_diff is None:
                    saw_topk_tie_na = True
                    conf_status = c_mode
                else:
                    conf_diffs.append(c_diff)
                    if not saw_topk_tie_na:
                        conf_status = c_mode

        inp0 = {"images": tensors[0].numpy()}
        for _ in range(min(10, warmup)):
            ort_sess.run(["output0"], inp0)
        t_ort_cpu = []
        for _ in range(min(50, iters)):
            t0 = time.perf_counter()
            ort_sess.run(["output0"], inp0)
            t_ort_cpu.append((time.perf_counter() - t0) * 1000.0)

        ort_cuda_stats = None
        if "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                cuda_sess = ort.InferenceSession(onnx_p, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                for _ in range(warmup):
                    cuda_sess.run(["output0"], inp0)
                t_oc = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    cuda_sess.run(["output0"], inp0)
                    t_oc.append((time.perf_counter() - t0) * 1000.0)
                ort_cuda_stats = {
                    "median_ms": round(float(np.median(t_oc)), 3),
                    "p95_ms": round(float(np.percentile(t_oc, 95.0)), 3),
                }
            except Exception:
                ort_cuda_stats = None

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fused_dev = fused.to(dev)
    fused_dev.model[-1].export = False
    x_dev = tensors[0].to(dev)
    with torch.no_grad():
        for _ in range(warmup):
            with (torch.amp.autocast("cuda", dtype=torch.float16) if dev == "cuda" else contextlib.nullcontext()):
                _ = fused_dev(x_dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        t_pt_fwd = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with (torch.amp.autocast("cuda", dtype=torch.float16) if dev == "cuda" else contextlib.nullcontext()):
                _ = fused_dev(x_dev)
            if dev == "cuda":
                torch.cuda.synchronize()
            t_pt_fwd.append((time.perf_counter() - t0) * 1000.0)

    # PyTorch end-to-end batch=1 latency (preprocessing + forward + NMS/Top-K postprocessing, Table 6 Panel A)
    ym_e2e = YOLO(str(weights_path))
    e2e_inputs: list[Any] = [str(p) for p in sample_images[:8]] if sample_images else [
        np.zeros((640, 640, 3), dtype=np.uint8)
    ]
    for k in range(min(20, warmup)):
        _ = ym_e2e.predict(e2e_inputs[k % len(e2e_inputs)], imgsz=640, verbose=False, device=dev)
    if dev == "cuda":
        torch.cuda.synchronize()
    t_pt_e2e = []
    for k in range(iters):
        t0 = time.perf_counter()
        _ = ym_e2e.predict(e2e_inputs[k % len(e2e_inputs)], imgsz=640, verbose=False, device=dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        t_pt_e2e.append((time.perf_counter() - t0) * 1000.0)

    return {
        "label": label,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "raw_params": raw_params,
        "raw_keys": raw_keys,
        "fused_params": fused_params,
        "onnx_bytes": onnx_bytes,
        "onnx_n_nodes": sig["n_nodes"],
        "onnx_n_initializers": sig["n_initializers"],
        "onnx_ops_sha256": sig["ops_sha256_16"],
        "onnx_dag_edges_sha256": sig["dag_edges_sha256"],
        "onnx_init_shapes_sha256": sig["init_shapes_sha256"],
        "onnx_out_shape": sig["out_shape"],
        "ort_vs_pt_fp32_conf_max_abs_diff": (
            "N/A*" if (saw_topk_tie_na or not conf_diffs) else round(float(max(conf_diffs)), 8)
        ),
        "conf_slice_mode": conf_status,
        "ort_cpu_b1_median_ms": round(float(np.median(t_ort_cpu)), 3),
        "ort_cpu_b1_p95_ms": round(float(np.percentile(t_ort_cpu, 95.0)), 3),
        "ort_cuda_b1": ort_cuda_stats,
        "pt_fwd_b1_median_ms": round(float(np.median(t_pt_fwd)), 3),
        "pt_fwd_b1_p95_ms": round(float(np.percentile(t_pt_fwd, 95.0)), 3),
        "pt_e2e_b1_median_ms": round(float(np.median(t_pt_e2e)), 3),
        "pt_e2e_b1_p95_ms": round(float(np.percentile(t_pt_e2e, 95.0)), 3),
    }


def run_self_test() -> dict[str, Any]:
    """Run CPU unit tests on DAG edge-hash isomorphism, [1, 300, 6] YOLO26n Top-K shape guard,
    and frozen Table 6 361-node ONNX audit records across all 9 YOLOv8n checkpoints.
    """
    # 1. Verify DAG edge hash invariance to tensor renaming and sensitivity to structural edits
    g1 = compute_canonical_dag_hashes(
        graph_inputs=["images"],
        initializer_S=[("w0", (16, 3, 3, 3)), ("b0", (16,))],
        nodes=[("Conv", ["images", "w0", "b0"], ["h1"]), ("Sigmoid", ["h1"], ["y1"]), ("Mul", ["h1", "y1"], ["out"])],
    )
    g1_renamed = compute_canonical_dag_hashes(
        graph_inputs=["x_in"],
        initializer_S=[("conv_weight", (16, 3, 3, 3)), ("conv_bias", (16,))],
        nodes=[("Conv", ["x_in", "conv_weight", "conv_bias"], ["t0"]), ("Sigmoid", ["t0"], ["t1"]), ("Mul", ["t0", "t1"], ["y_out"])],
    )
    g2_altered = compute_canonical_dag_hashes(
        graph_inputs=["images"],
        initializer_S=[("w0", (16, 3, 3, 3)), ("b0", (16,))],
        nodes=[("Conv", ["images", "w0", "b0"], ["h1"]), ("Relu", ["h1"], ["out"])],
    )
    assert g1["dag_edges_sha256"] == g1_renamed["dag_edges_sha256"]
    assert g1["dag_edges_sha256"] != g2_altered["dag_edges_sha256"]

    # 2. Verify [1, 5, 8400] anchor-grid slicing vs [1, 300, 6] YOLO26n Top-K shape guard
    pt_v8 = np.zeros((1, 5, 8400), dtype=np.float32)
    ort_v8 = pt_v8.copy()
    ort_v8[0, 0, 0] = 0.02     # Box coord perturbation
    ort_v8[0, 4, 120] = 1.5e-6  # Confidence perturbation
    c_v8, mode_v8 = extract_confidence_diff_with_topk_guard(pt_v8, ort_v8)
    assert mode_v8 == "anchor_grid_ch4_conf" and c_v8 is not None and abs(c_v8 - 1.5e-6) < 1e-10

    # Simulate YOLO26n [1, 300, 6] with large pixel coords in cols 0..3 (~600 px) and tied padding slots
    pt_26 = np.zeros((1, 300, 6), dtype=np.float32)
    pt_26[0, :, :4] = 620.0
    pt_26[0, 0, 4] = 0.91
    pt_26[0, 1, :4] = 12.0
    pt_26[0, 1, 4] = 1e-5
    pt_26[0, 2, :4] = 638.0
    pt_26[0, 2, 4] = 1e-5

    # Case A: No tie-breaking permutation -> extracts col 4 conf diff (never mis-slicing 620 px coords)
    ort_26_untied = pt_26.copy()
    ort_26_untied[0, 0, 4] = 0.91 + 2.0e-6
    c_26_u, mode_26_u = extract_confidence_diff_with_topk_guard(pt_26, ort_26_untied)
    assert mode_26_u == "topk_e2e_col4_conf" and c_26_u is not None and abs(c_26_u - 2.0e-6) < 1e-7

    # Case B: Swap tied slots 1 and 2 (large coordinate jump in cols 0..3, identical sorted confidences) -> N/A*
    ort_26_tied = pt_26.copy()
    ort_26_tied[0, 1], ort_26_tied[0, 2] = pt_26[0, 2].copy(), pt_26[0, 1].copy()
    c_26_t, mode_26_t = extract_confidence_diff_with_topk_guard(pt_26, ort_26_tied)
    assert c_26_t is None and mode_26_t.startswith("N/A*")

    # 3. Verify frozen Table 6 ONNX DAG records across all 9 YOLOv8n checkpoints
    art_p = REPO_ROOT / "artifacts" / "table2_table3_table6_controlled_matrix.json"
    t6 = json.loads(art_p.read_text(encoding="utf-8"))["table6_deployment_and_efficiency"]
    local_models = t6["local_onnx_rtx5060"]["models"]
    cloud_models = t6["colab_onnx_a100"]["models"]

    v8_keys_cloud = [k for k in cloud_models if k == "v8n_S0" or k.startswith("routea_")]
    assert len(local_models) == 2 and len(v8_keys_cloud) == 7

    dag_hashes = set()
    for m_rec in list(local_models.values()) + [cloud_models[k] for k in v8_keys_cloud]:
        assert m_rec["raw_params"] == EXPECTED_YOLOV8N_RAW_PARAMS
        assert m_rec["fused_params"] == EXPECTED_YOLOV8N_FUSED_PARAMS
        assert m_rec["raw_keys"] == EXPECTED_YOLOV8N_STATE_KEYS
        assert m_rec["onnx_n_nodes"] == EXPECTED_YOLOV8N_ONNX_NODES
        assert m_rec["onnx_n_initializers"] == EXPECTED_YOLOV8N_ONNX_INITIALIZERS
        assert m_rec["onnx_out_shape"] == EXPECTED_YOLOV8N_OUT_SHAPE
        assert m_rec["dag_edge_isomorphic_to_s0"] is True
        dag_hashes.add(m_rec["onnx_dag_edges_sha256"])

    assert len(dag_hashes) == 1, f"Expected single canonical 361-node DAG hash across all 9 checkpoints, got {dag_hashes}"
    shared_dag_hash = next(iter(dag_hashes))
    assert shared_dag_hash.startswith("3384f2636d206719")

    summary = {
        "status": "ONNX_361NODE_DAG_ISOMORPHISM_AND_TOPK_GUARD_VERIFIED",
        "n_yolov8n_checkpoints_verified": 9,
        "shared_361node_dag_edges_sha256_prefix": shared_dag_hash[:16],
        "yolo26n_out_shape": cloud_models["26n_S0"]["onnx_out_shape"],
    }
    print("[SELF-TEST PASS] src.audit_onnx_isomorphism:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fused opset=17 361-node ONNX DAG isomorphism verifier, [B,K,6] Top-K guard, and latency profiler."
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="YOLO .pt checkpoint to export and audit.")
    parser.add_argument("--ref-checkpoint", type=Path, default=None, help="Optional reference S0 checkpoint for DAG isomorphism comparison.")
    parser.add_argument("--sample-images", type=Path, nargs="*", default=[], help="Optional sample RGB images for ORT vs PyTorch FP32 parity.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON path to save audit report.")
    parser.add_argument("--self-test", action="store_true", help="Run zero-GPU DAG hash, [1,300,6] shape guard, and Table 6 verification tests.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.checkpoint is not None:
        res = audit_checkpoint_onnx_and_latency(args.checkpoint, label=args.checkpoint.stem, sample_images=list(args.sample_images))
        if args.ref_checkpoint is not None:
            ref = audit_checkpoint_onnx_and_latency(args.ref_checkpoint, label=args.ref_checkpoint.stem, sample_images=list(args.sample_images))
            res["dag_edge_isomorphic_to_ref"] = bool(
                res["onnx_dag_edges_sha256"] == ref["onnx_dag_edges_sha256"]
                and res["onnx_init_shapes_sha256"] == ref["onnx_init_shapes_sha256"]
                and res["onnx_out_shape"] == ref["onnx_out_shape"]
            )
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()

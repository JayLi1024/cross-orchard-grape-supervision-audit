# Protocol Scope Mismatch and Supervision Operator Sensitivity in Cross-Orchard Grape Bunch Detection and Counting: A Controlled Mechanism Study

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![pycocotools 2.0.11](https://img.shields.io/badge/pycocotools-2.0.11-2CA02C.svg)](src/evaluate_coco_and_bootstrap.py)
[![ONNX opset 17](https://img.shields.io/badge/ONNX-opset%2017%20(361%20nodes)-5A32A3.svg)](src/audit_onnx_isomorphism.py)

Official open-source code, pre-registered split manifests, sanitized verification artifacts, and deterministic zero-GPU reproduction suite accompanying the manuscript submitted to *Pattern Analysis and Applications* (Springer):

> **Protocol Scope Mismatch and Supervision Operator Sensitivity in Cross-Orchard Grape Bunch Detection and Counting: A Controlled Mechanism Study**

---

## 1. Scientific Overview

Cross-orchard grape bunch detectors are routinely selected using curve-integrated ranking metrics (`COCO AP`, `R@P70`), whereas field deployment requires integer cluster counting at a fixed confidence threshold ($\tau = 0.50$) across vineyards with heterogeneous trellis geometries, annotation scopes, and phenological stages. At any fixed operating threshold, image-level counting error obeys the exact accounting identity (Eq. 1):

$$\hat{N}_i - N_i = \text{FP}_i - \text{FN}_i, \qquad \text{MAE} = \frac{1}{N}\sum_{i=1}^{N} |\text{FP}_i - \text{FN}_i|.$$

Transferring a shared **Embrapa WGISD** source detector to **four independent vineyard systems (five public target benchmarks: `CERTH`, `CornellImmature` and `CornellClose` from `ViViD-5K`, `Aguiar`, and `SWJTU`)** under pre-frozen ten-shot ($K = 10$) support splits and cryptographic pixel-level independence ($0/3,771$ pairwise SHA256 collisions), this repository provides four fully reproducible mechanistic modules:

1. **Stream-Locked 72-Run Distillation Matrix & Live TAL Denominator Telemetry (§3–§4.1, Tables 2–3)**:
   Unweighted deduplicated offline transformer-to-YOLO pseudo-labeling (`Hard-Dedup`, `RF-DETR-Base` $\to$ `YOLOv8n`) exceeds official confidence-weighted *Adapt, Label, Distill* (`ALD-Official`, commit `81d720ff`) in point estimate across all five benchmarks, reaching five-benchmark Holm-Bonferroni significance under paired cluster Monte Carlo bootstrap ($B = 2,000$) on **3/5 benchmarks for `COCO AP (m=100)`** ($+0.85$ to $+2.95\text{ pp}$) and **4/5 benchmarks for `MAE@0.50`**. Live five-operator Task Aligned Learning (TAL) telemetry across $7,920$ full-stream batches and $120$ dual-path counterfactual probe batches refutes gray-zone positive-slot hijacking ($0.26\%$–$0.31\%$) and proves that $w = 0.5c$ foreground down-weighting under an unscaled denominator $S_{\text{all}}$ attenuates unnormalized foreground regression numerator mass $S_w = \sum_j w_j t_j$ by **$-41.7\%$** ($563.56 \to 328.52$), while decoupling 5-epoch transient confidence suppression from 20-epoch linear-decay steady-state convergence (`ALD-Local` vs. `ALD-Official`: $\Delta\text{AP}_{100} = +0.02\text{ pp}$, $p_{\text{raw}} = 0.9655$).
2. **Four-Configuration Progressive Spatial-Ignore Dissection & Closed `1,996`-GT Transitions (§4.2, Table 4)**:
   Tracking all $1,996$ CERTH test ground-truth (GT) instances with zero residual shows that adding a single-variable closed-interval $0.5 \times \text{stride}$ positive-border guard (`Spatial-Ignore (I)` $\to$ `Guarded-Ignore (I-Guard)`) intercepts all **$802,368$** raw in-box non-foreground ignore exposures (reducing actual in-box exemptions to **$0$**) and trims $-47\text{ FP}$, yet demotes $72$ marginal true positives back into $[0.25, 0.50)$ and fails $3/5$ pre-registered stopping gates.
3. **Zero-Test-Contact Monocular Disparity Probing & Deterministic $N = 150$ Dual-Rater Blind Audit (§5, Table 5, Figures 1–2)**:
   Support-only Depth Anything V2 Small probing ($197$ unique $K = 10$ support images; $79.66\%$ SWJTU candidate capture at $0.926\%$ GT false exclusion under fixed leave-one-out $q_{01}^{\text{GT}} - 0.25 \cdot \text{IQR}_{\text{GT}}$, $0/18$ non-SWJTU triggers) paired with a deterministic $N = 150$ dual-rater blind audit ($45$ unique $K = 10$ support images, $0$ test images, dataset-stratified whole-image cluster $\kappa = 0.8000$) separates **SWJTU harvest-row annotation scope truncation** ($45/45 = 100.0\%$ `[92.1%, 100.0%]` true bunches; overhead-pergola slant-range overlap collapsing 3D zero-foreground-loss rear capture `cap@0%` from $95.2\%$ to $0.0\%$) from **Aguiar May-to-June phenological date shift** ($94.8\%$ May post-bloom `tiny_grape_bunch` in pool vs. $85.9\%$ June `medium_grape_bunch` in test; blind GT consensus $8/9 = 88.9\%$ in June vs. $0/9 = 0.0\%$ in May).
4. **Fused `361`-Node ONNX (`opset=17`) Graph Isomorphism & Teacher Amortization (§6, Table 6)**:
   Verifies exact $3,005,843$-parameter fused `361`-node ONNX directed acyclic graph (DAG) edge-hash isomorphism (`3384f2636d206719...`) and `FP32` ONNX Runtime parity ($1.25 \times 10^{-6}$ to $2.71 \times 10^{-6}$) across nine `YOLOv8n` checkpoints, benchmarks four lightweight YOLO generations (`YOLOv8n`, `YOLO11n`, `YOLO12n`, and NMS-free `[1, 300, 6]` `YOLO26n`), and separates one-time WGISD source teacher initialization ($893.3\text{ s}$) from per-orchard offline $K = 10$ adaptation ($6.02$–$6.57\text{ GB}$ peak VRAM).

---

## 2. Mapping of Paper Sections, Tables 1–6, Figures 1–2, and Supervision Operators

### 2.1 Paper Sections, Tables, and Figures $\leftrightarrow$ Code & Artifacts

| Paper Unit | Content Summary | Primary Code Module / Script | Frozen Verification Artifact(s) |
|---|---|---|---|
| **§2.1–§2.2 & Table 1** | 4 vineyard systems (5 target benchmarks), cross-fold buffer exclusions, $0/3,771$ SHA256 zero-overlap proof, $G_{\text{eff}}$, and dual-reference OOF centered `Lag-1` | `src/evaluate_coco_and_bootstrap.py`<br>`src/train_rfdetr_teacher.py` | `manifests/k10_support_and_pool_splits.json`<br>`manifests/pre_blind_method_freeze_certificate.json`<br>`artifacts/table1_and_unified_cpu_audit.json` |
| **§3.1–§3.3 & Table 2** | Panel A (`NVIDIA L4` historical bounds + $K=10$ constant MAE) & Panel B (`NVIDIA A100` 63-run stream-locked matrix), 13-pt calibration, paired MC bootstrap ($B=2,000$), and 5-benchmark Holm-Bonferroni | `src/run_controlled_operator_matrix.py`<br>`src/evaluate_coco_and_bootstrap.py`<br>`scripts/verify_all_paper_tables.py` | `artifacts/table2_table3_table6_controlled_matrix.json`<br>`artifacts/controlled_72runs_stream_ledger.jsonl`<br>`artifacts/table1_and_unified_cpu_audit.json` |
| **§4.1 & Table 3** | Five-operator causal decomposition on CERTH (`Hard-Dedup`, `W`, `Z`, `ALD-Official`, `ALD-Local`), live `ALDLossV2` telemetry ($S_{\text{all}}, S_{\text{act}}, S_w, r_{\text{denom}}$), and counterfactual hijack probe ($0.26\%$–$0.31\%$) | `src/supervision_operators.py`<br>`src/run_controlled_operator_matrix.py` | `artifacts/table2_table3_table6_controlled_matrix.json`<br>`artifacts/controlled_72runs_stream_ledger.jsonl` |
| **§4.2 & Table 4** | Four-configuration progressive spatial-ignore probe on CERTH Split 1 (5 epochs / 660 steps), $0.5 \times \text{stride}$ positive guard ($802,368 \to 0$), 5-gate evaluator, and closed `1,996`-GT transition matrix (`-120 + 1 = -119`) | `src/supervision_operators.py`<br>`src/run_spatial_ignore_probe.py` | `artifacts/table4_spatial_ignore_1996gt_transitions.json` |
| **§5.1, Table 5 (Row 1), & Figures 1–2** | Support-only Depth Anything V2 Small inner-$50\% \times 50\%$ core median disparity $z_{\text{img}}$, leave-one-out $q_{01}^{\text{GT}} - 0.25 \cdot \text{IQR}_{\text{GT}}$ detector ($79.66\%$ capture, $0/18$ triggers), and renderer-checked diagnostic panels | `src/run_monocular_disparity_probe.py` | `artifacts/table5_monocular_disparity_loo_probe.json`<br>`figures/fig1_2d_area_vs_3d_depth_scatter.png`<br>`figures/fig2_swjtu_aguiar_depth_overlay_panel.png` |
| **§5.2–§5.3 & Table 5 (Rows 2–8)** | Deterministic $N = 150$ dual-rater blind protocol audit ($45$ unique $K=10$ support images), 5/3/2-class $\kappa$ & whole-image cluster bootstrap ($B=10,000$), Clopper-Pearson CIs, Batch-1 47-slot fallback accounting, and pergola `cap@0%` ($95.2\% \to 0.0\%$) | `scripts/reproduce_n150_blind_audit.py` | `audit_data/blind_dual_rater/blind_ratings_*.csv`<br>`audit_data/blind_dual_rater/hidden_key_batch*.json`<br>`audit_data/blind_dual_rater/n150_box_disparity_cache.json`<br>`audit_data/blind_dual_rater/blind_audit_rubric_en.md` |
| **§6 & Table 6 (Panels A–B)** | Fused `opset=17` `361`-node ONNX typed DAG edge-hash isomorphism, `[1, 300, 6]` `YOLO26n` Top-K shape guard, multi-device latency, and offline `RF-DETR-Base` teacher runtime/VRAM amortization | `src/audit_onnx_isomorphism.py`<br>`src/train_rfdetr_teacher.py` | `artifacts/table2_table3_table6_controlled_matrix.json` |

### 2.2 All Nine Pseudo-Label Supervision Operators (`src/supervision_operators.py`)

| Paper Operator Name | Canonical Code | Self-Dedup ($\text{IoU}=0.50$) | Positives ($c \ge 0.50$) Weight | Gray Zone ($0.25 \le c < 0.50$) Treatment | Loss Denominator | Evaluated In |
|---|---|---|---|---|---|---|
| `Hard-Raw` | `hard_raw050` | None | $w = 1.0$ | Discarded | $S_{\text{all}} = \sum_j t_j$ | Table 2 (21 splits), Table 6 |
| `Hard-Dedup` | `hard_dedup050` | On $c \ge 0.50$ | $w = 1.0$ | Discarded | $S_{\text{all}} = \sum_j t_j$ | Tables 2, 3, 4, 6 |
| `ALD-Official` | `ald_official` | On $c \ge 0.25$ | $w = 0.5c$ | Enters TAL at $w = 0$ | $S_{\text{all}} = \sum_j t_j$ | Tables 2, 3, 6 |
| `Weight-Only (W)` | `W` | On $c \ge 0.25$ | $w = 0.5c$ | Discarded after dedup | $S_{\text{all}} = \sum_j t_j$ | Table 3 (CERTH), Table 6 |
| `Zero-Weight-TAL (Z)` | `Z` | On $c \ge 0.25$ | $w = 1.0$ | Enters TAL at $w = 0$ | $S_{\text{all}} = \sum_j t_j$ | Table 3 (CERTH), Table 6 |
| `ALD-Local` | `ald_local` | On $c \ge 0.25$ | $w = 0.5c$ | Enters TAL at $w = 0$ | $S_{\text{act}} = \sum_j \mathbf{1}[w_j > 0] t_j$ | Table 3 (CERTH), Table 6 |
| `Spatial-Ignore (I)` | `I` | On $c \ge 0.25$ | $w = 1.0$ | Exits TAL; unguarded BCE ignore | $S_{\text{all}} = \sum_j t_j$ | Table 4 (CERTH Split 1) |
| `Guarded-Ignore (I-Guard)` | `I_guard05s` | On $c \ge 0.25$ | $w = 1.0$ | Exits TAL; closed $0.5 \times \text{stride}$ positive guard | $S_{\text{all}} = \sum_j t_j$ | Table 4 (CERTH Split 1), Table 6 |
| `Disjoint-Ignore (I-Disjoint)` | `I_disjoint` | On $c \ge 0.25$ | $w = 1.0$ | Prune pos-overlapping gray boxes, then ignore | $S_{\text{all}} = \sum_j t_j$ | Table 4 (CERTH Split 1) |

---

## 3. Quickstart Workflows

### Quickstart (A): Instant Zero-GPU Out-of-the-Box Verification (<15 Seconds)

No GPU and **zero external dataset downloads** are needed to run the PyTorch operator unit tests, deterministically recompute the $N = 150$ dual-rater blind audit from raw rating CSVs, and verify every metric in Tables 1–6:

```bash
# 1. Install minimal CPU verification packages (numpy, scipy, torch)
pip install numpy scipy torch

# 2. Run live PyTorch tensor, TAL telemetry, autograd gradient, and
#    closed-interval boundary anchor (236, 244) @ stride=8 unit tests
python -m src.supervision_operators --self-test

# 3. Deterministically recompute the entire N = 150 dual-rater blind audit
#    (5/3/2-class kappa, 10,000-draw box & whole-image cluster bootstraps,
#    Clopper-Pearson 95% CIs, Batch-1 47-slot fallback, and 95.2% -> 0.0% cap@0%)
python scripts/reproduce_n150_blind_audit.py

# 4. Audit 21/21 split batch-stream SHA256 parity across all 72 controlled runs,
#    0/3,771 dataset SHA256 zero-overlap, 1,996-GT transition closure (-120 + 1 = -119),
#    and cross-check every key metric in Tables 1-6 against the paper
python scripts/verify_all_paper_tables.py

# 5. (Optional) Run the full repository hygiene & CLI compilation test suite
python scripts/check_repo_hygiene.py
```

---

### Quickstart (B): Full End-to-End GPU Reproduction Across the 5 Public Vineyard Datasets

#### Step B.1 — Install Full GPU Environment

```bash
pip install -r requirements.txt
```

#### Step B.2 — Download the Public Vineyard Datasets

All imagery analyzed in this study originates from five publicly available vineyard datasets:

| Role / Vineyard System | Benchmark Name(s) | Images Used | Official Repository / Permanent DOI | Primary Reference |
|---|---|---:|---|---|
| **Shared Source Domain** (Brazil) | `WGISD` | 300 (`217` train / `25` val / `58` test) | `https://github.com/thsant/wgisd`<br>DOI: `10.1016/j.compag.2020.105247` | Santos et al., *Comput. Electron. Agric.*, 170, 105247 (2020) |
| **System 1** (Greece) | `CERTH` | 2,502 (`10` support + `1,790` pool + `201` buffer + `501` test) | DOI: `10.3390/agronomy13081995` | Blekos et al., *Agronomy*, 13(8), 1995 (2023) |
| **System 2** (Cornell AgriTech, USA) | `CornellImmature` & `CornellClose` (from `ViViD-5K`) | `514` (`CornellImmature`) + `455` (`CornellClose`) | `https://huggingface.co/datasets/XZhi/ViViD-5k`<br>DOI: `10.48550/arXiv.2605.24353` | Tong et al., *arXiv:2605.24353* (2026) |
| **System 3** (Portugal) | `Aguiar` | 1,929 raw $\to$ `595` clean pool (`10` support + `585` unlabeled) + `710` blind test (`624` buffer excluded) | Zenodo DOI: `10.5281/zenodo.5139598`<br>Article DOI: `10.3390/agronomy11091890` | Aguiar et al., *Agronomy*, 11(9), 1890 (2021) |
| **System 4** (China) | `SWJTU` | 2,145 raw $\to$ `80` clean pool (`10` support + `70` unlabeled) + `503` blind test (`1,562` buffer excluded) | Zenodo DOI: `10.5281/zenodo.14630616`<br>Article DOI: `10.3390/s25051546` | Wang, Xiao, & Meng, *Sensors*, 25(5), 1546 (2025) |

Organize the standardized single-class (`0: bunch`) YOLO images and normalized bounding-box `.txt` labels under `<DATA_ROOT>` matching the `rel_path` entries and cryptographic `copy_sha256` digests in `manifests/k10_support_and_pool_splits.json`:

```text
<DATA_ROOT>/
├── WGISD/
│   ├── images/          # 300 images (217 source_train, 25 source_val, 58 source_test)
│   └── labels/          # Single-class YOLO .txt labels (0 cx cy w h)
├── CERTH/
│   ├── images/          # 2,502 images (tight bounding boxes from per-bunch instance masks)
│   └── labels/
├── CornellImmature/
│   ├── images/          # 514 early green-berry images from ViViD-5K
│   └── labels/
├── CornellClose/
│   ├── images/          # 455 close-range pre-harvest images from ViViD-5K
│   └── labels/
├── Aguiar/
│   ├── images/          # 1,305 clean-pool + blind-test images (May 11_05_2021 & June 23_06_2021)
│   └── labels/
└── SWJTU/
    ├── images/          # 583 clean-pool + blind-test overhead-pergola images
    └── labels/
```

#### Step B.3 — Execute Every Experimental Stage via CLI

```bash
# Stage 0: Verify 0/3,771 pairwise SHA256 zero-overlap and disk file integrity
python -m src.evaluate_coco_and_bootstrap \
  --verify-zero-overlap \
  --data-root <DATA_ROOT>

# Stage 1: Train shared WGISD RF-DETR-Base source teacher (24 epochs, patience 7)
#          and adapt across all 21 pre-frozen K=10 splits (12 epochs on 307 co-training
#          rows, terminal 0.993 EMA weights) + cache unlabeled pool predictions at floor 0.01
python -m src.train_rfdetr_teacher \
  --stage all \
  --data-root <DATA_ROOT> \
  --output-dir runs/rfdetr_teacher

# Stage 2: Execute the stream-locked 72-run YOLOv8n distillation matrix
#          (63 five-benchmark runs + 9 CERTH decomposition runs with live TAL telemetry
#          and ep0_b0 / ep10_b0 / ep19_b0 + rolling_batch_sha256 stream verification)
python -m src.run_controlled_operator_matrix \
  --data-root <DATA_ROOT> \
  --source-student-ckpt runs/source_init/wgisd_yolov8n/weights/best.pt \
  --teacher-cache-dir runs/rfdetr_teacher/teacher_pool_caches \
  --output-dir runs/controlled_matrix

# Stage 3: Run the 4-configuration progressive spatial-ignore probe on CERTH Split 1
#          (5 epochs / 660 steps: Hard-Dedup -> Spatial-Ignore -> Guarded-Ignore -> Disjoint-Ignore)
python -m src.run_spatial_ignore_probe \
  --data-root <DATA_ROOT> \
  --source-student-ckpt runs/source_init/wgisd_yolov8n/weights/best.pt \
  --teacher-cache runs/rfdetr_teacher/teacher_pool_caches/Rf_CERTH_s0.json \
  --output-dir runs/spatial_ignore_probe

# Stage 4: Run support-only Depth Anything V2 Small monocular disparity probing
#          strictly across the 197 unique K=10 support images (zero test-set contact)
python -m src.run_monocular_disparity_probe \
  --infer-k10 \
  --data-root <DATA_ROOT> \
  --depth-cache-dir runs/depth_cache

# Stage 5: Audit fused opset=17 361-node ONNX producer-to-consumer DAG edge-hash
#          isomorphism, ORT CPU FP32 numerical parity, and batch=1 inference latency
python -m src.audit_onnx_isomorphism \
  --checkpoint runs/controlled_matrix/checkpoints/certh_s0_kept/routea_hard_dedup050_CERTH_s0_last.pt \
  --ref-checkpoint runs/source_init/wgisd_yolov8n/weights/best.pt \
  --output-json runs/onnx_audit_report.json
```

---

## 4. Repository Structure

```text
.
├── LICENSE                                                # MIT License
├── README.md                                              # Documentation, paper mapping, and Quickstarts A & B
├── requirements.txt                                       # Pinned Python dependencies (pycocotools==2.0.11, etc.)
├── figures/
│   ├── fig1_2d_area_vs_3d_depth_scatter.png               # Paper Figure 1 (SWJTU & Aguiar 2D area vs. 3D z_img)
│   └── fig2_swjtu_aguiar_depth_overlay_panel.png          # Paper Figure 2 (6-row RGB & disparity overlay panel)
├── manifests/
│   ├── k10_support_and_pool_splits.json                   # Pre-registered 21-split IDs, cluster metadata, & SHA256 digests
│   └── pre_blind_method_freeze_certificate.json           # Pre-blind SHA256 freeze certificate & raw audit hashes
├── audit_data/
│   └── blind_dual_rater/
│       ├── blind_audit_rubric_en.md                       # Complete written 5-class dual-rater adjudication rubric
│       ├── blind_ratings_Rater_A.csv                      # Raw Batch-1 ratings (N=100, Rater A)
│       ├── blind_ratings_Rater_B.csv                      # Raw Batch-1 ratings (N=100, Rater B)
│       ├── blind_ratings_batch2_Rater_A.csv               # Raw Batch-2 ratings (N=50, Rater A)
│       ├── blind_ratings_batch2_Rater_B.csv               # Raw Batch-2 ratings (N=50, Rater B)
│       ├── hidden_key_batch1_100.json                     # Sealed Batch-1 box coordinates & stratum origins
│       ├── hidden_key_batch2_50.json                      # Sealed Batch-2 box coordinates & stratum origins
│       ├── n150_box_disparity_cache.json                  # Cached d_core50_med & image quantiles for zero-GPU execution
│       └── expected_n150_blind_audit_summary.json         # Frozen reference summary verified by reproduce_n150_blind_audit.py
├── artifacts/
│   ├── table1_and_unified_cpu_audit.json                  # Frozen Table 1 Lag-1, zero-overlap, & historical L4 audit
│   ├── table2_table3_table6_controlled_matrix.json        # Frozen Tables 2, 3, & 6 metrics, CIs, p_Holm, & TAL telemetry
│   ├── controlled_72runs_stream_ledger.jsonl              # Per-run batch/rolling SHA256 & optimizer step ledger (72 runs)
│   ├── table4_spatial_ignore_1996gt_transitions.json      # Frozen Table 4 5-gate evaluation & 1,996-GT transition matrices
│   └── table5_monocular_disparity_loo_probe.json          # Frozen Table 5 K=10 leave-one-out disparity diagnostics
├── src/
│   ├── __init__.py
│   ├── supervision_operators.py                           # 9 operators, ALDLossV2 telemetry, guard mask, & PyTorch unit tests
│   ├── train_rfdetr_teacher.py                            # Two-stage RF-DETR-Base source init, K=10 adaptation, & pool cache
│   ├── run_controlled_operator_matrix.py                  # Stream-locked 72-run YOLOv8n distillation matrix runner
│   ├── run_spatial_ignore_probe.py                        # 4-arm progressive spatial-ignore probe & 1,996-GT transitions
│   ├── evaluate_coco_and_bootstrap.py                     # pycocotools 2.0.11, OOF Lag-1, MC bootstrap, & Holm-Bonferroni
│   ├── run_monocular_disparity_probe.py                   # Support-only Depth Anything V2 Small LOO probe & figure plotting
│   └── audit_onnx_isomorphism.py                          # Fused 361-node ONNX DAG hash verifier, Top-K guard, & latency
└── scripts/
    ├── reproduce_n150_blind_audit.py                      # Standalone zero-GPU N=150 dual-rater reproduction & Table 5 check
    ├── verify_all_paper_tables.py                         # Master audit verifying Tables 1-6, 72-run parity, & PyTorch tests
    └── check_repo_hygiene.py                              # Release hygiene linter (0 CJK, 0 path leaks, CLI exit 0, <20 MB)
```

---

## 5. Funding Acknowledgment

This work was supported by the **National College Student Innovation and Entrepreneurship Training Program** under **Grant No. 202610354028**.

---

## 6. Citation

If you find this code, experimental protocol, or diagnostic audit methodology useful in your research, please cite:

```bibtex
@article{cross_orchard_grape_supervision_2026,
  title   = {Protocol Scope Mismatch and Supervision Operator Sensitivity in Cross-Orchard Grape Bunch Detection and Counting: A Controlled Mechanism Study},
  author  = {Author One and Author Two and Corresponding Author},
  journal = {Pattern Analysis and Applications},
  year    = {2026},
  note    = {Code and reproducibility artifacts available at https://github.com/JayLi1024/cross-orchard-grape-supervision-audit}
}
```

---

## 7. License

This project is released under the [MIT License](LICENSE). Each of the five public vineyard datasets (`WGISD`, `CERTH`, `ViViD-5K`, `Aguiar`, and `SWJTU`) remains governed by the license terms specified by its original authors and hosting repository.

# Dual-Rater Blind Protocol Audit Rubric ($N = 150$, Support-Pool Only)

This document records the exact written visual adjudication protocol followed independently by **Rater A** (domain researcher) and **Rater B** (independent non-agronomic evaluator following written criteria without discussion) across the two sealed blind batches (`Batch-1`: $N = 100$ boxes across 37 unique $K = 10$ support images; `Batch-2`: $N = 50$ boxes across 31 unique $K = 10$ support images; $45$ unique $K = 10$ support images total across `SWJTU` and `Aguiar`, with **0 test-set images touched**).

---

## 1. Blinding and Isolation Protocol

1. Each rater inspects a self-contained side-by-side visual review card per sample without access to dataset identity (`SWJTU` vs. `Aguiar`), box origin (`GT` vs. unmatched teacher candidate), candidate generator (`Source-Initialized Teacher` vs. `Target-Adapted K=10 Teacher`), confidence score, or monocular disparity value ($z_{\text{img}}$).
2. Sealed stratum keys (`hidden_key_batch1_100.json` and `hidden_key_batch2_50.json`) remain unopened until both raters finalize and export their rating CSV files:
   - `blind_ratings_Rater_A.csv`, `blind_ratings_Rater_B.csv` (`Batch-1`, `sample_001` to `sample_100`)
   - `blind_ratings_batch2_Rater_A.csv`, `blind_ratings_batch2_Rater_B.csv` (`Batch-2`, `supp_001` to `supp_050`)
3. On the 23 support images shared across `Batch-1` and `Batch-2`, all sampled boxes satisfy strict spatial disjointness ($\text{IoU} < 0.25$; maximum observed cross-batch $\text{IoU} = 0.1345$).

---

## 2. Dual-Panel Visual Inspection Layout

Each sample card displays two synchronized RGB views:
- **Left Panel (Full-Frame Context)**: Displays the complete image with the target bounding box highlighted in bright yellow, enabling the rater to judge whether the region lies on the **nearest foreground harvest row/canopy plane** or on a **distant rear row across an inter-row aisle**.
- **Right Panel (Local Zoomed Crop)**: Displays a high-resolution zoomed crop around the yellow bounding box so the rater can verify whether individual grape berries/clusters are physically present and whether the box encloses an independent cluster versus a partial fragment.

---

## 3. Five-Class Taxonomic Definitions (Codes `1` to `5`)

1. **`fg_bunch` — Foreground Independent Grape Bunch (Option 1)**
   - The yellow box encloses a genuine grape cluster;
   - In the full-frame view, the cluster hangs on the nearest foreground harvest row or immediate foreground trellis plane closest to the camera;
   - The bounding box covers the visible main body of that independent cluster.

2. **`rear_bunch` — Rear-Row / Distant-Row Grape Bunch (Option 2)**
   - The yellow box encloses a genuine grape cluster;
   - In the full-frame view, the cluster does **not** belong to the immediate foreground vine row, but hangs on a second or farther trellis row across an inter-row aisle (often visible through canopy gaps or beneath an overhead pergola).

3. **`fragment` — Intra-Bunch Partial Fragment (Option 3)**
   - Grape berries are visible inside the yellow box, but the box captures only a small corner or partial sub-fragment of a much larger exposed grape cluster whose remaining contiguous berries extend prominently outside the box.

4. **`background` — Pure Non-Grape Background Clutter (Option 4)**
   - No grape cluster is present inside the yellow box; the region contains only foliage, shoots, tendrils, trellis wires, posts, soil, ground debris, or specular illumination artifacts.

5. **`ambiguous` — Severely Occluded / Indistinguishable (Option 5)**
   - Even in the zoomed view, human visual inspection cannot reliably determine whether the box contains grape berries (e.g., extreme backlit shadow, severe motion blur, or sub-resolution low signal-to-noise camouflage), or cannot distinguish cluster identity. Raters select `ambiguous` rather than guessing.

---

## 4. Boundary Adjudication Rules

- **Rule 1 (Same-Row Front-to-Back Cluster Occlusion $\rightarrow$ `fg_bunch`)**:
  If a cluster on the foreground row is partially occluded behind another foreground cluster, classify it as `fg_bunch` provided it is visibly a physically distinct cluster and the box covers its visible exposed portion. Select `ambiguous` only if occlusion leaves two or three berries whose independence from the front cluster cannot be established visually.
- **Rule 2 (Naturally Small Foreground Cluster vs. Rear-Row Cluster $\rightarrow$ Judge by Row Geometry, Not Box Area)**:
  A naturally small or sparse cluster growing on the nearest foreground shoot is classified as `fg_bunch`; classify as `rear_bunch` only when full-frame scene geometry shows it hanging on a separate rear row/trellis plane.
- **Rule 3 (Foliage Occlusion or Image-Border Truncation vs. Partial Fragment $\rightarrow$ `fg_bunch` vs. `fragment`)**:
  If leaves, branches, or the image frame border truncate part of a cluster, but the yellow box encloses the entire **currently visible** main body of that cluster, classify it as `fg_bunch` (or `rear_bunch` if on a rear row). Reserve `fragment` strictly for cases where a large contiguous section of the **same** visible cluster remains unboxed right next to the yellow box.
- **Rule 4 (Backlit Canopy Shadow $\rightarrow$ Berry Contours Visible = `fg_bunch`/`rear_bunch`; Pure Black Silhouette = `ambiguous`)**:
  Do not misclassify shaded clusters as `background`: whenever spherical berry cluster contours are discernible upon zooming in, classify as `fg_bunch` or `rear_bunch` according to row plane; select `ambiguous` when deep shadow prevents visual confirmation.

---

## 5. Pre-Specified Multi-Granularity Collapses (Section 5.2 & Table 5)

- **5-Class Exact Agreement**: `fg_bunch`, `rear_bunch`, `fragment`, `background`, `ambiguous`.
- **3-Class Scope Granularity**: `fg_bunch` vs. `rear_bunch` vs. `non_indep_or_bg` (`fragment` $\cup$ `background` $\cup$ `ambiguous`).
- **2-Class True Independent Bunch Granularity**: `true_indep_bunch` (`fg_bunch` $\cup$ `rear_bunch`) vs. `non_bunch_or_ambig` (`fragment` $\cup$ `background` $\cup$ `ambiguous`).

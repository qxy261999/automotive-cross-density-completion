# Cross-Density Completion of Automotive Surface Point Clouds

Official code and summary numerical tables for the manuscript:

> **Cross-density completion of automotive surface point clouds: slot-supervision thresholds, anchored residual decoding, and cardinality-conditioned routing**  
> Sha Li¹, Lijun Xiang², Songting Han³, Jianhao Tong¹, Xiaoyu Qi¹\*  
> ¹ Shanghai Dianji University, Shanghai, China  
> ² Chongqing Polytechnic University of Electronic Technology, Chongqing, China  
> ³ Dalian University of Technology, Dalian, China  
> \* Corresponding author: `24600002150302@st.sdju.edu.cn`

---

## Overview

When input-preserving point-cloud completion models trained at a fixed point count ($n_{\min}$) are deployed across varying input densities, **fixed-slot global decoders** (PointNet, PCN-Lite) and **anchored residual decoders** (compact geometry-aware Transformer) exhibit contrasting failure modes:

- **Slot-supervision threshold ($n_{\min}$)**: Below $n_{\min}$, unsupervised tail output slots in input-preserving fixed-slot decoders receive zero data gradient and contract inward under decoupled weight decay (AdamW), driving sharp interior outlier clusters (native P95 Pred→Mesh error rising to `0.5859` at $n = 256$). Zero-retraining slot slicing (`sup-only 768`) removes the 256-point jump on both PointNet (−44.3%) and PCN-Lite (−33.7%), while mixed 256/512 retraining (`PointNet-Var`, `PCN-Lite-Var`) lowers $n_{\min}$ from 512 to 256 without eliminating the threshold below 256.
- **Anchored residual decoding & FPS anchors**: Seven controlled Transformer variants isolate anchored residual decoding—rather than self- or cross-attention—as the primary low-density stabilizer, extrapolating smoothly to $n = 128$ and cutting native P95 Pred→Mesh error by $>9\times$ relative to fixed-512 PointNet at $n = 256$. Replacing index-spaced anchors with deterministic farthest-point sampling (FPS) lowers Transformer seven-condition mean CD-L1 from `0.0680` to `0.0638` (−6.2%).
- **Validation-selected cardinality routing**: When retraining legacy fixed-density models is infeasible, zero-parameter validation-selected routing between fixed-512 PointNet and index-anchored GeoTransformer achieves a seven-condition mean CD-L1 of `0.0629`, with seven-condition mean rankings preserved across strictly disjoint reference targets ($Q_{\mathrm{disj}}$, $Q_{2048}$), reserved Track A meshes, six fixed orthographic viewpoints, additive coordinate noise ($\sigma \le 0.01$), and retrained near-duplicate-grouped splits.

---

## Key Benchmark Summary (Three-Seed Mean CD-L1)

| Model | View 256 | Sparse 256 | View 512 | Sparse 512 | Patch 10% | Patch 25% | Patch 40% | 7-Cond. Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw Input | 0.0909 | 0.0841 | 0.0841 | 0.0772 | 0.0807 | 0.0996 | 0.1387 | 0.0936 |
| PointNet (512) | 0.1193 | 0.1183 | **0.0590** | **0.0576** | **0.0580** | **0.0589** | **0.0606** | 0.0760 |
| PCN-Lite (512) | 0.1045 | 0.1028 | 0.0605 | 0.0586 | 0.0597 | 0.0611 | 0.0633 | 0.0729 |
| GeoTransformer (idx) | 0.0754 | 0.0708 | 0.0644 | 0.0603 | 0.0632 | 0.0679 | 0.0742 | 0.0680 |
| GeoTransformer (FPS) | 0.0696 | 0.0665 | 0.0605 | 0.0579 | 0.0599 | 0.0639 | 0.0686 | 0.0638 |
| Routed (512, PN+GT) | 0.0754 | 0.0708 | 0.0590 | 0.0576 | 0.0580 | 0.0589 | 0.0606 | 0.0629 |
| PCN-Lite-Var (256/512) | 0.0669 | 0.0658 | 0.0607 | 0.0588 | 0.0597 | 0.0613 | 0.0662 | 0.0628 |
| **PointNet-Var (256/512)** | **0.0636** | **0.0629** | 0.0592 | 0.0578 | 0.0584 | 0.0592 | 0.0612 | **0.0603** |

---

## Repository Structure

```text
.
├── experiments/
│   └── shape_completion/
│       ├── benchmark.py                      # Core PointNet, GeoTransformer, partial-observation & CD-L1 pipeline
│       ├── select_router.py                  # Validation-selected cardinality routing lookup table
│       ├── run_retrain_controls.py           # PointNet-Var, PCN-Lite (512), PCN-Lite-Var training & evaluation
│       ├── run_fast_controls.py              # Equal-cardinality (768), sup-only slicing, sweep, permutation & CPU profiling
│       ├── run_ablation_controls.py          # 7 controlled GeoTransformer ablations (incl. deterministic FPS anchors)
│       ├── run_p0_p1_audits.py               # PCN-Lite sup-only 768, unified CPU latency, paired cluster bootstrap CIs
│       ├── run_disjoint_q_full8_audit.py     # Standalone 8-model strictly disjoint Q_disj / Q_2048 & F(0.02)/F(0.05) audit
│       ├── evaluate_track_a.py               # Reserved Track A directory-isolated evaluation
│       ├── evaluate_fixed_views.py           # Six canonical orthographic viewpoints evaluation (n=256)
│       ├── evaluate_noise_robustness.py      # Additive isotropic Gaussian noise sweep (sigma in [0, 0.01])
│       ├── evaluate_mesh_distance.py         # Native-frame bidirectional Pred->Mesh & Mesh->Pred (Mean / P95)
│       ├── create_group_splits.py            # Near-duplicate graph G_eps (RMS < 0.005) connected-component splits
│       ├── run_group_split_training.py       # Retrained grouped-split audit across seeds 17, 23, 41
│       ├── *.csv / split_*.json              # Summary numerical tables & split manifests (no raw meshes)
│       └── reviewer_controls/                # Control, ablation, disjoint-target, CPU & bootstrap CSVs + metadata JSON
├── figures/
│   ├── generate_all_figures.py               # Reproduces Figs. 2–9 directly from the archived summary CSVs
│   └── generate_fig01_visio.py               # Reproduces Fig. 1 monochrome pipeline schematic
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Environment Setup

Tested on Python 3.12.7, PyTorch 2.6.0, NumPy 1.26.4, Trimesh 5.1.1:

```bash
pip install -r requirements.txt
```

---

## Reproducing Manuscript Figures & Audits

All publication figures (Figs. 1–9) can be regenerated directly from the archived summary CSVs without needing the licensed raw mesh files:

```bash
python figures/generate_fig01_visio.py
python figures/generate_all_figures.py
```

When licensed vehicle meshes (500 primary PLY meshes in `Training_data/Feature` and 50 reserved meshes in `Testset_track_A`) and trained checkpoints are available, full training and audit scripts can be executed directly:

```bash
# Primary benchmark & validation routing
python experiments/shape_completion/benchmark.py
python experiments/shape_completion/select_router.py

# Variable-cardinality retraining, slot slicing, density sweep & ablations
python experiments/shape_completion/run_retrain_controls.py
python experiments/shape_completion/run_fast_controls.py
python experiments/shape_completion/run_ablation_controls.py

# Strictly disjoint reference-target 8-model audit (CD-L1, F(0.02), F(0.05))
python experiments/shape_completion/run_disjoint_q_full8_audit.py
```

---

## Data Availability & Licensing

Raw parametric automotive PLY mesh geometries (`Training_data/Feature` and `Testset_track_A`) and binary model weights are subject to source dataset licensing restrictions and are **not** redistributed in this repository. All source code, split definitions, and summary numerical tables supporting the tables and figures in the manuscript are provided here under the MIT License.

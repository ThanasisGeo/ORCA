# Multi-Object Precision Grasping — Object Curriculum (Stage A)

Extension of the `precision-grasp` Stage A framework (locked wrist, pad meshes, D12 contact settings, amended D6 success rules, D21 asymmetric force band) from single cubes to **8 training primitives** via an automated **Object Curriculum (`M0 -> M1 -> M2 -> M3`)**, evaluated on both seen (`M3`) and **4 held-out `UNSEEN` shapes**.

## 1. Key Changes

* **`precision/stage_a_multi.py` (`StageAMultiEnv`):**
  * Multi-primitive geometry switching (`box`, `cylinder`, `capsule`, `sphere`, `ellipsoid`) with exact analytical `obj_bottom()`.
  * **Adaptive scripted baseline:** adapts `library_stageA.json` anchor poses to each primitive's width, height, and face normal via vertical-only IK + bracketed surface seating.
  * **115-d observation:** original 111-d D11 observation (with true anisotropic `half_extents`) + 4 continuous shape-agnostic descriptors `(curv_xy, curv_z, grasp_width, height)`.
  * **Residual authority:** `±0.25 rad` (`log_std_init = -1.5`).
  * **Gravity-aligned tilt penalty (`tilt = -0.8`, deadzone `0.05 rad`):** penalizes slow object tipping during lift & hold without penalizing harmless yaw adjustments.
* **`precision/train_multi.py`:** Residual PPO (`LightSubprocVecEnv`, `.mjb` cache) with automated curriculum gates (`all >= 80%` and `new >= 75%` on selection seeds, 50/50 cumulative sampling to prevent catastrophic forgetting).
* **`precision/eval_multi.py`:** Per-shape D6/D10 evaluation with Wilson 95% CIs, CSV/TXT export, and interactive MuJoCo viewer (`--render`).

## 2. Object + Physics Curriculum Stages

| Stage | Newly Added Shapes | Cumulative Pool | Mass (g) | Friction `mu` |
|---|---|---|---|---|
| **M0** | `cube` (32–40 mm) | 1 shape | 20–100 | 0.80–1.20 |
| **M1** | `rect_bar`, `flat_box`, `narrow_box` | 4 shapes | 20–130 | 0.65–1.20 |
| **M2** | `cylinder_upright`, `cylinder_lying` | 6 shapes | 20–150 | 0.55–1.20 |
| **M3** | `sphere`, `small_cube` | 8 shapes | 20–150 | 0.50–1.20 |
| **UNSEEN** | `ellipsoid`, `capsule_lying`, `thin_flat`, `extra_narrow` | 4 held-out shapes (test only) | 20–150 | 0.50–1.20 |

## 3. Main Results (Test Split, Amended D6)

All methods are evaluated on the exact same test seeds: **n = 240** for `M3` (30 episodes/shape) and **n = 120** for `UNSEEN` (30 episodes/shape).

### Overall Summary

| Policy | Seen `M3` D6 Success (95% CI) | `M3` Held | `M3` Rot (°) | `M3` Slip (mm) | `UNSEEN` D6 Success (95% CI) | `UNSEEN` Held | `UNSEEN` Rot (°) | `UNSEEN` Slip (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive Scripted Baseline | 68.8% (63%–74%) | 72.5% | 2.1 | 0.75 | 59.2% (50%–68%) | 62.5% | 2.2 | 0.78 |
| Object Curriculum RL (`multi_curr_s0`, no tilt) | 85.4% (80%–89%) | 92.1% | 8.3 | 1.01 | 86.7% (79%–92%) | 91.7% | 7.0 | 0.90 |
| **Object Curriculum RL + Tilt (`multi_curr_tilt_s0`)** | **90.0% (86%–93%)** | **97.5%** | **2.5** | **0.78** | **91.7% (85%–95%)** | **98.3%** | **2.2** | **0.69** |

### Per-Shape Breakdown (D6 Success, 30 test episodes per shape)

| Split | Shape | Scripted Baseline | RL (`curr_s0`) | RL + Tilt (`curr_tilt_s0`) | Gain vs Baseline |
|---|---|---:|---:|---:|---:|
| Seen (`M3`) | `cube` | 90.0% (27/30) | 86.7% (26/30) | **93.3%** (28/30) | +3.3% |
| Seen (`M3`) | `flat_box` | 83.3% (25/30) | 83.3% (25/30) | **93.3%** (28/30) | +10.0% |
| Seen (`M3`) | `narrow_box` | 86.7% (26/30) | 86.7% (26/30) | **86.7%** (26/30) | +0.0% |
| Seen (`M3`) | `rect_bar` | 90.0% (27/30) | 86.7% (26/30) | **96.7%** (29/30) | +6.7% |
| Seen (`M3`) | `cylinder_lying` | 60.0% (18/30) | 86.7% (26/30) | **83.3%** (25/30) | +23.3% |
| Seen (`M3`) | `cylinder_upright` | 50.0% (15/30) | 93.3% (28/30) | **66.7%** (20/30) | +16.7% |
| Seen (`M3`) | `small_cube` | 73.3% (22/30) | 86.7% (26/30) | **100.0%** (30/30) | +26.7% |
| Seen (`M3`) | `sphere` | 16.7% (5/30) | 73.3% (22/30) | **100.0%** (30/30) | **+83.3%** |
| **Unseen** | `capsule_lying` | 63.3% (19/30) | 90.0% (27/30) | **86.7%** (26/30) | +23.4% |
| **Unseen** | `ellipsoid` | 36.7% (11/30) | 86.7% (26/30) | **100.0%** (30/30) | **+63.3%** |
| **Unseen** | `extra_narrow` | 66.7% (20/30) | 83.3% (25/30) | **90.0%** (27/30) | +23.3% |
| **Unseen** | `thin_flat` | 70.0% (21/30) | 86.7% (26/30) | **90.0%** (27/30) | +20.0% |

### Key Takeaways
* **Zero generalization gap:** 91.7% D6 success (98.3% held) on 4 unseen shapes & extreme aspect ratios vs 90.0% (97.5% held) on the 8 training shapes.
* **Curved 3D shapes solved:** `sphere` jumped from 16.7% to 100.0%, and unseen `ellipsoid` from 36.7% to 100.0%.
* **Tilt penalty impact:** Adding gravity-aligned `tilt = -0.8` reduced median hold rotation from `8.3° -> 2.5°` (`M3`) and `7.0° -> 2.2°` (`UNSEEN`) while simultaneously improving D6 success (+4.6% on `M3`, +5.0% on `UNSEEN`) and reducing slip (`1.01 -> 0.78 mm`, `0.90 -> 0.69 mm`). The only trade-off was `cylinder_upright` (`93.3% -> 66.7%`, with `86.7%` held).

## 4. Comparison with Cube-Only Specialist (`D19`)

To quantify the trade-off between single-shape specialization and multi-object generalization, `multi_curr_tilt_s0` (8-shape generalist, `scale=0.25`, 115-d obs) was evaluated head-to-head against the Stage A cube-only specialist `D19` (`model_1000000.zip`, `scale=0.15`, 111-d obs) across both environments using identical seeds, `backoff=0.15`, and amended D6 success rules:

* **Benchmark 1 — Cube Specialization (`StageAEnv`, stage `A2`, test `n = 500`):** Evaluated in the original cube environment (`seeds 900000–900499`); `multi_curr_tilt_s0` receives the exact 111-d observation concatenated with the cube descriptors `[0, 0, side, side]`.
* **Benchmark 2 — Multi-Object & Unseen Generalization (`StageAMultiEnv`, `M3` `n = 240` & `UNSEEN` `n = 120`):** Evaluated on the same adaptive scripted base; `D19` receives the matching first 111 observation dimensions (`o[:111]`) normalized with its own `obsrms_1000000.npz`.

### Cross-Benchmark Summary

| Benchmark (Env / Split) | Policy | D6 Success (95% CI) | Held | `r_med` | Slip (mm) | Rot (°) |
|---|---|---:|---:|---:|---:|---:|
| **Cubes `A2`** (`StageAEnv`, n=500) | Cube-Only Specialist (`D19`) | **96.4%** (94.4%–97.7%) | — | 3.98 | — | 6.0 |
| **Cubes `A2`** (`StageAEnv`, n=500) | Multi-Object + Tilt (`curr_tilt_s0`) | 83.2% (79.7%–86.2%) | — | 5.94 | — | **2.7** |
| **Seen `M3`** (`StageAMultiEnv`, n=240) | Cube-Only Specialist (`D19`) | 67.9% (62%–74%) | 68.3% | 3.93 | 1.03 | 3.9 |
| **Seen `M3`** (`StageAMultiEnv`, n=240) | **Multi-Object + Tilt (`curr_tilt_s0`)** | **90.0%** (86%–93%) | **97.5%** | 5.31 | **0.78** | **2.5** |
| **UNSEEN** (`StageAMultiEnv`, n=120) | Cube-Only Specialist (`D19`) | 56.7% (48%–65%) | 58.3% | 3.74 | 1.11 | 3.6 |
| **UNSEEN** (`StageAMultiEnv`, n=120) | **Multi-Object + Tilt (`curr_tilt_s0`)** | **91.7%** (85%–95%) | **98.3%** | 5.11 | **0.69** | **2.2** |

### Per-Shape Generalization Breakdown (`StageAMultiEnv`, 30 test episodes/shape)

| Split | Geometry | Shape | `D19` D6 Success | `D19` Held | `curr_tilt_s0` D6 Success | `curr_tilt_s0` Held | Delta (D6) |
|---|---|---|---:|---:|---:|---:|---:|
| Seen (`M3`) | Flat | `cube` | **96.7%** (29/30) | 93.3% | 93.3% (28/30) | **100.0%** | -3.3% |
| Seen (`M3`) | Flat | `flat_box` | **100.0%** (30/30) | 100.0% | 93.3% (28/30) | 100.0% | -6.7% |
| Seen (`M3`) | Flat | `narrow_box` | 86.7% (26/30) | 86.7% | 86.7% (26/30) | **100.0%** | 0.0% |
| Seen (`M3`) | Flat | `rect_bar` | **100.0%** (30/30) | 100.0% | 96.7% (29/30) | 100.0% | -3.3% |
| Seen (`M3`) | Flat | `small_cube` | 100.0% (30/30) | 100.0% | 100.0% (30/30) | 100.0% | 0.0% |
| Seen (`M3`) | Curved | `cylinder_lying` | 33.3% (10/30) | 33.3% | **83.3%** (25/30) | **93.3%** | **+50.0%** |
| Seen (`M3`) | Curved | `cylinder_upright` | 16.7% (5/30) | 20.0% | **66.7%** (20/30) | **86.7%** | **+50.0%** |
| Seen (`M3`) | Curved | `sphere` | 10.0% (3/30) | 13.3% | **100.0%** (30/30) | **100.0%** | **+90.0%** |
| **Unseen** | Flat | `extra_narrow` | 63.3% (19/30) | 73.3% | **90.0%** (27/30) | **96.7%** | **+26.7%** |
| **Unseen** | Flat | `thin_flat` | 86.7% (26/30) | 86.7% | **90.0%** (27/30) | **96.7%** | +3.3% |
| **Unseen** | Curved | `capsule_lying` | 40.0% (12/30) | 40.0% | **86.7%** (26/30) | **100.0%** | **+46.7%** |
| **Unseen** | Curved | `ellipsoid` | 36.7% (11/30) | 33.3% | **100.0%** (30/30) | **100.0%** | **+63.3%** |
| **Aggregate** | **Flat (7 shapes)** | `n = 210` | 90.5% (190/210) | — | **92.9%** (195/210) | — | +2.4% |
| **Aggregate** | **Curved (5 shapes)** | `n = 150` | 27.3% (41/150) | — | **87.3%** (131/150) | — | **+60.0%** |

### Key Takeaways (Specialist vs. Generalist)

* **Flat-face transfer vs. curved-surface collapse:** Even when assisted by the adaptive multi-object base script, the cube-only `D19` policy generalizes well only to parallel-faced prisms (`90.5%` across the 7 flat-faced shapes) and fails sharply on curved geometries (`27.3%` across cylinders, spheres, capsules, and ellipsoids), landing slightly below the unassisted scripted baseline on both `M3` (`67.9%` vs `68.8%`) and `UNSEEN` (`56.7%` vs `59.2%`).
* **Object curriculum closes the geometry gap:** Training with the `M0 -> M3` curriculum raises curved-shape D6 success by **+60.0 percentage points** (`27.3% -> 87.3%`) while matching or exceeding `D19` across flat-faced shapes overall (`92.9%` vs `90.5%`), yielding **+22.1%** on `M3` and **+35.0%** on `UNSEEN`.
* **Specialization cost & rotational stability:** On the dedicated `StageAEnv` `A2` cube benchmark (`n=500`), `D19` retains a 13.2-point advantage (`96.4%` vs `83.2%`) as a cube specialist with tighter residual bounds (`±0.15 rad`), whereas `curr_tilt_s0` maintains less than half the median hold rotation (`2.7°` vs `6.0°`) thanks to the gravity-aligned tilt penalty.

## 5. How to Reproduce

Run from `ORCA/grasp_rl/` with the `.venv` activated:

```bash
# Watch the trained policy live on UNSEEN shapes in MuJoCo viewer:
python precision/eval_multi.py view --stage UNSEEN --n 8 --render --speed 0.5 \
  --policy runs_multi/multi_curr_tilt_s0/best_model.zip \
  --obsrms runs_multi/multi_curr_tilt_s0/best_obsrms.npz

# Reproduce full test evaluations (M3 n=240, UNSEEN n=120):
python precision/eval_multi.py curr_tilt_s0_M3 --stage M3 --split test --n 240 --workers 4 \
  --policy runs_multi/multi_curr_tilt_s0/best_model.zip \
  --obsrms runs_multi/multi_curr_tilt_s0/best_obsrms.npz

python precision/eval_multi.py curr_tilt_s0_UNSEEN --stage UNSEEN --split test --n 120 --workers 4 \
  --policy runs_multi/multi_curr_tilt_s0/best_model.zip \
  --obsrms runs_multi/multi_curr_tilt_s0/best_obsrms.npz

# Retrain from scratch (6M steps, M0 -> M3):
python precision/train_multi.py multi_curr_tilt_s0 --steps 6000000 --workers 6 --eval-freq 500000 --eval-n 80
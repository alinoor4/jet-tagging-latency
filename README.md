# jet-tagging-latency

**How small can a particle-jet classifier get before it loses accuracy, hurts specific jet types, or becomes overconfident?**

MIT License · OpenML 42468 (830,000 jets) · PyTorch + CERN PQuantML 0.1.0 · 5 seeds (42–46)

A reproducible compression, per-jet-type degradation, and probability-calibration study on the **830,000 simulated LHC jets** from [OpenML 42468 (`hls4ml_lhc_jets_hlf`)](https://api.openml.org/d/42468) — 16 high-level substructure observables across 5 jet classes (`g` gluon, `q` quark, `t` top, `w` W boson, `z` Z boson). Across 15 models and 5 random seeds, shrinking the reference `16-64-32-32-5` MLP down to **`16-8-8 QAT 8b` (`0.51 KiB`, 33.4× smaller)** costs only **0.96 percentage points** of accuracy (`76.94% → 75.97%`), while aggressive compression (`4-bit QAT` and `90% pruning`) hits **gluon (`g`) and W-boson (`w`)** recall hardest, slashes **top (`t`) and Z-boson (`z`)** background rejection at 50% signal efficiency by **42–59%**, and destabilizes 15-bin calibration error (**3–3.5×** higher ECE).

---

## Key Answers

1. **How small can it get within 1.0 percentage point of the best?**
   - **Best model overall and among neural networks:** `64-32-32 FP32` (`4,389` parameters, `17.14 KiB`), mean test accuracy **76.94%** (5-seed range: `76.90–76.98%`).
   - **Smallest model within 1.0 pp of the best (by 5-seed mean):** **`16-8-8 QAT 8b` (PQuantML)** — `525` parameters at **0.51 KiB (525 bytes)**, **33.4× smaller** than `64-32-32 FP32`, achieving **75.97%** (`75.77–76.16%`, **−0.96 pp** vs. best).
   - *Strict worst-seed note:* If you require **every single seed** (not just the mean) to remain within 1.0 pp (`≥ 75.94%`), the winner is **`32-16-16 QAT 8b`** (`1,429` params, **1.40 KiB**, **12.3× smaller**, **76.56%** [`76.53–76.62%`], **−0.37 pp**).

2. **Which jet types suffer first?**
   - **By recall / accuracy loss (mean across all 12 compressed NNs):** **gluon (`g`)** drops the most (**−0.97 pp** mean, worst **−3.35 pp** at 90% pruning), virtually tied with **W boson (`w`)** (**−0.96 pp** mean, worst **−3.11 pp** at 4-bit QAT).
   - **By background rejection at 50% signal efficiency (1 / FPR):** **top (`t`)** suffers the largest mean relative loss (**−18.0%**, worst **−42.2%** at 90% pruning: `298.7 → 172.6`), nearly tied with **Z boson (`z`)** (**−17.8%** mean, worst **−59.3%** at 4-bit QAT: **`773.0 → 314.8`**) and **W boson (`w`)** (**−14.9%** mean, worst **−51.0%** at 4-bit QAT: `262.9 → 128.8`). **Quark (`q`)** drops least in relative rejection (−5.4% mean) because it starts lowest (`20.3×`).
   - **Hidden PTQ failure mode:** `64-32-32 ONNX INT8 PTQ` loses only **−0.46 pp** overall, yet silently shifts its decision boundary **`+1.77 pp` into gluon (`g`)** at the cost of **`−2.19 pp` on quark (`q`)**, driving gluon classwise 15-bin ECE up **4.8×** (`0.23% → 1.11%`).

3. **Do small models become overconfident?**
   - **Not simply from being small — *extreme* compression destabilizes calibration.**
   - Moderate shrinking (`32-16-16 FP32`, `16-8-8 FP32`, `Pruned 50/75%`, `QAT 8b`, `16-8-8 QAT 8b`) keeps 15-bin top-label ECE low (`0.31–0.54%` vs. `0.29%` reference) and mean signed gap (`mean confidence − accuracy`) near zero (`−0.07` to `+0.25 pp`).
   - **4-bit QAT** (`64-32-32 QAT 4b`, `2.14 KiB`) pushes ECE to **1.03%** [`0.45–1.50%`] (**3.5× worse**) and swings the signed gap wildly across seeds from **`−1.15 pp` to `+1.50 pp`** (mean **`+0.38 pp`**, highest mean overconfidence among all NNs).
   - **90% pruning** (`2.18 KiB`) pushes ECE to **0.83%** [`0.48–1.32%`] (**2.8× worse**), shifting slightly *underconfident* on average (**−0.26 pp** [`−0.45, −0.07`]).
   - **Logistic regression** (`0.33 KiB`) is severely miscalibrated (**8.53%** ECE) and **underconfident** (**−7.18 pp**), failing primarily on `w` (`6.86%`) and `z` (`8.72%`) classwise ECE.

---

## Results Summary (All 15 Models, 5 Seeds: 42–46)

Effective payload size counts nonzero weights + biases at their quantized bit-widths (`1 KiB = 1,024 bytes`). For `HistGradientBoosting`, effective size reports the mean uncompressed `joblib` tree-bundle size on disk.

| Model | Family | Params (Sparsity) | Eff. Size (KiB) | Ratio vs. Ref | Accuracy (%) mean [min–max] | Δ vs. Ref (pp) | 15-bin ECE (%) mean [min–max] | Signed Gap (pp) mean [min–max] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LogReg *(1 seed, det.)* | Baseline | 85 (0.0%) | 0.332 | 51.6× | 68.80 [68.80–68.80] | −8.13 | 8.53 [8.53–8.53] | −7.18 [−7.18, −7.18] |
| **16-8-8 QAT 8b ★** | Compact QAT | 525 (0.0%) | **0.513** | **33.4×** | **75.97** [75.77–76.16] | **−0.96** | 0.51 [0.27–0.82] | +0.19 [−0.02, +0.61] |
| 32-16-16 QAT 6b | Compact QAT | 1,429 (0.0%) | 1.047 | 16.4× | 76.00 [75.91–76.05] | −0.94 | 0.54 [0.27–0.78] | +0.25 [+0.00, +0.53] |
| 32-16-16 QAT 8b | Compact QAT | 1,429 (0.0%) | 1.396 | 12.3× | 76.56 [76.53–76.62] | −0.37 | 0.43 [0.36–0.50] | +0.18 [+0.11, +0.25] |
| 16-8-8 FP32 | Small MLP | 525 (0.0%) | 2.051 | 8.4× | 76.06 [75.77–76.23] | −0.87 | 0.40 [0.31–0.49] | −0.07 [−0.16, +0.08] |
| 64-32-32 QAT 4b | QAT (PQuantML) | 4,389 (0.0%) | 2.143 | 8.0× | 74.63 [74.42–74.78] | −2.31 | 1.03 [0.45–1.50] | +0.38 [−1.15, +1.50] |
| 64-32-32 Pruned 90% | Pruned (FP32) | 4,389 (90.0%) | 2.184 | 7.9× | 75.08 [74.92–75.35] | −1.85 | 0.83 [0.48–1.32] | −0.26 [−0.45, −0.07] |
| 64-32-32 QAT 6b | QAT (PQuantML) | 4,389 (0.0%) | 3.215 | 5.3× | 76.42 [76.15–76.63] | −0.52 | 0.61 [0.43–0.96] | −0.01 [−0.95, +0.60] |
| 64-32-32 QAT 8b | QAT (PQuantML) | 4,389 (0.0%) | 4.286 | 4.0× | 76.89 [76.85–76.98] | −0.04 | 0.31 [0.25–0.35] | +0.07 [−0.05, +0.24] |
| 64-32-32 INT8 PTQ | ONNX PTQ | 4,389 (0.0%) | 4.676 | 3.7× | 76.47 [76.39–76.57] | −0.46 | 0.47 [0.25–0.78] | +0.32 [+0.01, +0.78] |
| 64-32-32 Pruned 75% | Pruned (FP32) | 4,389 (75.0%) | 4.676 | 3.7× | 76.56 [76.49–76.64] | −0.38 | 0.37 [0.34–0.43] | −0.03 [−0.13, +0.07] |
| 32-16-16 FP32 | Small MLP | 1,429 (0.0%) | 5.582 | 3.1× | 76.63 [76.57–76.70] | −0.31 | 0.36 [0.29–0.45] | +0.06 [−0.02, +0.11] |
| 64-32-32 Pruned 50% | Pruned (FP32) | 4,389 (50.0%) | 8.832 | 1.9× | 76.89 [76.84–76.99] | −0.05 | 0.33 [0.31–0.37] | +0.16 [+0.12, +0.20] |
| **64-32-32 FP32 (Ref)** | Reference MLP | 4,389 (0.0%) | 17.145 | 1.0× | **76.94** [76.90–76.98] | +0.00 | 0.29 [0.24–0.36] | +0.14 [+0.08, +0.18] |
| HistGradientBoosting | Baseline | 54,168 nodes | 3,162.70 | 184× larger | 76.39 [76.36–76.42] | −0.54 | 0.39 [0.32–0.47] | −0.12 [−0.21, −0.04] |

*★ Smallest model within 1.0 pp of the best by 5-seed mean. Note: structured shrinking beats unstructured pruning and ultra-low-bit quantization at the same byte budget — `16-8-8 FP32` (`2.05 KiB`, `76.06%`) outperforms both `64-32-32 Pruned 90%` (`2.18 KiB`, `75.08%`) and `64-32-32 QAT 4b` (`2.14 KiB`, `74.63%`) by **+0.98 pp** and **+1.43 pp** respectively, with far lower calibration error.*

---

## Charts

### Chart 1: Accuracy vs. Effective Model Size (with 5-seed ranges)
![Chart 1: Accuracy vs Model Size](results/chart1_accuracy_vs_size.png)

### Chart 2: Per-Jet-Type Accuracy Loss & Background Rejection @ 50% Signal Efficiency
![Chart 2: Per-Jet-Type Loss and Background Rejection](results/chart2_loss_by_jet_type.png)

### Chart 3: Overall Calibration Error, Signed Overconfidence Gap & Classwise ECE
![Chart 3: Calibration and Overconfidence](results/chart3_calibration_overconfidence.png)

---

## Per-Jet-Type Degradation & Background Rejection

Background rejection is `1 / FPR` evaluated at **50% one-vs-rest signal efficiency** (`TPR = 0.50`) on the 124,500-jet test set.

### Summary Across All 12 Compressed Neural Networks

| Jet Type | Ref Recall (%) | Mean Δ Recall (pp) | Worst Δ Recall (pp) | Ref Bg Rej @ 50% | Mean Δ Bg Rej (%) | Worst Δ Bg Rej (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Gluon (`g`)** | 76.89% | **−0.97** | **−3.35** *(Pruned 90%)* | 59.2 [58.7–60.1] | −9.6% | −28.1% *(QAT 4b)* |
| **Quark (`q`)** | 73.15% | −0.57 | −2.26 *(Pruned 90%)* | 20.3 [20.1–20.5] | −5.4% | −15.5% *(Pruned 90%)* |
| **Top (`t`)** | 84.27% | −0.71 | −2.52 *(QAT 4b)* | 298.7 [293.9–304.7] | **−18.0%** | −42.2% *(Pruned 90%)* |
| **W boson (`w`)** | 76.77% | −0.96 | −3.11 *(QAT 4b)* | 262.9 [259.6–271.7] | −14.9% | −51.0% *(QAT 4b)* |
| **Z boson (`z`)** | 73.43% | −0.55 | −2.11 *(QAT 4b)* | 773.0 [736.8–795.8] | −17.8% | **−59.3%** *(QAT 4b)* |

### Selected Models: Background Rejection @ 50% Signal Efficiency (mean [min–max])

| Model | `g` | `q` | `t` | `w` | `z` |
|---|---:|---:|---:|---:|---:|
| 64-32-32 FP32 | 59.2 [58.7–60.1] | 20.3 [20.1–20.5] | 298.7 [293.9–304.7] | 262.9 [259.6–271.7] | 773.0 [736.8–795.8] |
| 64-32-32 QAT 8b | 59.3 [58.7–59.8] | 20.3 [20.1–20.5] | 296.3 [287.9–310.4] | 258.0 [255.6–259.6] | 768.0 [747.9–802.2] |
| 64-32-32 INT8 PTQ | 55.0 [54.5–55.7] | 19.8 [19.6–19.9] | 295.3 [284.6–302.8] | 222.3 [212.5–228.6] | 673.4 [633.6–715.6] |
| 64-32-32 Pruned 75% | 56.7 [56.3–57.8] | 19.5 [19.1–19.8] | 273.0 [262.1–283.0] | 237.7 [224.5–244.9] | 699.8 [676.7–715.6] |
| 64-32-32 Pruned 90% | 43.0 [38.7–45.4] | 17.2 [16.1–17.8] | 172.6 [146.7–205.2] | 211.5 [198.1–224.0] | 556.9 [473.7–610.2] |
| 64-32-32 QAT 4b | 42.6 [41.0–43.5] | 17.7 [17.6–17.8] | 183.8 [178.0–189.2] | 128.8 [102.1–136.0] | 314.8 [297.8–327.2] |
| 32-16-16 QAT 8b | 56.9 [56.1–57.7] | 19.8 [19.6–19.9] | 263.8 [247.1–278.2] | 240.1 [229.6–256.9] | 702.6 [654.4–771.1] |
| 16-8-8 QAT 8b ★ | 51.6 [50.2–53.4] | 18.6 [18.2–18.8] | 196.4 [174.9–216.4] | 227.2 [219.0–234.0] | 607.8 [588.6–629.6] |
| HistGradientBoosting | 56.0 [55.5–56.9] | 19.7 [19.6–19.9] | 264.6 [258.0–269.9] | 249.0 [245.5–251.7] | 676.7 [641.7–715.6] |
| LogReg | 39.9 | 13.9 | 103.4 | 17.1 | 55.0 |

**Physics interpretation:** Multi-prong heavy-particle jets (`t`, `w`, `z`) rely on sharp, nonlinear boundaries in jet mass (`mass_mmdt`) and energy correlation ratios (`c2`, `d2`, `n2`). Coarse 4-bit quantization and 90% pruning blur those tight high-purity tails, slashing background rejection by **42–59%** — which directly translates into a **2× higher fake trigger rate** at fixed 50% signal efficiency even when overall accuracy looks only 1.9–2.3 pp lower.

---

## Calibration & Overconfidence (15 Equal-Width Bins)

Every model reports:
- **Overall 15-bin top-label ECE** and **signed overconfidence gap** (`mean_max_confidence − accuracy`; positive = overconfident, negative = underconfident).
- **Per-jet-type one-vs-rest classwise 15-bin ECE** (comparing `P(y=c|x)` against `1[y=c]` across all 124,500 test jets).

On true-class subsets (`mean_max_conf − recall`), **every neural network** displays a consistent structural asymmetry regardless of size: heavy bosons `w` (`+3.4%` to `+5.2%`) and `z` (`+9.7%` to `+10.8%`) stay overconfident when misclassified (usually into the neighboring boson peak), while `q` (`−8.2%` to `−11.4%`) and `g` (`−3.4%` to `−5.0%`) sit near the ambiguous QCD boundary and are underconfident. Notice `64-32-32 QAT 4b` inflates classwise ECE uniformly across all 5 jet types (`0.85–1.33%`, **4–5×** FP32 baseline `0.21–0.31%`).

### 15-Bin Classwise Calibration Error (%) by Jet Type (5-Seed Mean)

| Model | Overall ECE (%) | Signed Gap (pp) | `g` (%) | `q` (%) | `t` (%) | `w` (%) | `z` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogReg *(1 seed, det.)* | 8.53 | −7.18 | 0.86 | 0.63 | 1.27 | 6.86 | 8.72 |
| 16-8-8 QAT 8b ★ | 0.51 | +0.19 | 0.39 | 0.50 | 0.34 | 0.53 | 0.45 |
| 32-16-16 QAT 6b | 0.54 | +0.25 | 0.32 | 0.54 | 0.54 | 0.59 | 0.32 |
| 32-16-16 QAT 8b | 0.43 | +0.18 | 0.33 | 0.34 | 0.29 | 0.28 | 0.35 |
| 16-8-8 FP32 | 0.40 | −0.07 | 0.31 | 0.45 | 0.31 | 0.39 | 0.29 |
| 64-32-32 QAT 4b | 1.03 | +0.38 | 0.95 | 1.33 | 1.01 | 0.85 | 0.97 |
| 64-32-32 Pruned 90% | 0.83 | −0.26 | 0.48 | 0.73 | 0.47 | 0.54 | 0.45 |
| 64-32-32 QAT 6b | 0.61 | −0.01 | 0.39 | 0.62 | 0.34 | 0.43 | 0.48 |
| 64-32-32 QAT 8b | 0.31 | +0.07 | 0.30 | 0.34 | 0.22 | 0.24 | 0.25 |
| 64-32-32 INT8 PTQ | 0.47 | +0.32 | 1.11 | 0.61 | 0.34 | 0.48 | 0.47 |
| 64-32-32 Pruned 75% | 0.37 | −0.03 | 0.24 | 0.35 | 0.23 | 0.24 | 0.21 |
| 32-16-16 FP32 | 0.36 | +0.06 | 0.18 | 0.32 | 0.25 | 0.26 | 0.17 |
| 64-32-32 Pruned 50% | 0.33 | +0.16 | 0.25 | 0.31 | 0.21 | 0.23 | 0.24 |
| 64-32-32 FP32 (Ref) | 0.29 | +0.14 | 0.23 | 0.31 | 0.22 | 0.22 | 0.21 |
| HistGradientBoosting | 0.39 | −0.12 | 0.41 | 0.31 | 0.27 | 0.34 | 0.35 |

---

## Single-Thread CPU Timing (Stand-In for FPGA Hardware)

Measured with **ONNX Runtime 1.32.0** (`CPUExecutionProvider`, `intra_op_num_threads=1`, `inter_op_num_threads=1`, `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, `OMP_NUM_THREADS=1`) on an idle **`AMD Ryzen 5 7430U with Radeon Graphics`**. Static INT8 quantization used `onnxruntime.quantization.quantize_static` (`QOperator`, `QUInt8` activations, `QInt8` weights, calibrated on 2,048 stratified **training** jets; `QDQ` and `QOperator` matched identically at `76.48%` on seed 42).

| ONNX Model (seed 42) | Disk Size (KiB) | Single Jet p50 (µs) | Single Jet p95 (µs) | Batch-1024 p50 (ms) | Batch-1024 p95 (ms) | Amortized (µs/jet) | Throughput (jets/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `64-32-32 FP32` | 18.23 | 21.30 | 50.30 | 0.3309 | 0.4708 | 0.323 | 3.10M |
| `64-32-32 INT8 PTQ` | 7.86 | **27.10** *(1.27× slower)* | 61.30 | **0.2462** *(1.34× faster)* | 0.4699 | 0.240 | 4.16M |
| `32-16-16 FP32` | 6.66 | 19.50 | 37.30 | 0.1276 *(2.59× faster)* | 0.2010 | 0.125 | 8.03M |
| `16-8-8 FP32` | 3.13 | 18.80 | 30.90 | 0.0789 *(4.19× faster)* | 0.1226 | 0.077 | 12.97M |

*(Protocol: 500 warm-up + 10,000 timed single-jet calls; 50 warm-up + 1,000 timed batch-1024 calls.)*

> **Important caveats:**
> - **Single-jet timing mostly measures library dispatch overhead.** For a 4,389-parameter MLP, calling ONNX Runtime once per jet spends almost the entire ~20 µs in Python/C++ dispatch and quantize/dequantize wrappers — so INT8 appears **27% slower** on batch=1 even though it is **34% faster** on batch=1024 and **2.3× smaller** on disk (`4.0×` smaller in payload). Use **effective model size** and **batch-1024 time** as the main measures.
> - **CPU time is a stand-in, not real LHC trigger latency.** Production LHC Level-1 trigger networks run on FPGAs (e.g., Xilinx Virtex UltraScale+ VU13P via `hls4ml` / `da4ml`) at ~36–105 ns latency and initiation interval 1–2 cycles (`arXiv:2603.26595`), where bit-width reductions directly cut DSPs, LUTs, and flip-flops rather than Python dispatch time.

---

## Method & Implementation Notes

- **Data & splits (`src/data.py`):** Fetched via `fetch_openml(data_id=42468, as_frame=True, parser="auto")`, verified byte-exact (`252,046,372` bytes, MD5 `b0cade1d843feb6199c746918453c378`), cached as `data/jets.parquet` (`59.45 MB`). Stratified 70/15/15 split (`581,000 / 124,500 / 124,500`, seed `42`), exact row numbers saved to `results/split_indices.npz`. `StandardScaler` fit strictly on training rows only. Note: in OpenML 42468, `d2_b1_mmdt` and `d2_a1_b1_mmdt` share identical mean (`1.2953`) and std (`0.4577`); all 16 features are retained as standard in the literature.
- **Baselines & MLPs (`src/train.py`):** Deterministic `LogisticRegression(solver="lbfgs", max_iter=1000)`, 5-seed `HistGradientBoostingClassifier(max_iter=200, lr=0.1, max_leaf_nodes=31)`, and 5-seed `JetMLP` (`64-32-32`, `32-16-16`, `16-8-8`, Adam `lr=3e-3`, CosineAnnealingLR `40` epochs, `bs=1024`, best `val_loss` checkpoint).
- **Pruning (`src/compress.py`):** 3-stage gradual global L1 unstructured pruning (`[0.5s, 0.8s, s]`) on `Linear.weight` tensors with fine-tuning while masks remain active (`4 + 4 + 10` epochs, Adam `lr=1e-3`). Verified actual sparsities: `50.00%`, `75.00%`, `89.99%`.
- **Quantization-Aware Training (`src/compress.py`):** Implemented with CERN's **`pquant-ml==0.1.0`** (PyTorch backend, `KERAS_BACKEND=torch`). Configured per-channel dynamic `(i, f)` signed fixed-point weights & biases at 8/6/4 bits, unsigned dynamic `(i, f)` fixed-point ReLU outputs at 8/6/4 bits, signed 16-bit input quantization (matching `arXiv:2603.26595` §6.1), and float output logits before softmax; warm-started from matched per-seed FP32 checkpoints (`20` epochs, `bs=2048`, `lr=1e-3`, CosineAnnealingLR). Two upstream `pquant-ml` defaults are overridden explicitly via `layer_specific`: (1) `PQDense` defaults to unsigned input quantization (`k=0`), which would clip negative standardized features, and (2) `PQActivation` adds `+1` fractional bit to ReLU by default unless explicitly overridden. Every trained model was programmatically verified to sit within `≤ 2^b` discrete levels per channel/activation (`quantization_check_seed0` in `results/qat.json`).

---

## Related Work & Scope

- **Dataset (OpenML 42468, `hls4ml_lhc_jets_hlf`, 830k jets, 16 features, 5 classes):** https://api.openml.org/d/42468
- **Published `16-64-32-32-5` network (~75% on CERNBox version):** Di Guglielmo et al. (2020), *Compressing deep neural networks on FPGAs to binary and ternary precision with HLS4ML*, [arXiv:2003.06308](https://arxiv.org/abs/2003.06308) *(on the OpenML 42468 version, the reference MLP reaches 76.9%)*
- **PQuantML compression library (CERN Next Generation Triggers):** Niemi et al. (2026), *PQuantML: A Tool for End-to-End Hardware-Aware Model Compression*, [arXiv:2603.26595](https://arxiv.org/abs/2603.26595) | [github.com/cern-nextgen/PQuantML](https://github.com/cern-nextgen/PQuantML)
- **Training exercise on the same dataset:** [HSF Training — Deep Learning Intro for HEP (`20-main-project`)](https://hsf-training.github.io/deep-learning-intro-for-hep/20-main-project.html)

**Scope relative to PQuantML (`arXiv:2603.26595`):** Section 6.1–6.2 and Table 2 of the PQuantML paper benchmark the same **OpenML 42468** dataset with the same **`16-64-32-32-5`** MLP, reporting overall accuracy (**76.9%** unpruned; **75.9–76.3%** pruned and quantized to 8-bit) and Xilinx VU13P FPGA resource metrics (DSPs, LUTs, flip-flops, latency, initiation interval). That paper does **not** report per-jet-type degradation, one-vs-rest background rejection at fixed signal efficiency, probability calibration (ECE or signed overconfidence), or multi-seed ranges — which form the focus of this study.

---

## Reproducibility

```bash
git clone https://github.com/alinoor4/jet-tagging-latency.git
cd jet-tagging-latency
./scripts/run_all.sh
```

`scripts/run_all.sh` creates a Python 3.11 `.venv` (via `uv` if absent), runs the unit & leakage test suite (`pytest -v`), downloads & caches OpenML 42468 as Parquet, trains all baselines & MLPs across 5 seeds, runs ONNX PTQ / pruning / PQuantML QAT, benchmarks single-thread CPU latency, and regenerates `results/*.json` and `results/*.png`.

### Repository Layout

- `src/data.py` — OpenML 42468 Parquet caching, stratified 70/15/15 splits, train-only `StandardScaler`
- `src/models.py` — `JetMLP`, seeding, parameter & effective bit-payload accounting
- `src/metrics.py` — numerically stable softmax, 15-bin top-label & classwise ECE, signed overconfidence, background rejection @ 50% signal efficiency, multi-seed aggregation
- `src/train.py` — Logistic Regression, `HistGradientBoostingClassifier`, and 3 MLP sizes across 5 seeds
- `src/compress.py` — ONNX export + static INT8 PTQ, 3-stage global L1 pruning (50/75/90%), PQuantML QAT (8/6/4-bit) with bit-level verification
- `src/timing.py` — single-thread ONNX Runtime CPU benchmark (10k single jets + 1k batch-1024)
- `src/plots.py` — `results/summary.json` and Charts 1–3
- `tests/test_metrics.py`, `tests/test_data.py` — analytical metric unit tests and data-leakage tests
- `scripts/run_all.sh` — end-to-end reproduction script
- `results/*.json`, `results/*.png`, `results/split_indices.npz` — saved outputs and row split indices

---

## License

MIT — see [LICENSE](LICENSE).

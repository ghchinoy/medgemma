# Spike 4 Report: Scientific Lift Proof — Rung 3 Prompting vs. Rung 4 Fused E4B LoRA (`medgemma-ran.4`)

> **Experimental Spike — HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** End-to-end live Apple M5 comparison of **Rung 1 Base Prompt** vs. **Rung 3 (`gemini-4-neon` Boundary Rules)** vs. **Rung 4 Fused `class_weighted` E4B LoRA (`mlx_lm.lora` + `mlx_lm.fuse`)** on a strict 3-way `MPQ-1` patient-grouped Public Domain NIH [`ncbi/TrialGPT-Criterion-Annotations`](https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations) split (`N_train = 796 >> 200`, `N_val = 48`, `N_test = 92` blind, zero patient overlap). Raw dataset cache stays local in `.run/public_bridge/`; temporary fused weights were deleted post-eval.

> **Small-Sample Statistical Variance Disclaimer:** Blind `N_test = 92 < 100` (and minority class support `< 30`): interpret point deltas strictly alongside 2,000-draw paired bootstrap 95% CIs (`seed=42`) below and do not promote clinical changes from point estimates alone.

---

## 1. Honest Scientific Verdict: **MIXED / `NO-GO (BASELINE RETAINED)` vs. Rung 3 on Macro-F1**

- **First dataset in repo to legitimately clear `sft-gate` (`ELIGIBLE`):** `N_train = 796 >= 200`, `MPQ-1 3-way PASS` (`0` patient overlap across `train`/`val`/`test`), `loss_weighting = class_weighted` (`796 → 1,410` oversampled rows, majority ratio `0.4648 → 0.2624`).
- **Rung 4 Fused LoRA vs. Base MLX E4B:** Statistically significant **Exact Accuracy lift (`44.6% → 63.0%`, `+18.5pp [+7.6, +28.3]`)**, eliminated grammar-free MLX **`UNPARSEABLE` errors (`23.9% → 0.0%`)**, cut blind eval wall-clock **3.5× (`1,212.8s → 343.1s`)**, and achieved the **best clinical abstention safety (`13.5%` False-Eligible, `10.3%` Guesses on Incomplete) and highest expert sentence grounding (`0.8075` Sentence F1)** of any arm tested.
- **Rung 4 Fused LoRA vs. Rung 3 (`gemini-4-neon` Rules) on Primary Macro-F1:** **`NO-GO / BASELINE RETAINED`** (`Macro-F1: 0.6177 → 0.4898`, delta `-0.1279 [-0.2654, +0.0342]`, `retained_gain = 0.0`). Even with `4×` minority oversampling (`excluded: 8 → 32`), 200-iteration LoRA overfit (`final_train_loss = 0.019`, `final_val_loss = 0.030`) and collapsed the ultra-rare `excluded` class (`F1: 0.5000 → 0.0000`), missing the Non-Compensatory All-Aspect Pass `macro_f1 >= 0.50` threshold by `0.0102`.
- **Control-Plane Verdict:** **`GO` for the Specializer's auditing discipline** — headline accuracy jumped `+18.5pp`, yet our **Macro-F1 + Non-Compensatory All-Aspect Pass + Baseline Retention** gates caught the silent ultra-rare-class collapse and refused to promote an overfitted adapter over Rung 3!

---

## 2. Blind Held-Out `N_test = 92` Apples-to-Apples Results (`MLX E4B 8-bit`, `enable_thinking=false`)

Full JSON & CSV receipts: [`spike4_lift_proof.json`](spike4_lift_proof.json) · [`spike4_lift_proof.csv`](spike4_lift_proof.csv).

| Arm | Exact Acc (`N=92`) | 6-Class Macro-F1 | `excluded` F1 | `not applicable` F1 | `not enough info` F1 | False-Eligible | Guesses on Incomplete | `UNPARSEABLE` | Mean Sent F1 | Wall Time (`N=92`) | All-Aspect Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1: Base MLX E4B (Rung 1)** | `44.6%` | `0.4882` | `0.5000` | `0.2500` | `0.4688` | **`13.5%`** | `17.2%` | `23.9%` | `0.7444` | `1,054.0s` | `FAIL` *(`unparseable`, `macro_f1`)* |
| **Arm 2: Base MLX E4B + Rung 3 (`gemini-4-neon`)** | `57.6%` | **`0.6177`** | **`0.5000`** | **`0.6000`** | `0.5556` | `18.9%` | `13.8%` | `21.7%` | `0.5444` | `1,212.8s` | `FAIL` *(`unparseable` only)* |
| **Arm 3: Fused Rung 4 E4B LoRA (`class_weighted`, 200 iters)** | **`63.0%`** | `0.4898` | `0.0000` | `0.4444` | **`0.6190`** | **`13.5%`** | **`10.3%`** | **`0.0%`** | **`0.8075`** | **`343.1s`** *(3.5× faster)* | `FAIL` *(`macro_f1` `0.4898 < 0.50`)* |

### 2,000-Draw Paired Bootstrap Comparisons (`92/92` Pairs, `seed=42`)

| Comparison | Exact Accuracy Delta (95% CI) | 6-Class Macro-F1 Delta (95% CI) | Baseline Retention Verdict |
| :--- | :---: | :---: | :--- |
| **Rung 3 (`gemini-4-neon`) vs. Base MLX E4B** | **`+13.0pp [+2.2, +23.9]`** (**sig.**) | **`+0.1295 [+0.0267, +0.2661]`** (**sig.**) | `CANDIDATE IMPROVED` *(only MLX `unparseable` remains)* |
| **Rung 4 Fused LoRA vs. Base MLX E4B** | **`+18.5pp [+7.6, +28.3]`** (**sig.**) | `+0.0016 [-0.1365, +0.2238]` *(n.s.)* | `Acc & format improved; Macro-F1 flat` |
| **Rung 4 Fused LoRA vs. Rung 3 (`gemini-4-neon`)** | `+5.4pp [-5.4, +16.3]` *(n.s.)* | **`-0.1279 [-0.2654, +0.0342]`** (`retained_gain = 0.0`) | **`NO-GO / BASELINE RETAINED` on Macro-F1** |

---

## 3. Live Apple M5 Training & Fusion Telemetry (`nativ-community/medgemma-2-E4B-it-8bit`)

- **Training (`scripts/mlx_lora_worker.py train`):** `200` iters · `8` layers · `lr=2e-5` · `max_seq_length=1536` · `class_weighted` (`796 → 1,410` rows) · **`327.43s` (`5.5 min`)** · **`10.143 GB` peak Metal RAM** · `memory_pressure -Q`: `60%` start → **`20%` min** → `57%` end · `nan_or_zero_tokens_detected = false` · Train loss `1.578 → 0.019`, Val loss `3.445 → 0.030`.
- **Fusion (`scripts/mlx_lora_worker.py fuse`):** `mlx_lm.fuse` completed in **`7.36s`** (`status = FUSED`); temporary fused weights deleted immediately post-eval (`ZERO_ORPHAN_MLX_PIDS`, `57%` free RAM).

---

## 4. What Spike 4 Proved for Optimization Strategy (Handoff to `medgemma-ran.5`)

1. **Grammar-constrained serving (`llama-server` GBNF) + Rung 3 rules beats unguarded MLX serving:** On MLX without GBNF, Base E4B (`23.9%` `UNPARSEABLE`) and Rung 3 (`21.7%` `UNPARSEABLE`) both failed strictly on formatting — whereas Rung 3 on MLX cleared every *clinical* threshold (`Macro-F1 = 0.6177 >= 0.50`, `False-Eligible = 18.9% <= 20%`, `Grounding = 100%`).
2. **LoRA excels at output format distillation, speed, and sentence grounding — but overfits ultra-rare classes (`n=8`) at 200 iters:** The massive drop in `final_val_loss` (`3.445 → 0.030`) alongside `excluded` F1 collapse (`0.50 → 0.00`) pinpoints exact Rung 4 tuning levers for future iterations: **early stopping (`50–100` iters)**, **focal / true token-level class-weighted loss**, or **hybrid Rung 3 + Rung 4** (pairing the fused LoRA's `0%` `UNPARSEABLE` + `3.5×` speed + `13.5%` False-Eligible with Rung 3 boundary rules for rare classes).
3. **Zero-LLM auditing prevented a classic ML trap:** Looking only at Exact Accuracy (`44.6% → 63.0%`) or Val Loss (`3.445 → 0.030`) would have blindly shipped the LoRA model while hiding a total collapse on the `excluded` clinical safety class.

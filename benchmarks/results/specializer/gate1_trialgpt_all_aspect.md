# Gate 1 Report: Full Non-Compensatory All-Aspect Pass on Blind `ncbi/TrialGPT` (`medgemma-czo.2`)

> **Graduation Gate 1 — HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** Live Apple M5 verification testing whether our hardened Genkit Go Specializer selection policy (`ShouldRetainCandidate()` preserving `val`-passing **Iter 1** rules from `vertexai/gemini-4-neon`) and **Hybrid Rung 3 + Early-Stopped Rung 4 Fused MLX LoRA** (`50` vs. `100` iters) achieve **full Non-Compensatory All-Aspect Pass (`all_aspect_pass = true`)** on the hermetically sealed `MPQ-1` blind `N_test = 92` [`ncbi/TrialGPT-Criterion-Annotations`](https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations) split (manifest SHA-256 `5d7468be18a6d1ba0654a902f2c960258461af43e0512472ea80d9f3b9755f27`). Temporary fused weights were deleted post-eval (`ZERO_ORPHAN_PIDS`, `60%` free RAM).

> **Small-Sample Statistical Variance Disclaimer:** Blind `N_test = 92 < 100` (and minority class support `< 30`): interpret point deltas strictly alongside the 2,000-draw paired bootstrap 95% CIs (`seed=42`) below and do not promote clinical changes from point estimates alone.

---

## 1. Graduation Gate 1 Verdict: **`PASS` — Two Independent Candidates Cleared Full Non-Compensatory All-Aspect Pass**

1. **`G1-A` — Pure Rung 3 (`gemini-4-neon` Iter 1 Rules + `llama-server` GBNF `E4B Q8_0`, Zero Training):** **`ALL-ASPECT PASS` (`failed_aspects = []`)**.
   - Directly validated our Spike 2 hardening of `ShouldRetainCandidate()` in `shootout.go`: keeping Iter 1 (the only candidate that passed `val` All-Aspect Pass) instead of chasing Iter 2's unsafe Macro-F1 spike delivered **statistically significant blind gains over Base GGUF on both Exact Accuracy (`48.9% → 59.8%`, `+10.9pp [+3.2, +19.6]`) and 6-Class Macro-F1 (`0.3770 → 0.5257`, `+0.1487 [+0.0396, +0.2874]`)** while clearing every safety and format gate (`False-Eligible = 18.9% <= 20%`, `UNPARSEABLE = 0.0%`, `Grounding = 100.0%`).
2. **`G1-B` — Hybrid Rung 3 Iter 1 Rules + Early-Stopped `50`-Iter Fused MLX LoRA (`E4B 8-bit`):** **`ALL-ASPECT PASS` (`failed_aspects = []`)**.
   - Achieved the **highest Exact Accuracy (`62.0%`, `+17.4pp [+6.5, +28.3]` sig. vs. Base MLX)**, **strictest clinical abstention (`13.5%` False-Eligible, `13.8%` Guesses on Incomplete)**, **highest expert sentence grounding (`0.7811` Mean Sent F1)**, eliminated MLX's unguarded `UNPARSEABLE` failures (**`23.9% → 0.0%`**), and ran **`2.0×` faster than GGUF (`229.0s` vs. `459.1s`)** and **`5.3×` faster than base MLX Rung 3 (`1,212.8s`)**.
   - *Honest Baseline-Retention Note vs. Unguarded Rung 3 MLX:* `G1-B` scored `0.5124` Macro-F1 vs. unguarded Rung 3 MLX's `0.6177` (`-0.1053 [-0.2433, +0.0943]`, n.s., `retained_gain = 0.0` on raw Macro-F1), **but** unguarded Rung 3 MLX failed `All-Aspect Pass` (`21.7%` `UNPARSEABLE`), whereas `G1-B` cleared every gate simultaneously.
3. **`G1-C` — Hybrid Rung 3 Iter 1 Rules + `100`-Iter Fused MLX LoRA:** **`FAIL` (`macro_f1 = 0.4218 < 0.50`) — `NO-GO / BASELINE RETAINED`**.
   - Regressed significantly vs. Rung 3 MLX on Macro-F1 (`-0.1959 [-0.3392, -0.0043]`, `retained_gain = 0.0`), empirically proving the early-stopping curve: **`50` iters (`PASS`, `0.5124` Macro-F1 / `62.0%` acc) > `100` iters (`FAIL`, `0.4218` / `46.7%`)** and **`200` iters (Spike 4 `FAIL`, `0.4898`)**.

---

## 2. Blind Held-Out `N_test = 92` Results Table

Full JSON & CSV receipts: [`gate1_trialgpt_all_aspect.json`](gate1_trialgpt_all_aspect.json) · [`gate1_trialgpt_all_aspect.csv`](gate1_trialgpt_all_aspect.csv).

| Arm | Mode | Exact Acc (`N=92`) | 6-Class Macro-F1 | `not applicable` F1 | `not enough info` F1 | `not excluded` F1 | `included` F1 | False-Eligible (`<=20%`) | Guesses on Inc. | `UNPARSEABLE` (`<=0%`) | Mean Sent F1 | Wall Time (`N=92`) | All-Aspect Pass |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref: Base GGUF E4B Q8* | *Rung 1 (Spike 2)* | *`48.9%`* | *`0.3770`* | *`0.4286`* | *`0.2449`* | *`0.5205`* | *`0.7273`* | *`29.7%`* | *`55.2%`* | *`0.0%`* | *`0.7082`* | *`446.6s`* | *`FAIL`* |
| *Ref: Base MLX E4B 8-bit* | *Rung 1 (Spike 4)* | *`44.6%`* | *`0.4882`* | *`0.2500`* | *`0.4688`* | *`0.5789`* | *`0.8000`* | *`13.5%`* | *`17.2%`* | *`23.9%`* | *`0.7444`* | *`1,054.0s`* | *`FAIL`* |
| **`G1-A`: GGUF E4B Q8 + Iter 1 Rules** | **Pure Rung 3 (GBNF)** | `59.8%` | **`0.5257`** | **`0.7143`** | `0.5974` | `0.5897` | `0.7273` | **`18.9%`** | `20.7%` | **`0.0%`** | `0.7531` | `459.1s` | **`PASS`** |
| **`G1-B`: Hybrid MLX LoRA-50 + Iter 1 Rules** | **Hybrid R3 + R4 (`50` iters)** | **`62.0%`** | **`0.5124`** | `0.5882` | `0.6410` | **`0.6053`** | `0.7273` | **`13.5%`** | **`13.8%`** | **`0.0%`** | **`0.7811`** | **`229.0s`** | **`PASS`** |
| **`G1-C`: Hybrid MLX LoRA-100 + Iter 1 Rules** | **Hybrid R3 + R4 (`100` iters)** | `46.7%` | `0.4218` | `0.2593` | **`0.8000`** | `0.3226` | `0.7273` | `10.8%` | `13.8%` | `0.0%` | `0.7746` | `218.9s` | `FAIL` *(`macro_f1`)* |

> **Transparent Ultra-Rare Class Note:** Both passing arms (`G1-A`, `G1-B`) scored `0.0` F1 on ultra-rare `excluded` (`n=8` train rows) and `not included` under the conservative Iter 1 safety rules, prioritizing `False-Eligible <= 20%` abstention. Clinician teams deploying TrialGPT-style prescreening should pair `G1-A` or `G1-B` with a deterministic keyword/structured-lab exclusion rule for high-severity contraindications (Rung 2 hybrid) or curate `>= 30` gold examples per rare exclusion class before training.

### 2,000-Draw Paired Bootstrap Comparisons (`92/92` Pairs, `seed=42`)

| Comparison | Exact Accuracy Delta (95% CI) | 6-Class Macro-F1 Delta (95% CI) | All-Aspect Transition | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **`G1-A` (GGUF Iter 1) vs. Base GGUF E4B** | **`+10.9pp [+3.2, +19.6]`** (**sig.**) | **`+0.1487 [+0.0396, +0.2874]`** (**sig.**) | `FAIL → PASS` | **`CANDIDATE IMPROVED` (Gate 1 Winner — Zero Training)** |
| **`G1-B` (Hybrid LoRA-50) vs. Base MLX E4B** | **`+17.4pp [+6.5, +28.3]`** (**sig.**) | `+0.0242 [-0.1244, +0.2610]` *(n.s.)* | `FAIL → PASS` | **`CANDIDATE IMPROVED` (Gate 1 Winner — Hybrid Speed/Safety)** |
| **`G1-B` (Hybrid LoRA-50) vs. Rung 3 MLX E4B** | `+4.3pp [-7.6, +15.2]` *(n.s.)* | `-0.1053 [-0.2433, +0.0943]` (`retained_gain = 0.0`) | `FAIL (UNP 21.7%) → PASS` | `Format & safety PASS; raw Macro-F1 retained by unguarded R3` |
| **`G1-C` (Hybrid LoRA-100) vs. Base MLX E4B** | `+2.2pp [-9.8, +14.1]` *(n.s.)* | `-0.0664 [-0.2116, +0.1409]` (`retained_gain = 0.0`) | `FAIL → FAIL` | `NO-GO on Macro-F1 (overtraining at 100 iters)` |
| **`G1-C` (Hybrid LoRA-100) vs. Rung 3 MLX E4B** | `-10.9pp [-22.8, +2.2]` *(n.s.)* | **`-0.1959 [-0.3392, -0.0043]`** (**sig. drop**) | `FAIL → FAIL` | **`NO-GO / BASELINE RETAINED`** |

---

## 3. Key Takeaway for Clinician-Builder Teams

1. **Non-Compensatory Selection on `val` Generalizes to Blind `test`:** Simply enforcing `ShouldRetainCandidate()` so `val` All-Aspect Pass outranks raw Macro-F1 turned Pure Rung 3 (`G1-A`, **zero fine-tuning**) into a full blind `ALL-ASPECT PASS` winner with statistically significant lifts on both Accuracy and Macro-F1.
2. **When Early-Stopped Hybrid LoRA (`G1-B`) Pays Off:** If you need **2×–5× lower latency (`229s` vs. `459s`–`1,213s`)**, **lower False-Eligible risk (`13.5%` vs. `18.9%`)**, and **`0%` `UNPARSEABLE` on grammar-free MLX**, stopping `class_weighted` LoRA early at `50` iterations and combining it with Rung 3 boundary rules unlocks full `ALL-ASPECT PASS` without the `100`–`200` iteration overfitting cliff.
3. **Gate 1 Cleared → Proceed to Gate 2 (`medgemma-czo.3`):** Next, replicate the Genkit Go Specializer workflow on a second public clinical dataset with $N_{\text{test}} = 200 \ge 100$ (`PubMedQA` `pqa_labeled`, MIT) to disable the Small-Sample Variance Disclaimer and qualify `examples/genkit-go-specializer/` for graduation.

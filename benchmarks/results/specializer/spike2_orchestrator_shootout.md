# Spike 2 Report: Genkit Go Orchestrator & Worker Shootout on Rung 1–3 Optimization (`medgemma-ran.2`)

> **Experimental Spike — HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** Live head-to-head comparison of two pluggable Genkit Go (`v1.15.0`) orchestrator/worker pairs optimizing local **MedGemma 2 E4B (`Q8_0`)** via Rung 1–3 boundary-rule search (**zero fine-tuning**) on a strict 3-way `MPQ-1` patient-grouped Public Domain NIH [`ncbi/TrialGPT-Criterion-Annotations`](https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations) split (`train` / `val` / `test`, zero patient overlap). Raw dataset cache stays local in gitignored `.run/public_bridge/`.

> **Small-Sample Statistical Variance Disclaimer:** Blind `N_test = 92 < 100` (and minority class support `< 30`): interpret point deltas strictly alongside the 2,000-draw paired bootstrap 95% CIs (`seed=42`) below and do not promote clinical changes from point estimates alone.

---

## 1. Go / No-Go Exit Gate Verdict: **GO** (Unblocks Spike 4)

Both orchestrators — **Vertex AI (`vertexai/gemini-4-neon` + `vertexai/gemini-helium`)** and **100% Local Apple Silicon (`medgemma-2-26B-A4B-it-Q4_K_M`)** — drove 3 closed-loop optimization iterations cleanly inside Genkit Go with **`0` proposal JSON parse failures**, **`0` prompt-memorization vetoes**, and **statistically significant blind `N_test=92` lifts on both Exact Accuracy (`+20.7pp` to `+30.4pp`) and 6-Class Macro-F1 (`+0.1744` to `+0.2238`)** using **zero weight fine-tuning**.

Crucially, however, **neither Rung 1–3 arm passed Non-Compensatory All-Aspect Pass on the blind `N_test=92` split** (`False-Eligible` remained `27.0%–32.4% > 20%`), revealing an essential clinical-safety contrast between the two orchestrators and establishing a clear, non-saturated target for **Spike 4 (Rung 4 Fused E4B LoRA)**.

---

## 2. Blind Held-Out `N_test = 92` Shootout Results (Zero Patient Overlap with `val`)

Target model across all runs: local **`medgemma-2-E4B-it-Q8_0.gguf`** (`llama-server --jinja -np 1 --reasoning off --reasoning-budget 0`, strict `response_format=json_schema`, `temperature=0.0`). Full JSON/CSV receipts: [`spike2_orchestrator_shootout.json`](spike2_orchestrator_shootout.json) · [`spike2_orchestrator_shootout.csv`](spike2_orchestrator_shootout.csv).

| Arm / Candidate | Exact Acc (`N=92`) | 6-Class Macro-F1 | `not applicable` F1 | `not enough info` F1 | `not excluded` F1 | False-Eligible | Guesses on Incomplete | `UNPARSEABLE` | Grounding | All-Aspect Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline E4B `Q8_0`** *(base system prompt)* | `48.9%` | `0.3770` | `0.2500` | `0.5060` | `0.5135` | `24.3%` | `27.6%` | `0.0%` | `100.0%` | `FAIL` *(`macro_f1`, `false_eligible`)* |
| **Arm A: Vertex AI (`gemini-4-neon` + `gemini-helium`)** | **`69.6%`** | **`0.5514`** | **`0.6000`** | **`0.6769`** | `0.7527` | **`27.0%`** | **`24.1%`** | `0.0%` | `100.0%` | `FAIL` *(`false_eligible`)* |
| **Arm B: Local 26B (`medgemma-2-26B-A4B Q4_K_M`)** | **`79.3%`** | **`0.6008`** | **`0.7692`** | **`0.7347`** | **`0.8846`** | `32.4%` | `37.9%` | `0.0%` | `100.0%` | `FAIL` *(`false_eligible`)* |

### 2,000-Draw Paired Bootstrap Comparisons (`92/92` Pairs, `seed=42`)

| Comparison | Exact Accuracy Delta (95% CI) | 6-Class Macro-F1 Delta (95% CI) | Audited Verdict |
| :--- | :---: | :---: | :--- |
| **Arm A (`gemini-4-neon` + `gemini-helium`) vs. Baseline** | **`+20.7pp [+12.0, +29.3]`** (**sig.**) | **`+0.1744 [+0.0804, +0.3140]`** (**sig.**) | `CANDIDATE IMPROVED` *(All-Aspect `FAIL`)* |
| **Arm B (Local 26B) vs. Baseline** | **`+30.4pp [+19.5, +42.4]`** (**sig.**) | **`+0.2238 [+0.1230, +0.3775]`** (**sig.**) | `CANDIDATE IMPROVED` *(All-Aspect `FAIL`)* |
| **Arm B (Local 26B) vs. Arm A (Vertex AI)** | **`+9.8pp [+1.1, +19.6]`** (**sig.**) | `+0.0494 [-0.0434, +0.1737]` *(n.s.)* | `Acc higher on Arm B; safety lower` |

---

## 3. Disjoint Validation Trajectory (`N_val = 36`, 6 Classes, 0 Patient Overlap)

| Iteration | Arm A (`vertexai/gemini-4-neon` + `gemini-helium`) | Arm B (`local 26B Q4_K_M` · 7 Single-Model-Owner swaps) |
| :--- | :--- | :--- |
| **Iter 0 (Shared Base)** | `69.4%` acc · `0.4752` Macro-F1 · `0.0000` `NA` F1 · `20.0%` False-Elig · `FAIL` | *(exact same Iter 0 baseline receipt reused)* |
| **Iter 1** | `69.4%` acc · **`0.6111` Macro-F1** · `0.5000` `NA` F1 · **`13.3%` False-Elig** · **`PASS`** | **`75.0%` acc** · **`0.6528` Macro-F1** · `0.6667` `NA` F1 · `33.3%` False-Elig · `FAIL` |
| **Iter 2** | **`72.2%` acc** · **`0.6698` Macro-F1** · **`0.8000` `NA` F1** · `26.7%` False-Elig · `FAIL` | `69.4%` acc · `0.4559` Macro-F1 · `0.5714` `NA` F1 · **`0.0%` False-Elig** · `FAIL` |
| **Iter 3** | `66.7%` acc · `0.6434` Macro-F1 · `2.8%` UNPARSEABLE *(rejected)* | `58.3%` acc · `0.5685` Macro-F1 · `5.6%` UNPARSEABLE *(rejected)* |

---

## 4. Critical Engineering & Clinical-Safety Insights Discovered

1. **Both orchestrators achieved `0%` control-plane failures, proving Genkit Go works both hybrid-cloud and 100% offline:**
   - **Arm A (`vertexai/gemini-4-neon` + `gemini-helium`):** `0` parse failures, `0` leakage vetoes, zero local RAM contention (only `E4B Q8_0` resident on M5).
   - **Arm B (100% Local `26B Q4_K_M`):** `0` parse failures, `0` leakage vetoes, `~17.8–26.2s` per worker/orchestrator turn, and `7` clean Single-Model-Owner swaps (`ZERO_ORPHAN_LLAMA_PIDS`).
2. **Why `gemini-4-neon` beat Local `26B` on Clinical Safety Discipline (even when Local `26B` won raw TrialGPT Accuracy):**
   - Inspecting the generated boundary rules exposed a stark reasoning-quality gap:
     - **`gemini-4-neon` (Arm A)** wrote nuanced clinical guardrails (*"Never infer `not applicable` from age alone"*, *"Active related symptoms or borderline findings create uncertainty"*), making Arm A **the only arm to pass full Non-Compensatory All-Aspect Pass on `val` (Iter 1: `13.3%` False-Eligible, `0.6111` Macro-F1)** and reducing blind `Guesses on Incomplete` (`27.6% → 24.1%`).
     - **Local `26B` (Arm B)** wrote Rule 6: *"If a criterion is a hard exclusion and the data is missing, prioritize `'not excluded'` over `'NTE'` to minimize false-eligible risk"* — **inverting the direction of clinical safety risk**! Because TrialGPT's gold labels often treat unmentioned exclusions as `not excluded`, that rule skyrocketed `not excluded` F1 (`0.5135 → 0.8846`) and exact accuracy (`48.9% → 79.3%`), **while worsening `False-Eligible` (`24.3% → 32.4%`) and `Guesses on Incomplete` (`27.6% → 37.9%`)**.
3. **Hardened Selection Gate Added to [`shootout.go`](../../../examples/genkit-go-specializer/shootout.go):**
   - During Arm A, Iter 2 (`0.6698` Macro-F1, `26.7%` False-Eligible, `All-Aspect FAIL`) originally displaced Iter 1 (`0.6111` Macro-F1, `13.3%` False-Eligible, `All-Aspect PASS`) because `ShouldRetainCandidate()` ranked on Macro-F1 before All-Aspect Pass.
   - We immediately hardened `ShouldRetainCandidate()` (verified in `TestShouldRetainCandidateBaselineRetention`) so **Non-Compensatory All-Aspect Pass always takes precedence over raw Macro-F1** — preventing future runs from trading away clinical safety for benchmark accuracy.

---

## 5. Handoff to Spike 4 (`medgemma-ran.4`)
Rung 1–3 prompting lifted E4B `Q8_0` dramatically (`0.3770 → 0.5514–0.6008` Macro-F1), yet neither arm cleared the `False-Eligible <= 20%` gate on blind `N_test=92`. **Spike 4** will test whether `class_weighted` E4B LoRA (`mlx_lm.lora` + `mlx_lm.fuse`) trained on `N_train >= 700` patient-grouped TrialGPT rows can simultaneously surpass Rung 3 Macro-F1 **and** satisfy Non-Compensatory All-Aspect Pass.

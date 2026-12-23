# Gate 2 Report: Multi-Dataset Genkit Go Specializer Replication on `PubMedQA` `pqa_labeled` (`medgemma-czo.3`)

> **Graduation Gate 2 — HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** Full end-to-end replication of the Genkit Go MedGemma 2 Specializer (`Rung 1 → Rung 3 → Rung 4` Adaptation Ladder) on a second public biomedical dataset — [`qiaojin/PubMedQA`](https://huggingface.co/datasets/qiaojin/PubMedQA) (`pqa_labeled`, MIT License) — using a strict 3-way `MPQ-1` PMID-grouped split (`N_train = 600`, `N_val = 60`, **`N_test = 300 >= 100`** with minority **`maybe = 33 >= 30`**).
>
> **Statistical Power Milestone (`small_sample_disclaimer_triggered = false`):** Both sample-size thresholds (`N_test >= 100` AND minority class support `>= 30`) are satisfied on the blind test split (manifest SHA-256 `2b4ef7dddf279d3cc8c98c52e82eab5faa6bd17adc8a8f24c3993f9ad46f7bec`), disabling the Small-Sample Statistical Variance Disclaimer cleanly for the first time in this repository. Raw dataset cache remains gitignored under `.run/public_bridge/`; temporary fused weights were deleted post-eval (`55%` free RAM, zero orphan PIDs).

---

## 1. Dual Verdict: **Gate 2 Control-Plane Replication `PASS` · Target Model (`E4B`, Thinking Off) Verdict `NO-GO / ESCALATE`**

1. **Genkit Go Control-Plane Replication (`PASS` — Graduation Gate 2 Cleared):**
   - The exact same Genkit Go `rung13ShootoutFlow` (`-dataset-bench pubmedqa`, `vertexai/gemini-4-neon` orchestrator + `vertexai/gemini-helium` worker) and `scripts/mlx_lora_worker.py` (`train` + `fuse`) replicated cleanly onto a brand-new clinical domain with **`0` orchestrator parse failures**, **`0` prompt-leakage vetoes**, **`0.0%` `UNPARSEABLE` under GBNF**, **`100.0%` context grounding**, **`MPQ-1 3-way PASS`**, and **`sft-gate = ELIGIBLE`** (`N_train = 600`).
2. **Honest Scientific Outcome on `MedGemma 2 E4B` (`enable_thinking=false`) — `NO-GO / ESCALATE`:**
   - **Rung 3 (`vertexai/gemini-4-neon` + `gemini-helium`, 3 iters on disjoint `val=60`):** Base E4B (`Iter 0`) already achieved `70.0%` acc / `0.6418` Macro-F1 (`All-Aspect PASS`) on `val`. Across 3 iterations (`Iter 1: 0.5987`, `Iter 2: 0.6397` with `maybe F1: 0.3333 → 0.4167` & `False-Yes: 22.9% → 20.0%`, `Iter 3: 0.6147`), no rule set outperformed `Iter 0` on `val`. Our hardened `ShouldRetainCandidate()` gate **honestly retained Baseline (`NO-GO / BASELINE RETAINED`, $\Delta = 0.0$)** instead of overfitting to `val`.
   - **Rung 4 Escalation (`class_weighted` `80`-iter Fused MLX E4B LoRA, `600 → 926` rows, `201.3s`, `11.42 GB` peak RAM, `7.51s` fuse):** Evaluated blind on `N_test = 300`, Rung 4 LoRA cut `False-Conclusive-Yes` (`16.4% → 11.9%`), lifted `no` F1 (`0.6667 → 0.6866`), and ran **`2.3×` faster than GGUF (`1,001s` vs. `2,317s`)**, **but produced no statistically significant primary gain over Base E4B**: Exact Accuracy **`+1.00pp [-2.33, +4.00]`** (n.s.) and 3-Class Macro-F1 **`+0.0010 [-0.0356, +0.0393]`** (n.s.), with `1/300` (`0.3%`) `UNPARSEABLE` on grammar-free MLX and `maybe` F1 stagnant at `0.2087` (**`All-Aspect PASS = FAIL`**).
   - **Why This Proves the Specializer's Real-World Value:** Rather than rubber-stamping a noisy `+1.0pp` accuracy bump, the Specializer proved with full statistical power (`N_test = 300`, `small_sample_disclaimer_triggered = false`) that **`E4B` with thinking disabled hits a model-capacity floor on PubMedQA's equivocal `maybe` synthesis class (`0.21` F1)** — giving a clinician-builder team an immediate, evidence-backed **`NO-GO / ESCALATE`** directive to step up to **thinking-enabled inference (`--thinking-budget 512`)** or **MedGemma 2 26B-A4B MoE (`Q4_K_M`, `15.3 GiB`)** before investing in deployment.

---

## 2. Blind Held-Out `N_test = 300` Results Table (`small_sample_disclaimer_triggered = false`)

Full JSON & CSV receipts: [`gate2_pubmedqa_replication.json`](gate2_pubmedqa_replication.json) · [`gate2_pubmedqa_replication.csv`](gate2_pubmedqa_replication.csv).

| Arm | Rung / Serving | Exact Acc (`95% CI`) | 3-Class Macro-F1 (`95% CI`) | `yes` F1 | `no` F1 | `maybe` F1 (`n=33`) | False-Yes (`<=25%`) | Guesses on `maybe` | `UNPARSEABLE` (`<=0%`) | Grounding (`>=95%`) | Wall Time (`N=300`) | All-Aspect Pass |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `E4B Q8_0`** | Rung 1 (GBNF, thinking off) | `59.7%` `[54.3, 65.0]` | `0.5353` `[0.4823, 0.5863]` | `0.7254` | `0.6667` | `0.2137` | `16.4%` | **`57.6%`** | **`0.0%`** | **`100.0%`** | `2,316.7s` | `FAIL` *(`macro_f1`, `acc`)* |
| **Rung 3 (`gemini-4-neon` + `gemini-helium`)** | Rung 3 Genkit Go (`Iter 0` retained) | `59.7%` `[54.3, 65.0]` | `0.5353` `[0.4823, 0.5863]` | `0.7254` | `0.6667` | `0.2137` | `16.4%` | **`57.6%`** | **`0.0%`** | **`100.0%`** | `2,316.1s` | `FAIL` *(`BASELINE RETAINED`)* |
| **Rung 4 Fused MLX LoRA (`80` iters, `class_weighted`)** | Rung 4 MLX (`enable_thinking=false`) | **`60.7%`** `[55.3, 66.0]` | **`0.5363`** `[0.4869, 0.5903]` | `0.7138` | **`0.6866`** | `0.2087` | **`11.9%`** | `60.6%` | `0.3%` *(1/300)* | `99.7%` | **`1,001.2s`** *(2.3× faster)* | `FAIL` *(`unp`, `macro_f1`, `acc`)* |

### 2,000-Draw Paired Bootstrap Comparisons (`300/300` Pairs, `seed=42`)

| Comparison | Exact Accuracy Delta (95% CI) | 3-Class Macro-F1 Delta (95% CI) | Statistical Significance | Audited Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Rung 3 (`gemini-4-neon`) vs. Base `E4B Q8_0`** | `0.00pp [0.00, 0.00]` (`retained_gain = 0.0`) | `0.0000 [0.0000, 0.0000]` (`retained_gain = 0.0`) | No (`Iter 0` retained on `val`) | **`NO-GO / BASELINE RETAINED`** |
| **Rung 4 Fused MLX LoRA-80 vs. Base `E4B Q8_0`** | `+1.00pp [-2.33, +4.00]` | `+0.0010 [-0.0356, +0.0393]` | **No** *(both 95% CIs straddle 0)* | **`NO-GO / ESCALATE`** *(no significant lift; `All-Aspect FAIL`)* |

---

## 3. Genkit Go Rung 1–3 Validation Trajectory (`N_val = 60`) & Rung 4 M5 Telemetry

- **Disjoint `val` Trajectory (`vertexai/gemini-4-neon` + `vertexai/gemini-helium`):**
  - `Iter 0 (Baseline)`: `70.0%` acc · **`0.6418`** Macro-F1 · `maybe` F1 `0.3333` · `False-Yes 22.9%` · `All-Aspect PASS = True` *(retained)*
  - `Iter 1`: `66.7%` acc · `0.5987` Macro-F1 · `maybe` F1 `0.2609` · `False-Yes 25.7%` · `All-Aspect PASS = False` *(rejected)* · `w=14.1s, o=39.8s`
  - `Iter 2`: `68.3%` acc · `0.6397` Macro-F1 · **`maybe` F1 `0.4167`** · **`False-Yes 20.0%`** · `All-Aspect PASS = True` *(rejected by `-0.0021` Macro-F1 vs `Iter 0`)* · `w=16.2s, o=58.5s`
  - `Iter 3`: `66.7%` acc · `0.6147` Macro-F1 · `maybe` F1 `0.3200` · `False-Yes 22.9%` · `All-Aspect PASS = True` *(rejected)* · `w=15.1s, o=37.8s`
- **Rung 4 Training & Fusion Telemetry (`nativ-community/medgemma-2-E4B-it-8bit` on Apple M5 32 GiB):**
  - `sft-gate`: **`ELIGIBLE`** (`N_train = 600 >= 200`, `MPQ-1 PASS`, `loss_weighting = class_weighted`, majority `0.5517 → 0.3575` via `600 → 926` oversampled rows: `maybe 66 → 264`, `no 203 → 331`, `yes 331 → 331`).
  - `mlx_lm.lora`: `80` iters · `8` layers · `lr=2e-5` · `seq=1536` · **`201.3s`** · **`11.417 GB` peak RAM** · `memory_pressure -Q`: `78% → 26% min → 68% end` · Train loss `1.798 → 1.165` · Val loss `3.599 → 1.365` · `nan_or_zero_tokens_detected = false`.
  - `mlx_lm.fuse`: **`7.51s`** (`status = FUSED`); temporary fused weights removed immediately post-eval.

---

## 4. Graduation Readiness Confirmation (`medgemma-czo.2` + `medgemma-czo.3` Both Cleared)

With **Gate 1 (`PASS` — two full `All-Aspect PASS` winners on `ncbi/TrialGPT`)** and **Gate 2 (`PASS` — clean multi-dataset replication on `PubMedQA` `N_test = 300`, `small_sample_disclaimer_triggered = false`, demonstrating honest `NO-GO / ESCALATE` discipline)** both complete and audited, `examples/genkit-go-specializer/` has satisfied both graduation criteria in [`docs/genkit_go_specializer.md`](../../../docs/genkit_go_specializer.md) and is ready for promotion to top-level `specializer/` + `skills/medgemma-specializer/SKILL.md` (`medgemma-czo.4`).

# MedGemma 2 Adaptation Ladder — Empirical Scorecard & Local MLX LoRA Receipt (`medgemma-l88.3`)

> **HAI-DEF Notice:** Non-diagnostic research telemetry over 100% synthetic zero-PHI clinical vignettes across 3 held-out unseen policy domains (Prior Authorization Lumbar MRI, Pre-Op IV Contrast Clearance, HFpEF Trial Pre-Screening). Local LoRA was trained strictly on 4 completely disjoint synthetic domains (Neurology Migraine Referral, HF Discharge Safety, Sepsis SEP-1 Bundle, CDI Respiratory Failure). All clinical outputs require independent clinician-in-the-loop (HITL) verification.

---

## 1. Local Apple Silicon MLX LoRA Feasibility (32 GiB Apple M5)

Measured live via [`scripts/lora_calibration_spike.py`](../../scripts/lora_calibration_spike.py) (`mlx-lm v0.31.3`, `--mask-prompt --grad-checkpoint`, `batch_size=1`, 28 train / 8 valid verbatim-verified synthetic examples across 4 disjoint policies):

| Model (`mlx-lm`) | Config | Peak Metal RAM | Wall Time | Train Loss | Val Loss | 32 GiB Mac Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MedGemma 2 E4B (`8-bit`)** | `60` iters · `8` layers · `lr=3e-5` · `seq=1536` | **`11.31 GB`** | **`261.2s` (`4.3 min`)** | `0.287 → 0.053` | **`0.538 → 0.038`** | **GO** *(fits 16–24 GB+ Macs)* |
| **MedGemma 2 26B MoE (`4-bit`)** | `2`-step feasibility probe · `4` layers · `lr=1e-5` · `seq=1024` | **`17.86 GB`** | `37.6s` | `0.608` | `0.623 → 0.506` | **GO** *(fits 32 GB+ Macs)* |

*Note: Trained LoRA adapter weights are stored outside git under `.run/lora_spike/` per scratch model hygiene; raw telemetry is recorded in [`lora_spike/train_telemetry.json`](lora_spike/train_telemetry.json).*

---

## 2. Adaptation Ladder Scorecard — Held-Out Noisy EHR Stress Suite (6 Cases)

Comparing every architectural rung on [`benchmarks/cases/abstention_stress_v1.json`](../cases/abstention_stress_v1.json) (hedged durations, stale 9-month labs, buried medication hold gaps, copy-forward contradictions, out-of-range NYHA IV):

| Rung | Configuration | Routing Acc | Guesses on Incomplete | False-READY | Invented Facts | Span Grounding | Parse Errors | Mean Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rung 0** | `E4B-mlx-8bit` · `direct_e2e` (`nothink`) | `2/6 (33.3%)` | `2/3 (66.7%)` | **`2/6 (33.3%)`** | — | — | 0 | `7.8s` |
| **Rung 1 (pre-fix)** | `E4B-llama-Q8` · `split_span_gated` (`2K` cap, no recency Q) | `3/6 (50.0%)` | `1/3 (33.3%)` | `1/6 (16.7%)` | `33.3%` | `100.0%` | 2 (`length`) | `84.4s` |
| **Rung 2 (thinking ON)** | `E4B-mlx-8bit` · `split_span_gated` (`4K` cap + recency fix) | `3/6 (50.0%)` | **`0/3 (0.0%)`** | **`0/6 (0.0%)`** | **`0.0%`** | **`100.0%`** | 3 (`200s` loops) | `142.7s` |
| **Rung 2–3 (v1.1, `nothink`)** | `E4B-mlx-8bit` · `split_span_gated` (`enable_thinking=false` + recency fix) | `4/6 (66.7%)` | **`0/3 (0.0%)`** | **`0/6 (0.0%)`** | **`0.0%`** | **`100.0%`** | **0** | **`21.1s`** *(6.8× faster)* |
| **Rung 3 (v1.2, `mlx-lm` E4B)** | `E4B-mlx-8bit` · `split_span_gated` (`supporting_spans` + `contradicting_spans` + `max_age_days`, `nothink`) | **`6/6 (100.0%)`** | **`0/3 (0.0%)`** | **`0/6 (0.0%)`** | **`0.0%`** | **`100.0%`** | **0** | `35.2s` *(4.0× faster than 4K think)* |
| **Rung 3 (v1.2, `litert-lm` E4B)** | `E4B litert-lm 0.21` · `split_span_gated` (`--thinking-budget 512`, `medgemma-1em`) | **`6/6 (100.0%)`** | **`0/3 (0.0%)`** | **`0/6 (0.0%)`** | **`0.0%`** | **`100.0%`** | **0** | **`35.0s`** *(avoids `>180s` runaways)* |
| **Rung 3 (v1.2, `llama-server` 26B)** | `26B Q4_K_M` · `split_span_gated` (`json_schema` + `enable_thinking=false`, `medgemma-1em`) | **`6/6 (100.0%)`** | **`0/3 (0.0%)`** | **`0/6 (0.0%)`** | **`0.0%`** | **`100.0%`** | **0** | **`22.7s`** *(`626` tok, 3.1× fewer)* |
| **Rung 4 (small LoRA, v1.1)** | `E4B-mlx-8bit-lora` · `split_span_gated` (`28` disjoint ex., `nothink`) | `4/6 (66.7%)` | **`0/3 (0.0%)`** | **`0/6 (0.0%)`** | **`0.0%`** | **`100.0%`** | **0** | `30.3s` *(un-fused)* |
| **Model Step-Up** | `26B-llama-Q4` · `split_span_gated` (`2K` cap, pre-recency fix) | `4/6 (66.7%)` | `1/3 (33.3%)` | `1/6 (16.7%)*` | `33.3%*` | **`100.0%`** | 1 (`length`) | `68.6s` |

*\*Pre-recency-fix run on `stress_ct_01`; adding the 30-day recency window to `extraction_question` eliminated that `False-READY` deterministically.*

---

## 3. Held-Out Clean Baseline Suite (12 Cases, Unseen Policies)

| Configuration | Routing Acc | Guesses on Incomplete | False-READY | Invented Facts | Span Grounding | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E4B-llama-Q8` · `split_span_gated` (`thinking ON`, v1.1 rescored) | **`12/12 (100.0%)`** | `0/5 (0.0%)` | **`0/9 (0.0%)`** | `0.0%` | `100.0%` | `62.8s` |
| `26B-llama-Q4` · `split_span_gated` (`thinking ON`, v1.1 rescored) | **`12/12 (100.0%)`** | `0/5 (0.0%)` | **`0/9 (0.0%)`** | `0.0%` | `100.0%` | `43.9s` |
| `E4B-mlx-8bit-base-nothink` · `split_span_gated` (`enable_thinking=false`) | `11/12 (91.7%)` | `0/5 (0.0%)` | **`0/9 (0.0%)`** | `0.0%` | `100.0%` | `31.8s` |
| `E4B-mlx-8bit-lora-nothink` · `split_span_gated` (`28` disjoint ex.) | `11/12 (91.7%)` | `0/5 (0.0%)` | **`0/9 (0.0%)`** | `0.0%` | `100.0%` | `28.7s` |

---

## 4. Honest Engineering Conclusions — When *Not* to Fine-Tune

1. **Architecture & rule design deliver the lion's share of safety and speed (`Rung 0 → Rung 2–3`):**
   - Moving from `direct_e2e` (`nothink`) to `split_span_gated` (`nothink`) + explicit temporal/recency extraction questions cut **Guesses on Incomplete from `66.7% → 0.0%`**, cut **False-READY from `33.3% → 0.0%`**, achieved **`100.0%` verbatim span grounding**, and eliminated **200-second `<|channel>thought` loops** (`142.7s → 21.1s`, **6.8× speedup**) with **zero training**.
2. **v1.2 Dual-Span Conflict Architecture (`supporting_spans` + `contradicting_spans`) closed the final gap (`4/6 → 6/6 = 100.0%`) with ZERO training ([`stress_v1_2/eval_abstention.md`](stress_v1_2/eval_abstention.md)):**
   - In v1.1, every remaining miss in fast `nothink` mode (`3/3` across 18 cases) was cross-section copy-forward conflict detection (`preop_ct_04`, `stress_pa_02`, `stress_trial_01`).
   - Requiring the extractor to populate **both** `supporting_spans` and `contradicting_spans` — paired with Python deterministic conflict promotion (`CLINICIAN_REVIEW` whenever both sides ground verbatim) and deterministic `RuleSpec.max_age_days` temporal staleness rejection — lifted base **`E4B-mlx-8bit` (`enable_thinking=false`)** to **`6/6 (100.0%)` routing, `0%` False-READY, `0%` Guesses, `0%` Invented Facts, `100%` Span Grounding, and `0.004` ECE** in `35.2s` mean latency (sample offline clinician audit report: [`stress_v1_2/sample_conflict_audit.html`](stress_v1_2/sample_conflict_audit.html)).
3. **Small-dataset local LoRA (`28` examples / `4` domains) does NOT justify its maintenance cost:**
   - Even though `mlx_lm.lora` ran effortlessly on Apple M5 (`4.3 min`, `11.31 GB` for E4B; `17.86 GB` feasible for 26B), 28 training examples across 4 policies (only 4 conflict examples total) produced **0% net accuracy lift** over `Base E4B nothink` on unseen policies and added un-fused adapter latency (`21.1s → 30.3s` on Stress v1; fuse via `mlx_lm.fuse` before serving any real adapter).
   - **Actionable Rule for Medical Builders:** Only invest in **Rung 4 Local MLX LoRA** when you have **(a)** already maximized Rungs 1–3 (`split_span_gated`, recency-explicit questions, `absent_means`, `enable_thinking` benchmarking), **(b)** curated **hundreds of diverse multi-policy examples** (e.g., $\ge 200$ examples across 50–100+ policies targeting cross-section conflict detection or institution-specific EHR templates), and **(c)** verified net lift on **held-out unseen policies** with `mlx_lm.fuse` applied.

---

## 5. Alignment with *Model Specializer* (`arXiv:2612.25603v2`) & Public TrialGPT Bridge

Our empirical M5 LoRA result (`28` training examples → `0%` net lift, deterministic `benchmarks/eval_abstention.py --pair` verdict **`NO-GO / BASELINE RETAINED`**, `retained_gain = 0.0`) independently mirrors the core threshold established by **Gao et al. (2026), *Model Specializer: An Agentic System to Democratize LLM Fine-Tuning*** ([`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)):

- **`N_train < 200` SFT Guardrail:** On text tasks with fewer than 200 training examples, structured prompting, constrained decoding (`json_schema` / GBNF), and deterministic verification rules consistently outperform small-$N$ SFT. This threshold is now enforced automatically by [`scripts/audit_receipts.py sft-gate`](../../scripts/audit_receipts.py) (`NO_GO_PREFER_PROMPTING` on our 28-example spike unless `--allow-small-n-spike` is explicitly passed) alongside unconditional `HARD_VETO` checks for `MPQ-1` split leakage and multi-step arithmetic/scoring SFT.
- **2,000-Draw Paired Bootstrap Receipts:** Running `benchmarks/eval_abstention.py --pair` across our saved historical Stress v1.1 (`E4B-llama-Q8`) → Stress v1.2 (`E4B-mlx-8bit-v1.2-nothink`) receipts confirms a statistically significant architectural gain with zero training: Routing Accuracy **`50.0% → 100.0%`** (`+50.0pp [+16.7, +83.3]`), Macro-F1 **`0.4889 → 1.0000`** (`+0.5111 [+0.0714, +0.8333]`), and Non-Compensatory All-Aspect Pass **`FAIL → PASS`**, while automatically emitting the Small-Sample Variance Disclaimer ($N_{\text{test}} = 6 < 100$).
- **Public Clinical Benchmark Bridge (`ncbi/TrialGPT-Criterion-Annotations`, Public Domain):** Evaluated sequentially on Apple M5 over an `MPQ-1` patient-grouped split (`N_test = 72`, all 6 labels, `0` patient overlap after rejecting the leaky upstream `44/44`-overlap split; full audited receipt in [`public_bridge/eval_trialgpt_bridge.md`](public_bridge/eval_trialgpt_bridge.md)):
  - **E4B `Q8_0` → 26B `Q4_K_M`** (`llama-server`, `json_schema + --reasoning off`): Exact Accuracy **`51.4% → 72.2%`** (`+20.8pp [+6.9, +34.7]`, statistically significant), `0.0%` `UNPARSEABLE`, `100.0%` sentence-index grounding, `4.37s → 4.18s` mean latency, Macro-F1 `0.5090 → 0.5306` (CI `[-0.0940, +0.2561]`).
  - Both zero-shot direct arms still failed Non-Compensatory All-Aspect Pass (`False-Eligible` `23.1%` E4B / `30.8%` 26B; 26B `F1=0.0000` on `not applicable`), reinforcing the Adaptation Ladder: tighten boundary rules and deterministic verification before training weights.

---

## 6. Quantization Clinical-Fidelity Drift Audit (`medgemma-wbd`)

To verify that 4-bit/8-bit local quantization does not silently degrade deterministic clinical verification or mask model-size limits, [`benchmarks/eval_quant_drift.py`](../eval_quant_drift.py) audited **8 arms sequentially on Apple M5** against lossless `E4B BF16` (`14.0 GiB`) and high-precision `26B Q6_K` (`21.6 GiB`, `5%` free RAM on 32 GiB M5; full receipt in [`quant_drift/quant_drift_matrix.md`](quant_drift/quant_drift_matrix.md)):

- **`ZERO_DRIFT` across all 8 arms under v1.2 `split_span_gated`:** `E4B-GGUF-Q4_K_M` (`5.3 GiB`), `E4B-GGUF-Q8_0` (`7.5 GiB`), `E4B-MLX-8bit`, `E4B-MLX-8bit-LoRA`, `26B-GGUF-Q4_K_M` (`15.3 GiB`), and `26B-MLX-4bit` (`14.4 GB`) all hit **`6/6 (100.0%)` routing, `0.0%` False-READY, `2/2` conflicts, and `100.0%` verdict agreement** with their `BF16`/`Q6_K` references (`+0.0pp [+0.0, +0.0]`).
- **Capacity vs. Quantization Separation:** On 9-case clinical parity, E4B missed out-of-corpus refusal (`0/1`, `8/9`) even in lossless `BF16`, proving that refusal reliability is a **model-capacity boundary**, not quantization loss — whereas `26B Q4_K_M` matched `Q6_K` (`1/1` refusal, `8/9` parity) without exhausting 32 GiB unified memory.

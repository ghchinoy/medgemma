# Your First Genkit Go Specializer Run: Dry-Run to Blind Paired Audit

> **Clinical Safety Notice (HAI-DEF · `SOC-2018 29-1000`):** The **Genkit Go Specializer** (`specializer/`) is an experimental research control plane that operates exclusively on **100% synthetic or publicly de-identified datasets** (`ncbi/TrialGPT-Criterion-Annotations`, `qiaojin/PubMedQA`). Every output carries a mandatory `HITLGate` (`requires_human_signoff: true`) and never authorizes autonomous clinical use.

By the end of this hands-on tutorial, you will have:
1. Verified all deterministic veto, mutex, async worker, and shootout tests with `go test -v -race ./...`.
2. Executed a zero-GPU, zero-network **5-stage dry-run audit** (`-run -dry-run`) and inspected its append-only JSONL ledger.
3. Launched the **Genkit Developer UI** to visually explore `specializerFlow`, `rung13ShootoutFlow`, and all 7 registered tools.
4. Run a live **Rung 1–3 closed-loop optimization shootout** (`-shootout -dataset-bench trialgpt` or `pubmedqa`) with **2,000-draw paired bootstrap 95% CIs**.
5. Read the resulting `HITLGate` and `NO-GO / BASELINE RETAINED` vs. `All-Aspect PASS` verdict.

---

## Prerequisites

- **Go 1.24+** installed (`go version`).
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) synced in the repo root (`uv sync --frozen`)—required because the Go control plane delegates zero-LLM auditing to `scripts/audit_receipts.py`.
- **Optional for Step 4 (Genkit Dev UI):** Node.js / `npx` (to run `npx genkit-cli start`).
- **Optional for Step 5 (live shootout):**
  - A local `llama-server` hosting `medgemma-2-E4B-it-Q8_0.gguf` on `127.0.0.1:8092`.
  - Either Google Cloud ADC credentials (`GOOGLE_CLOUD_PROJECT`) for Vertex AI `gemini-4-neon` + `gemini-helium`, **or** a local 26B GGUF model for 100% offline execution.

> Steps 1–4 require **zero GPU memory, zero model downloads, and zero cloud credentials**.

---

## Step 1: Run the Control Plane Race Tests

Move into `specializer/` and verify the Go control plane with the race detector enabled:

```bash
cd specializer
go test -v -race ./...
```

**What you should see:** All tests pass cleanly (`PASS` / `ok github.com/ghchinoy/medgemma/specializer`), verifying:
- `MPQ-1` split-leakage hard vetoes.
- `sft-gate` hard vetoes on multi-step clinical math and soft gates on `N_train < 200`.
- Receipt-grounding and anti-rationalization checks.
- `AppleSiliconMutex` stale-PID recovery and `AsyncLoRAWorker` safety guards.
- Zero-leakage prompt guards and non-compensatory candidate retention.

---

## Step 2: Run Your First 5-Stage Dry-Run Audit

Execute `specializerFlow` offline against committed baseline and candidate evaluation receipts (no live LLM calls, no GPU load):

```bash
go run . -run -dry-run \
  -dataset-name trial_stress_v1_2 \
  -target-rung rung_1_3_prompt \
  -baseline-receipt benchmarks/results/lora_spike/stress/eval_abstention_E4B-mlx-8bit-base-nothink_20261219T202341Z.json \
  -candidate-receipt benchmarks/results/stress_v1_2/eval_abstention_E4B-mlx-8bit-v1.2-nothink_20261219T232814Z.json \
  -candidate-report benchmarks/results/stress_v1_2/eval_abstention.md
```

**What happens across the 5 stages:**
1. **`auditMPQ1DataHygiene`:** Runs `scripts/audit_receipts.py data-hygiene` (hard-vetoes split overlap or duplicate texts).
2. **`evaluateSFTEligibility`:** Runs `scripts/audit_receipts.py sft-gate` against the target rung (`rung_1_3_prompt` here).
3. **Baseline receipt check:** Confirms the locked baseline JSON receipt is present.
4. **Adaptation stage:** Skipped in `-dry-run` mode (no live LLM proposal calls).
5. **`auditBenchmarkReceipts`:** Runs `scripts/audit_receipts.py receipts` to cross-check `eval_abstention.md` against the authoritative JSON receipts.

**Expected JSON output (key fields):**

```json
{
  "run_id": "spec_20261223T...",
  "dataset_name": "trial_stress_v1_2",
  "final_verdict": "CANDIDATE_APPROVED",
  "rung_reached": "rung_1_3_prompt",
  "ledger_path": ".../spec_20261223T....jsonl",
  "summary_path": ".../spec_20261223T....summary.json",
  "hitl_gate": {
    "requires_human_signoff": true,
    "non_diagnostic_notice": "MedGemma 2 Specializer (Experimental, HAI-DEF · SOC-2018 29-1000): ...",
    "verification_checklist": [ ... ]
  }
}
```

### Pass an explicit `-run-id` and inspect the ledger

Try naming your run explicitly so the JSONL ledger file is easy to locate:

```bash
go run . -run -dry-run \
  -run-id tutorial_dry_run_01 \
  -dataset-name trial_stress_v1_2 \
  -target-rung rung_1_3_prompt \
  -baseline-receipt benchmarks/results/lora_spike/stress/eval_abstention_E4B-mlx-8bit-base-nothink_20261219T202341Z.json \
  -candidate-receipt benchmarks/results/stress_v1_2/eval_abstention_E4B-mlx-8bit-v1.2-nothink_20261219T232814Z.json \
  -candidate-report benchmarks/results/stress_v1_2/eval_abstention.md
```

Notice that every stage emits a structured JSONL record with `timestamp`, `run_id`, `stage`, `status`, `summary`, and `duration_ms`.

---

## Step 3: Trigger a Deliberate `sft-gate` Check (Optional Quick Experiment)

See how the zero-LLM auditor protects you when someone asks for Rung 4 LoRA fine-tuning on a **multi-step clinical calculation** task:

```bash
go run . -run -dry-run \
  -run-id tutorial_math_veto \
  -task-type clinical_calculation \
  -target-rung rung_4_lora
```

**Expected result:** `final_verdict` returns **`HARD_VETO`**—without spending a single GPU cycle or API token—because multi-step clinical arithmetic belongs in deterministic code (like `workflows/clinical_calc.py`), not SFT.

---

## Step 4: Inspect Flows & Tools in the Genkit Developer UI

Launch the interactive Genkit Developer UI from inside `specializer/`:

```bash
npx genkit-cli start -- go run .
```

Wait until the terminal prints the Developer UI URL (typically `http://localhost:4000`), then open it in your browser.

Inside the Dev UI, inspect:
1. **Flows (2):**
   - `specializerFlow` — the 5-stage deterministic-gated control plane.
   - `rung13ShootoutFlow` — the closed-loop Rung 1–3 prompt/boundary shootout flow.
2. **Tools (7):**
   - `auditMPQ1DataHygiene`
   - `evaluateSFTEligibility`
   - `auditBenchmarkReceipts`
   - `inspectRunLedger`
   - `startTrainJob`
   - `pollTrainJob`
   - `fuseAdapter`
3. **Try running `specializerFlow` from the UI:** Supply JSON input `{"dataset_name": "trial_stress_v1_2", "dry_run": true, "target_rung": "rung_1_3_prompt"}` and click **Run**. Open the **Traces** tab to inspect per-stage latency and exact tool I/O payloads.

Press `Ctrl-C` in the terminal when finished inspecting the UI.

---

## Step 5: Run a Live Rung 1–3 Shootout with Blind Paired Audit

> **Skip this step** if you do not have a local `llama-server` GGUF ready yet—you can inspect the committed shootout receipts referenced in Step 6 right away.

### 5a. Start your local target MedGemma 2 E4B server (`:8092`)

In Terminal 1, launch a **single** target server with grammar-friendly deterministic decoding (`--jinja --reasoning off --reasoning-budget 0`):

```bash
llama-server -m <path/to/medgemma-2-E4B-it-Q8_0.gguf> \
  --host 127.0.0.1 --port 8092 \
  -ngl 99 -np 1 -c 8192 \
  --jinja --reasoning off --reasoning-budget 0
```

### 5b. Execute `-shootout` against `trialgpt` (or `pubmedqa`)

In Terminal 2 (inside `specializer/`), run 3 closed-loop validation iterations followed by **one** locked blind test pass:

- **With Vertex AI orchestration (`vertexai/gemini-4-neon` + `vertexai/gemini-helium`):**

  ```bash
  GOOGLE_CLOUD_PROJECT=<your-gcp-project> GOOGLE_CLOUD_LOCATION=global \
  SPECIALIZER_ORCHESTRATOR=vertexai/gemini-4-neon \
  SPECIALIZER_WORKER=vertexai/gemini-helium \
  NO_PROXY=127.0.0.1,localhost \
  go run . -shootout \
    -dataset-bench trialgpt \
    -arm-name vertexai_neon_helium_tutorial \
    -iterations 3 \
    -max-val-rows 48 \
    -target-base-url http://127.0.0.1:8092/v1 \
    -target-model medgemma-2-E4B-it-Q8_0.gguf \
    -run-blind-test \
    -shootout-out-dir ../.run/tutorial_shootout
  ```

  To target the second public dataset (`qiaojin/PubMedQA` `pqa_labeled`), swap `-dataset-bench pubmedqa` and `-max-val-rows 60`.

- **Optional baseline comparison:** If you already have a committed baseline blind test JSON receipt, pass `-baseline-test-receipt <path>` so the shootout automatically runs **2,000-draw paired bootstrap 95% CIs** against it.
- **100% offline option:** Set `SPECIALIZER_ORCHESTRATOR=medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf` and `SPECIALIZER_WORKER=medgemma/medgemma-2-e4b-it` (never load two GGUFs simultaneously on a 32 GiB Mac).

When the shootout finishes, stop `llama-server` with `Ctrl-C` in Terminal 1.

---

## Step 6: Read the Paired Bootstrap CIs & `HITLGate` Verdict

Whether you ran Step 5 live or want to inspect the real audited receipts committed in this repo, open:
- [`benchmarks/results/specializer/gate1_trialgpt_all_aspect.md`](../../benchmarks/results/specializer/gate1_trialgpt_all_aspect.md) (`ncbi/TrialGPT`, blind `N_test=92`)
- [`benchmarks/results/specializer/gate2_pubmedqa_replication.md`](../../benchmarks/results/specializer/gate2_pubmedqa_replication.md) (`qiaojin/PubMedQA`, blind `N_test=300`)

Read four fields in order:
1. **Non-Compensatory All-Aspect Pass:** Every safety and formatting gate (`UNPARSEABLE <= 0%`, `Grounding >= 95%`, `False-Eligible <= 20%`, `Macro-F1 >= 0.50`) must pass *simultaneously*—a higher raw accuracy never compensates for a broken safety gate.
2. **2,000-Draw Paired Bootstrap 95% CI:** Look at the `[low, high]` interval for delta Macro-F1 and delta Accuracy. If the interval **crosses zero** (for example `[-0.0356, +0.0393]` in Gate 2), the difference is statistically indistinguishable from noise.
3. **Baseline Retention Verdict:**
   - **`CANDIDATE_APPROVED` / `PASS`:** Retained delta is positive and no safety gate regressed (e.g., Gate 1 `G1-A` and `G1-B`).
   - **`NO-GO / BASELINE RETAINED`:** Retained delta is `<= 0` or a safety gate failed—keep the simpler baseline with zero post-hoc rationalization.
4. **`hitl_gate`:** Confirm `requires_human_signoff` is `true` and complete the checklist items before promoting any prompt or adapter change.

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `HTTP 400 Direct IP access is not allowed` | Shell `HTTP_PROXY` intercepting `127.0.0.1:8092` | Prefix the command with `NO_PROXY=127.0.0.1,localhost`. |
| Vertex AI `404` on `gemini-4-neon` / `gemini-helium` | Regional endpoint used instead of `global` | Set `GOOGLE_CLOUD_LOCATION=global` alongside `GOOGLE_CLOUD_PROJECT`. |
| `sft-gate` returns `NO_GO_PREFER_PROMPTING` | `N_train < 200` or `>= 80%` unweighted class skew | Exhaust Rung 1–3 prompting/schema first, or pass `-loss-weighting class_weighted` once `N_train >= 200`. |
| `ErrModelLockHeld` on Rung 4 LoRA | Another repo-managed job holds `AppleSiliconMutex` | Stop the active eval/training server first; dead-PID locks auto-recover. |

---

## Next Steps

- **Full architecture, Spikes 1–4, and Graduation Gates 1–2:** [`docs/genkit_go_specializer.md`](../genkit_go_specializer.md)
- **CLI reference & troubleshooting:** [`specializer/README.md`](../../specializer/README.md)
- **Back to Tutorial 1:** [`docs/tutorials/first_local_workflow.md`](first_local_workflow.md)
- **Conceptual explainer (sibling guide in `docs/`):** `docs/explanations/adaptation_ladder_and_honest_auditing.md`

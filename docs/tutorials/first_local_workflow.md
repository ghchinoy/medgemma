# Your First Local MedGemma 2 Clinical Checklist in 15 Minutes

> **Clinical Safety Notice (HAI-DEF · `SOC-2018 29-1000`):** This tutorial uses **100% synthetic, zero-PHI** clinic notes and a synthetic Medicare-style research checklist (`L-SYNTH-001`). MedGemma 2 outputs support pre-submission readiness review only—they are **non-diagnostic** and require explicit clinician-in-the-loop (`HITLGate`) verification before any real-world action.

By the end of this hands-on tutorial, you will have:
1. Verified your Mac's Apple Silicon RAM, local runtimes, and Hugging Face HAI-DEF gated access.
2. Started a local **MedGemma 2 E4B** server on `127.0.0.1:9379` using LiteRT-LM (`~3.2 GB` RAM).
3. Run the Split Neuro-Symbolic verification engine (`workflows/extract_verify.py`) on a synthetic **Prior Authorization: Lumbar Spine MRI** note.
4. Opened a standalone, offline-safe **HTML clinician audit report** with verbatim chart highlights, policy quotes, and an interactive HITL checklist—and cleanly stopped the local server.

---

## Prerequisites

- An Apple Silicon Mac (`8 GiB+` unified RAM; `16–32 GiB+` gives extra headroom).
- [`uv`](https://docs.astral.sh/uv/) and Python 3.11+ installed, plus `litert-lm >= 0.20.1` (`uv tool install litert-lm` or `uv tool upgrade litert-lm`).
- A free [Hugging Face](https://huggingface.co/) account with accepted **HAI-DEF Terms of Use** for:
  - [`google/medgemma-2-E4B-it`](https://huggingface.co/google/medgemma-2-E4B-it)
  - [`litert-community/medgemma-2-e4b-it-litert-lm`](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm)
- Terminal access inside a cloned copy of this repository with dependencies synced (`uv sync --frozen`).

> **Tip:** If you are new to setting up local runtimes, check [`skills/medgemma-setup/SKILL.md`](../../skills/medgemma-setup/SKILL.md) after finishing this walkthrough.

---

## Step 1: Authenticate with Hugging Face

Log in once so `preflight.py` and `make pull-e4b` can verify and download the gated HAI-DEF weights:

```bash
uvx hf auth login
```

Paste your read-only Hugging Face token when prompted (never commit or paste tokens into repo files or issues).

---

## Step 2: Run Preflight & Get Your Hardware Recommendation

Run the repository's hardware probe and runtime recommender:

```bash
uv run python scripts/preflight.py --recommend --modality multimodal --need-tools
```

*(Shortcut: `make preflight` runs the exact same command.)*

**What you should see:**
- A **MedGemma 2 Local Preflight Report** table checking `Hardware & RAM`, `memory_pressure`, `Competing servers`, installed CLIs (`litert-lm`, `llama-server`, `mlx_lm`, `uv`), and `HF Auth` / gated repo access.
- A **Hardware-Aware Runtime Recommendation** panel showing `Memory Safety: GO` (or `WARN`), your recommended primary runtime, expected RAM footprint, and operational advisories—including `max_tokens >= 1024` and `HF_HUB_DISABLE_XET=1`.

Verify that:
- `HF Auth` and `litert-community/medgemma-2-e4b-it-litert-lm` show `PASS`.
- `litert-lm` shows `PASS` at version `>= 0.20.1` (`0.15.0` fails on Gemma 4 Metal ops).
- `Competing servers` shows `PASS` (`None running`).

---

## Step 3: Download & Import MedGemma 2 E4B

Download the `.litertlm` package (~4.7 GB) and import it under the local alias `medgemma-2-e4b-it`:

```bash
make pull-e4b
```

Under the hood, `make pull-e4b` sets `HF_HUB_DISABLE_XET=1` (preventing macOS signed-URL expiration on >5 GB downloads) and runs `litert-lm import` into your local LiteRT-LM cache—no weight blobs are placed in git.

> **One-time download:** On subsequent sessions you can skip straight to Step 4.

---

## Step 4: Start the Local E4B Server & Confirm Readiness

Launch the managed OpenAI-compatible local server on `127.0.0.1:9379`:

```bash
make start-e4b
```

Wait a few seconds for the readiness poll to print:

```text
Starting litert-lm serve on 127.0.0.1:9379...
Ready: http://127.0.0.1:9379/v1 (PID 12345, model=medgemma-2-e4b-it)
```

Confirm the server is healthy and check your Mac's live memory pressure:

```bash
make status
```

**Expected output:**

```text
Managed server: RUNNING (PID 12345, runtime=litert-lm)
Endpoint:       http://127.0.0.1:9379/v1 (model=medgemma-2-e4b-it)
{"object":"list","data":[{"id":"medgemma-2-e4b-it",...}]}
System-wide memory free percentage: 68%
```

*(Note: `make start-e4b` writes `.run/medgemma.pid` and `.run/medgemma.env` so `make status` and `make stop` manage only this repo's server process.)*

---

## Step 5: Run Your First Clinical Checklist & Generate the HTML Audit Report

Now run `workflows/extract_verify.py` against the built-in synthetic clinic note and the declarative Prior Authorization checklist pack [`workflows/fixtures/checklists/prior_auth_lumbar_mri.json`](../../workflows/fixtures/checklists/prior_auth_lumbar_mri.json):

```bash
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
uv run python workflows/extract_verify.py \
  --base-url http://127.0.0.1:9379/v1 \
  --model medgemma-2-e4b-it \
  --checklist workflows/fixtures/checklists/prior_auth_lumbar_mri.json \
  --max-tokens 2048 \
  --html-report .run/lumbar_mri_audit.html
```

Why those flags?
- `NO_PROXY=127.0.0.1,localhost` bypasses shell HTTP proxies that can block loopback calls.
- `--max-tokens 2048` gives Gemma 4 / MedGemma 2 `<|channel>thought` reasoning room to finish before emitting the JSON facts array.
- `--html-report .run/lumbar_mri_audit.html` writes a zero-dependency, single-file offline audit report inside gitignored `.run/`.

**What you should see on stdout (JSON excerpt):**

```json
{
  "pack_id": "prior_auth_lumbar_mri_v1",
  "title": "Prior Authorization Readiness: Outpatient Lumbar Spine MRI (Synthetic LCD)",
  "domain": "prior_auth",
  "decision": "READY",
  "span_gate_enforced": true,
  "missing_criteria": [],
  "failed_criteria": [],
  "conflicting_criteria": [],
  "ungrounded_spans": [],
  "criterion_audits": [
    {
      "criterion_id": "radicular_symptoms",
      "raw_status": "present",
      "effective_status": "present",
      "outcome": "PASSED",
      "span_check": {
        "grounded": true,
        "match_type": "exact"
      }
    }
  ],
  "hitl_gate": {
    "requires_clinician_signoff": true
  }
}
```

The command typically completes in under 15 seconds on Apple Silicon (`M`-series GPU).

---

## Step 6: Inspect the Offline Clinician Audit Report

Open the generated HTML report in your default browser:

```bash
open .run/lumbar_mri_audit.html
```

Walk through the two-panel clinician view:
1. **Header badge & notice:** Shows the deterministic triage routing badge (`READY`, `MISSING_REQUIRED_FACTS`, `CRITERIA_NOT_MET`, or `CLINICIAN_REVIEW`) and the HAI-DEF non-diagnostic disclaimer.
2. **Left panel (source chart):** Displays the synthetic note with inline `<mark>` highlights for every deterministically grounded verbatim span—color-coded by outcome (`PASSED`, `FAILED`, `CONFLICT`, `MISSING`).
3. **Right panel (policy criteria):** Lists all four criteria from `prior_auth_lumbar_mri_v1`—`radicular_symptoms`, `conservative_therapy_weeks`, `physical_exam_documented`, and `acute_cauda_equina_exclusion`—with word-for-word `policy_quote` text, extracted values, span-gate verification badges, and the explicit **HITL clinician verification checklist**.

Want to see what a **conflicting chart** looks like in the same renderer? Open the committed sample report:

```bash
open benchmarks/results/stress_v1_2/sample_conflict_audit.html
```

---

## Step 7: Try a Custom Synthetic Note (Test Abstention Yourself)

Create a quick synthetic note inside `.run/` that **omits** the physical exam and run the checklist again:

```bash
cat <<'EOF' > .run/incomplete_lumbar_note.txt
SYNTHETIC CLINIC NOTE: 58-year-old adult with 3 months of low back pain radiating
down the right posterior thigh. Completed 8 weeks of outpatient physical therapy
and scheduled naproxen without meaningful relief. Patient explicitly denies saddle
anesthesia and denies any bowel or bladder incontinence.
EOF

NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
uv run python workflows/extract_verify.py \
  --base-url http://127.0.0.1:9379/v1 \
  --model medgemma-2-e4b-it \
  --checklist workflows/fixtures/checklists/prior_auth_lumbar_mri.json \
  --chart-file .run/incomplete_lumbar_note.txt \
  --max-tokens 2048 \
  --html-report .run/lumbar_mri_incomplete.html
```

Open `.run/lumbar_mri_incomplete.html` and notice how `physical_exam_documented` routes to `MISSING` and the overall deterministic verdict switches from `READY` to **`MISSING_REQUIRED_FACTS`** instead of guessing a physical exam finding.

---

## Step 8: Cleanly Stop the Managed Server

Free your Mac's unified RAM when you finish:

```bash
make stop
```

**Expected output:**

```text
Stopped managed MedGemma server (PID 12345).
```

---

## Troubleshooting

- **`make start-e4b` times out:** Inspect `.run/medgemma.log`. If another process holds `:9379`, stop it or override the port with `make start-e4b E4B_PORT=9380` (and pass `--base-url http://127.0.0.1:9380/v1` to `extract_verify.py`).
- **`HTTP 400` or proxy errors on loopback:** Confirm `NO_PROXY=127.0.0.1,localhost` is set in the command calling `127.0.0.1`.
- **Truncated JSON / `PARSE_ERROR`:** Keep `--max-tokens 2048` (or higher for long charts). When using `llama-server` GGUF builds instead of `litert-lm`, add `--json-schema --no-thinking` to `extract_verify.py` and launch `llama-server` with `--jinja --reasoning off --reasoning-budget 0`.

---

## Next Steps

- **Run all 3 tool-calling workflows** (`clinical_calc`, `guideline_rag`, `ehr_summary`): restart with `make start-e4b` and run `make workflows`.
- **Explore the other built-in checklists** under `workflows/fixtures/checklists/` (`preop_iv_contrast.json`, `referral_pulm_cxr_intake.json`, `trial_prescreen_hfpef.json`) and read [`docs/clinical_patterns.md`](../clinical_patterns.md).
- **Try the Genkit Go Specializer:** Continue to Tutorial 2 (`docs/tutorials/first_specializer_run.md`) to run deterministic audits, inspect Genkit Dev UI traces, and execute blind paired benchmarks.
- **Deeper conceptual & recipe docs (sibling guides in `docs/`):**
  - Why split extraction from deterministic verification: `docs/explanations/why_split_extract_verify.md`
  - Authoring a custom declarative checklist pack: `docs/how-to/author_custom_checklist_pack.md`
  - Choosing runtimes and quantizations across Mac RAM tiers: `docs/how-to/choose_runtime_and_quantization.md`

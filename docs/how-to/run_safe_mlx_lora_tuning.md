# How to Run Early-Stopped, Class-Weighted MLX LoRA Tuning Safely on Apple Silicon

> **HAI-DEF Non-Diagnostic Notice (`SOC-2018 29-1000`):** Fine-tuned adapters produced by this workflow are research-only clinical extraction aids requiring explicit clinician-in-the-loop (`HITLGate`) verification. Use **100% synthetic or de-identified public datasets** (zero real PHI). Keep raw datasets, checkpoints, and fused weights outside git under `.run/`.

**Goal:** Run a safe, crash-resumable, early-stopped, `class_weighted` MLX LoRA fine-tune (`mlx_lm.lora` → `mlx_lm.fuse`) on Apple Silicon **without** data leakage, NaN silent failures, RAM contention, or overtraining regressions.

**Prerequisites:**
- Exhausted **Adaptation Ladder Rungs 1–3** first (`split_span_gated` v1.2, `json_schema` / GBNF, thinking bounds, deterministic `absent_means` / `max_age_days`, and E4B → 26B step-up).
- Apple Silicon Mac with `mlx_lm` installed and `uv` available.
- Clean 3-way `MPQ-1` split (`train.jsonl`, `valid.jsonl`, `test.jsonl`) keyed by entity/patient/pack ID.

---

## 1. Verify `MPQ-1` 3-Way Split Hygiene & `sft-gate` Eligibility

Never start LoRA training until both deterministic auditors in [`scripts/audit_receipts.py`](../../scripts/audit_receipts.py) pass:

```bash
# 1. Verify zero entity/patient/pack leakage and zero cross-split duplicate texts
uv run python scripts/audit_receipts.py data-hygiene \
  --split train=.run/my_data/train.jsonl \
  --split val=.run/my_data/valid.jsonl \
  --split test=.run/my_data/test.jsonl \
  --group-key patient_id \
  --text-key chart_text

# 2. Verify SFT eligibility (N_train >= 200, task family, class skew)
uv run python scripts/audit_receipts.py sft-gate \
  --dataset benchmarks/cases/lora_train_disjoint_v1.json \
  --loss-weighting class_weighted \
  --task-type clinical_extraction
```

### `sft-gate` Rules (`scripts/audit_receipts.py`)
| Gate Condition | Verdict | Required Action |
| :--- | :--- | :--- |
| `MPQ-1` split leakage (overlapping entity ID or duplicate normalized text across splits) | `HARD_VETO` | Stop. Rebuild disjoint splits via `prepare_grouped_splits()` in `benchmarks/eval_stats.py`. |
| `task_type` in `multi_step_math`, `clinical_calculation`, `arithmetic` | `HARD_VETO` | Stop. Use deterministic Python/Go tool calls instead of SFT. |
| `N_train < 200` | `NO_GO_PREFER_PROMPTING` | Prefer Rungs 1–3 (`json_schema` + boundary rules) or expand corpus to `>= 200` diverse examples. |
| Majority class `>= 80%` with `--loss-weighting unweighted` | `NO_GO_PREFER_PROMPTING` | Switch to `--loss-weighting class_weighted` (deterministic minority oversampling inside `train.jsonl` only). |

---

## 2. Check Host Memory & Enforce Single-Model-Owner Locking

Unified RAM contention on Apple Silicon invalidates telemetry and risks OOM kills. Before launching training:

```bash
# Check free unified RAM percentage (aim for >= 25% free before starting)
memory_pressure -Q

# Check for competing local inference or training servers
pgrep -fl "TurboFieldfare|llama-server|mlx_lm|serve_local_mlx|litert-lm|diffgemma|LocalMgr"
```

When driving training through the graduated Genkit Go Specializer ([`specializer/`](../../specializer/)), [`AppleSiliconMutex`](../../specializer/mutex.go) automatically enforces an atomic `O_EXCL` PID lockfile with stale-PID recovery, `memory_pressure -Q` checks, and repo-scoped teardown. When running [`scripts/mlx_lora_worker.py`](../../scripts/mlx_lora_worker.py) directly from the shell, verify manually that **no other model** is resident in Metal RAM.

---

## 3. Run Early-Stopped, Class-Weighted Training (Avoiding the `--mask-prompt` NaN Trap)

> **Critical Trap (`--mask-prompt` Silent Exit-0 NaN):** During M5 validation ([`docs/genkit_go_specializer.md`](../genkit_go_specializer.md)), setting `--max-seq-length 1024` with `--mask-prompt` truncated long prompts past the assistant completion, producing `Trained Tokens 0` and `Train loss nan` with exit code `0`. [`scripts/mlx_lora_worker.py`](../../scripts/mlx_lora_worker.py) **always enforces `--max-seq-length 1536` by default** and hard-fails (`returncode = 2`) if `nan` or `Trained Tokens 0` appears in `train.log`.

### Launch Training (`scripts/mlx_lora_worker.py train`)

Start with a quick `--dry-run` if testing pipeline wiring, then run the live Apple Silicon fine-tune with early stopping (`50`–`80` iterations):

```bash
HF_HUB_DISABLE_XET=1 uv run python scripts/mlx_lora_worker.py train \
  --job-id lora_run_01 \
  --job-dir .run/lora_run_01 \
  --model nativ-community/medgemma-2-E4B-it-8bit \
  --data-dir .run/my_data \
  --iters 60 \
  --num-layers 8 \
  --lr 3e-5 \
  --max-seq-length 1536 \
  --save-every 20 \
  --val-batches 4 \
  --seed 42 \
  --loss-weighting class_weighted \
  --label-key label
```

**Why these defaults matter:**
- `--loss-weighting class_weighted`: Applies deterministic seeded minority oversampling (capped at `max_oversample_factor = 4`) **strictly inside `train.jsonl`**. `valid.jsonl` and `test.jsonl` are copied verbatim to preserve clean evaluation distributions. Check `.run/lora_run_01/prepared_data/weighting_manifest.json` to inspect before/after counts.
- `--max-seq-length 1536`: Prevents `--mask-prompt` truncation of assistant completion tokens. Raise higher if your prompts plus completions exceed `1536` tokens.
- `--iters 50`–`80` (early stopping): On blind `ncbi/TrialGPT` (`N_test = 92`), `50` iters (`G1-B`) cleared full **All-Aspect Pass** (`62.0%` acc, `0.5124` Macro-F1, `13.5%` False-Eligible, `0.0%` `UNPARSEABLE`, `229.0s`), whereas `100` iters (`G1-C`) regressed to `FAIL` (`0.4218` Macro-F1, `46.7%` acc) ([`gate1_trialgpt_all_aspect.md`](../../benchmarks/results/specializer/gate1_trialgpt_all_aspect.md)). On `PubMedQA` (`N_test = 300`, `N_train = 600`), `80` iters completed in `201.3s` (`11.417 GB` peak RAM) and cleanly surfaced a non-significant `+1.00pp [-2.33, +4.00]` delta, triggering an honest `NO-GO / ESCALATE` ([`gate2_pubmedqa_replication.md`](../../benchmarks/results/specializer/gate2_pubmedqa_replication.md)).
- `--save-every 20`: Writes periodic `*_adapters.safetensors` checkpoints so an interrupted run can resume via `--resume-adapter-file .run/lora_run_01/adapters/0000020_adapters.safetensors`.

> **Note:** Verify `.run/lora_run_01/status.json` reports `"status": "COMPLETED"` and `"nan_or_zero_tokens_detected": false`. Check `memory_pressure_min_pct` in the same file.

---

## 4. Fuse the Real Adapter via `mlx_lm.fuse`

Always evaluate **fused** weights produced by `mlx_lm.fuse` (never rely on unfused adapter approximations):

```bash
uv run python scripts/mlx_lora_worker.py fuse \
  --job-id lora_run_01_fuse \
  --job-dir .run/lora_run_01 \
  --model nativ-community/medgemma-2-E4B-it-8bit \
  --adapter-dir .run/lora_run_01/adapters \
  --save-path .run/lora_run_01/fused_model
```

On Apple M5 (`32 GiB`), `E4B 8-bit` fusion completed in **`7.51s`** in Gate 2 (`5.91s` in Spike 3).

---

## 5. Evaluate Blind, Audit Receipts & Clean Up Temporary Fused Weights

1. **Run a single blind held-out evaluation** against `test.jsonl` (using `benchmarks/eval_abstention.py --pair` or your runner) with **2,000-draw paired bootstrap 95% CIs**.
2. **Audit your Markdown summary** against the authoritative JSON receipts:
   ```bash
   uv run python scripts/audit_receipts.py receipts \
     --report .run/lora_run_01/report.md \
     --receipts .run/lora_run_01/baseline.json .run/lora_run_01/candidate.json \
     --paired-json .run/lora_run_01/paired.json
   ```
   If the paired 95% CI straddles `0` or any safety gate fails, declare **`NO-GO / BASELINE RETAINED`** — never promote a candidate on point estimates alone.
3. **Delete temporary fused weights post-eval** to reclaim ~8 GB disk per run and verify no orphan processes remain:
   ```bash
   rm -rf .run/lora_run_01/fused_model
   pgrep -fl "mlx_lm" || echo "ZERO_ORPHAN_MLX_PIDS"
   memory_pressure -Q
   ```

---

## Related Guides
- [`scripts/mlx_lora_worker.py`](../../scripts/mlx_lora_worker.py) — Async worker source (`train` & `fuse`)
- [`docs/genkit_go_specializer.md`](../genkit_go_specializer.md) — Full Genkit Go Specializer architecture and empirical scorecard
- [`benchmarks/results/specializer/gate1_trialgpt_all_aspect.md`](../../benchmarks/results/specializer/gate1_trialgpt_all_aspect.md) — Gate 1 `50`-iter vs `100`-iter early-stopping evidence
- [`benchmarks/results/specializer/gate2_pubmedqa_replication.md`](../../benchmarks/results/specializer/gate2_pubmedqa_replication.md) — Gate 2 `N_test=300` replication & honest `NO-GO / ESCALATE`

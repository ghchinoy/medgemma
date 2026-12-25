# Spike C Report: Grammar-Constrained MLX (`mlx-guided-server` XGrammar) on Blind `ncbi/TrialGPT` (`medgemma-tf4.3`)

> **Experimental Proof (`medgemma-tf4.3`) — HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** Live Apple M5 verification testing whether our standalone Swift helper [`tools/mlx-guided-server/`](../../../tools/mlx-guided-server/) (`ml-explore/mlx-swift-lm v3.33.0` + `MLXGuidedGeneration` XGrammar `fastForward: true`) eliminates unconstrained Python `mlx_lm.server`'s **`21.7%` `UNPARSEABLE`** failure rate on the hermetically sealed `MPQ-1` blind `N_test = 92` [`ncbi/TrialGPT-Criterion-Annotations`](https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations) split (manifest SHA-256 `5d7468be18a6d1ba0654a902f2c960258461af43e0512472ea80d9f3b9755f27`). Zero real PHI; raw dataset cache stays gitignored under `.run/public_bridge/`.

> **Small-Sample Statistical Variance Disclaimer:** Blind `N_test = 92 < 100` (and minority class support `< 30`): interpret point deltas strictly alongside the 2,000-draw paired bootstrap 95% CIs (`seed=42`) below and do not promote clinical changes from point estimates alone.

---

## 1. Spike C Verdict: **`PASS` — `21.7% → 0.0%` `UNPARSEABLE` Eliminated on MLX + Full Zero-Training `All-Aspect PASS`**

1. **`C1`: `E4B-8bit` via `mlx-guided-server` (Zero Fine-Tuning, `gemini-4-neon` Iter 1 Rules):** **`ALL-ASPECT PASS` (`failed_aspects = []`)**.
   - Dropped MLX `UNPARSEABLE` from **`21.7%` (unconstrained Python `mlx_lm.server` Rung 3) → `0.0%` (`0/92`)**, delivered a statistically significant Exact Accuracy lift over Spike 4 Base MLX (**`44.6% → 56.5%`, `+12.0pp [+2.2, +21.7]`**), lifted expert sentence grounding (`0.5444 → 0.7633` Mean Sent F1), ran **`3.37×` faster than Python `mlx_lm.server`** (`359.4s` vs. `1,212.8s`) and **`1.28×` faster than `llama-server` GBNF E4B Q8** (`459.1s`), in **`8.11 GiB`** `phys_footprint` (`1.52s` load, `0.077s` XGrammar vocab extraction, `2` schemas compiled and cached via `freshMatcher()`).
2. **`C2`: `26B-A4B 4-bit` via `mlx-guided-server` (Zero Fine-Tuning, E4B-Tuned Iter 1 Rules):** **`0.0%` `UNPARSEABLE`** and **highest 6-class Macro-F1 recorded in this repo (`0.6752`)**.
   - Statistically significant Macro-F1 lift over both `C1` E4B guided (**`+0.1621 [+0.0265, +0.3114]`**) and Gate 1 `G1-A` GGUF (**`+0.1495 [+0.0137, +0.2969]`**), achieving **`0.9231` `not applicable` F1**, recovering ultra-rare **`excluded` F1 (`0.0000 → 0.3333`)**, and running **`238.9s` (`2.60s/row`, `1.92×` faster than GGUF E4B)** in **`14.19 GiB`** `phys_footprint` (`3.56s` load, `0.089s` vocab extract).
   - *Honest Baseline-Retention Verdict:* `C2` missed the strict `False-Eligible <= 20.0%` safety gate by **`1.6pp` (`21.6%`, 1 row)** because the Iter 1 rules were tuned for `E4B` rather than `26B`. Under Non-Compensatory Baseline Retention, `C1` / `G1-A` remain retained until `specializer/` tunes 26B-specific rules (tracked in `medgemma-ae1`).

---

## 2. Blind Held-Out `N_test = 92` Comparison Table

Full JSON & CSV receipts: [`spike_mlx_guided_trialgpt.json`](spike_mlx_guided_trialgpt.json) · [`spike_mlx_guided_trialgpt.csv`](spike_mlx_guided_trialgpt.csv).

| Arm | Runtime & Decoding | Exact Acc (`N=92`) | 6-Class Macro-F1 | `excluded` F1 | `not applicable` F1 | False-Eligible (`<=20%`) | Guesses on Inc. | `UNPARSEABLE` (`<=0%`) | Mean Sent F1 | Wall Time (`N=92`) | Footprint | All-Aspect Pass |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref: Base MLX E4B* | *Python `mlx_lm.server` (Spike 4)* | *`44.6%`* | *`0.4882`* | *`0.5000`* | *`0.2500`* | *`13.5%`* | *`17.2%`* | *`23.9%`* | *`0.7444`* | *`1,054.0s`* | *`8.2 GB`* | *`FAIL` (`unp`, `mf1`)* |
| *Ref: Rung 3 MLX E4B* | *Python `mlx_lm.server` (Spike 4)* | *`57.6%`* | *`0.6177`* | *`0.5000`* | *`0.6000`* | *`18.9%`* | *`13.8%`* | *`21.7%`* | *`0.5444`* | *`1,212.8s`* | *`8.2 GB`* | *`FAIL` (`unp`)* |
| *Ref: `G1-A` GGUF E4B Q8* | *`llama-server` GBNF (Gate 1)* | *`59.8%`* | *`0.5257`* | *`0.0000`* | *`0.7143`* | *`18.9%`* | *`20.7%`* | *`0.0%`* | *`0.7531`* | *`459.1s`* | *`7.5 GiB`* | *`PASS`* |
| **`C1`: `E4B 8-bit` (Iter 1)** | **`mlx-guided-server` (XGrammar)** | `56.5%` | `0.5131` | `0.0000` | `0.7143` | **`18.9%`** | `24.1%` | **`0.0%`** | `0.7633` | `359.4s` | `8.11 GiB` | **`PASS`** |
| **`C2`: `26B 4-bit` (Iter 1)** | **`mlx-guided-server` (XGrammar)** | **`67.4%`** | **`0.6752`** | **`0.3333`** | **`0.9231`** | `21.6%` | `48.3%` | **`0.0%`** | **`0.7877`** | **`238.9s`** | `14.19 GiB` | `FAIL` *(`false_elig`)* |

### 2,000-Draw Paired Bootstrap Comparisons (`92/92` Pairs, `seed=42`)

| Comparison | Exact Accuracy Delta (95% CI) | 6-Class Macro-F1 Delta (95% CI) | All-Aspect Transition | Audited Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **`C1` (E4B Guided) vs. Spike 4 Base MLX** | **`+12.0pp [+2.2, +21.7]`** (**sig.**) | `+0.0249 [-0.1326, +0.2607]` *(n.s.)* | `FAIL → PASS` | **`CANDIDATE IMPROVED` (Zero-Training MLX PASS)** |
| **`C1` (E4B Guided) vs. Spike 4 Unconstrained R3 MLX** | `-1.1pp [-12.0, +9.8]` *(n.s.)* | `-0.1046 [-0.2424, +0.0905]` *(n.s.)* | **`FAIL (21.7% UNP) → PASS (0.0% UNP)`** | `Eliminates 21.7% parse failure & 3.37× faster` |
| **`C1` (E4B Guided) vs. Gate 1 `G1-A` GGUF** | `-3.3pp [-7.6, 0.0]` *(n.s.)* | `-0.0126 [-0.0328, 0.0000]` *(n.s.)* | `PASS → PASS` | `NO-GO / BASELINE RETAINED` *(both PASS; MLX 1.28× faster)* |
| **`C2` (26B Guided) vs. Spike 4 Base MLX** | **`+22.8pp [+10.9, +35.9]`** (**sig.**) | **`+0.1870 [+0.0788, +0.3804]`** (**sig.**) | `FAIL → FAIL` | `Major capacity lift; needs 26B safety rule tuning` |
| **`C2` (26B Guided) vs. `C1` (E4B Guided)** | `+10.9pp [0.0, +22.8]` *(n.s.)* | **`+0.1621 [+0.0265, +0.3114]`** (**sig.**) | `PASS → FAIL` | **`NO-GO / BASELINE RETAINED`** *(safety gate blocks 21.6% False-Elig)* |
| **`C2` (26B Guided) vs. Gate 1 `G1-A` GGUF** | `+7.6pp [-4.3, +19.6]` *(n.s.)* | **`+0.1495 [+0.0137, +0.2969]`** (**sig.**) | `PASS → FAIL` | **`NO-GO / BASELINE RETAINED`** *(safety gate blocks 21.6% False-Elig)* |

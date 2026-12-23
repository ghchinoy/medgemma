# Graduated: Moved to [`specializer/`](../../specializer/)

The **Genkit Go MedGemma 2 Specializer** graduated from experimental status under `examples/genkit-go-specializer/` to the top-level, CI-tested Go package **[`specializer/`](../../specializer/)** (`medgemma-czo.4`) after clearing both empirical graduation gates:

- **Gate 1 (`medgemma-czo.2` — `PASS`):** Full Non-Compensatory All-Aspect Pass on blind `ncbi/TrialGPT` (`N_test=92`) achieved by both Pure Rung 3 (`G1-A`) and Hybrid Rung 3 + early-stopped 50-iter Fused MLX LoRA (`G1-B`) — [`gate1_trialgpt_all_aspect.md`](../../benchmarks/results/specializer/gate1_trialgpt_all_aspect.md).
- **Gate 2 (`medgemma-czo.3` — `PASS`):** Clean multi-dataset replication on MIT `qiaojin/PubMedQA` `pqa_labeled` (`N_test=300 >= 100`, `maybe=33 >= 30`, Small-Sample Variance Disclaimer off) — [`gate2_pubmedqa_replication.md`](../../benchmarks/results/specializer/gate2_pubmedqa_replication.md).

See [`specializer/README.md`](../../specializer/README.md), [`docs/genkit_go_specializer.md`](../../docs/genkit_go_specializer.md), and the portable agent skill [`skills/medgemma-specializer/SKILL.md`](../../skills/medgemma-specializer/SKILL.md).

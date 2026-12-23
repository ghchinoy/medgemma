// Experimental Genkit Go Control Plane for MedGemma 2 Specialization (medgemma-ran.1).
//
// Adapts Model Specializer (arXiv:2612.25603v2, Gao et al. 2026) to Genkit Go v1.15+:
//   - Pluggable orchestrator & worker models: Gemini (gemini-4-neon / gemini-helium via
//     googlegenai GoogleAI or VertexAI) or local MedGemma 2 26B/E4B (compat_oai).
//   - Zero-LLM deterministic hard-veto Auditor wrapping scripts/audit_receipts.py
//     (MPQ-1 data-hygiene, SFT eligibility gate, Receipt-Grounding & Anti-Rationalization).
//   - Append-only JSONL run ledger + Genkit Developer UI trace inspection.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
)

func locateRepoRoot() string {
	if envRoot := strings.TrimSpace(os.Getenv("MEDGEMMA_REPO_ROOT")); envRoot != "" {
		return envRoot
	}
	wd, err := os.Getwd()
	if err != nil {
		return "."
	}
	cur := wd
	for {
		if _, err := os.Stat(filepath.Join(cur, "scripts", "audit_receipts.py")); err == nil {
			return cur
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return wd
		}
		cur = parent
	}
}

func main() {
	runOnce := flag.Bool("run", false, "Run specializerFlow once and exit (otherwise stay running for Genkit Dev UI).")
	runID := flag.String("run-id", "", "Optional explicit run ID for ledger persistence.")
	datasetName := flag.String("dataset-name", "builtin_disjoint_lora_check", "Logical dataset name for ledger records.")
	datasetPath := flag.String("dataset", "", "Dataset JSON path for sft-gate (defaults to built-in lora_train_disjoint_v1.json).")
	taskType := flag.String("task-type", "clinical_extraction", "Task family for sft-gate (clinical_extraction, clinical_calculation, multi_step_math, arithmetic).")
	lossWeighting := flag.String("loss-weighting", "unweighted", "Loss weighting strategy (unweighted, class_weighted, span_weighted).")
	targetRung := flag.String("target-rung", "rung_1_3_prompt", "Requested Adaptation Ladder rung (rung_1_3_prompt or rung_4_lora).")
	baselineReceipt := flag.String("baseline-receipt", "", "Optional baseline eval JSON receipt path.")
	candidateReceipt := flag.String("candidate-receipt", "", "Optional candidate eval JSON receipt path.")
	pairedReceipt := flag.String("paired-receipt", "", "Optional paired bootstrap JSON receipt path.")
	candidateReport := flag.String("candidate-report", "", "Optional Markdown report path for Stage 5 Receipt-Grounding Audit.")
	dryRun := flag.Bool("dry-run", false, "Skip live LLM orchestrator calls (deterministic offline control-plane verification).")
	flag.Parse()

	ctx := context.Background()
	repoRoot := locateRepoRoot()
	cfg, err := ResolveConfigFromEnv(repoRoot)
	if err != nil {
		log.Fatalf("resolve specializer config: %v", err)
	}

	cp, err := NewSpecializerControlPlane(ctx, cfg)
	if err != nil {
		log.Fatalf("init specializer control plane: %v", err)
	}

	if *runOnce {
		resp, err := cp.Flow.Run(ctx, SpecializerRequest{
			RunID:                *runID,
			DatasetName:          *datasetName,
			DatasetPath:          *datasetPath,
			TaskType:             *taskType,
			LossWeighting:        *lossWeighting,
			TargetRung:           *targetRung,
			BaselineReceiptPath:  *baselineReceipt,
			CandidateReceiptPath: *candidateReceipt,
			PairedReceiptPath:    *pairedReceipt,
			CandidateReportPath:  *candidateReport,
			DryRun:               *dryRun,
		})
		if err != nil {
			log.Fatalf("specializerFlow failed: %v", err)
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(resp); err != nil {
			log.Fatalf("encode response: %v", err)
		}
		return
	}

	log.Printf(
		"Genkit Go MedGemma 2 Specializer ready (orchestrator=%s, worker=%s, target=%s, ledger=%s). "+
			"Run `npx genkit-cli start -- go run .` for Dev UI or pass `-run -dry-run` for CLI execution.",
		cfg.Orchestrator.FullName, cfg.Worker.FullName, cfg.Target.FullName, cfg.LedgerDir,
	)
	fmt.Println("Waiting for Genkit Dev UI requests (Ctrl-C to exit)...")
	<-ctx.Done()
}

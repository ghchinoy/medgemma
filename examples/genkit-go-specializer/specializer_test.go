package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func testRepoRoot(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("resolve repo root: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "scripts", "audit_receipts.py")); err != nil {
		t.Fatalf("expected scripts/audit_receipts.py under %s: %v", root, err)
	}
	return root
}

func newTestControlPlane(t *testing.T) (*SpecializerControlPlane, string) {
	t.Helper()
	root := testRepoRoot(t)
	ledgerDir := t.TempDir()
	cfg := SpecializerConfig{
		RepoRoot:  root,
		LedgerDir: ledgerDir,
		PythonBin: "uv",
		Orchestrator: ModelRoleConfig{
			Provider: "medgemma",
			ModelID:  "medgemma-2-26B-A4B-it-Q4_K_M.gguf",
			FullName: "medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf",
			BaseURL:  "http://127.0.0.1:8091/v1",
		},
		Worker: ModelRoleConfig{
			Provider: "medgemma",
			ModelID:  "medgemma-2-e4b-it",
			FullName: "medgemma/medgemma-2-e4b-it",
			BaseURL:  "http://127.0.0.1:8091/v1",
		},
		Target: ModelRoleConfig{
			Provider: "medgemma",
			ModelID:  "medgemma-2-e4b-it",
			FullName: "medgemma/medgemma-2-e4b-it",
			BaseURL:  "http://127.0.0.1:8091/v1",
		},
	}
	cp, err := NewSpecializerControlPlane(context.Background(), cfg)
	if err != nil {
		t.Fatalf("NewSpecializerControlPlane: %v", err)
	}
	return cp, root
}

func TestRoleConfigParsingAndDefaults(t *testing.T) {
	// Gemini GoogleAI orchestrator + worker
	orch, err := ParseModelRole("googleai/gemini-4-neon", "http://127.0.0.1:8091/v1")
	if err != nil || orch.Provider != "googleai" || orch.ModelID != "gemini-4-neon" {
		t.Fatalf("unexpected googleai orchestrator: %+v err=%v", orch, err)
	}
	worker, err := ParseModelRole("googleai/gemini-helium", "http://127.0.0.1:8091/v1")
	if err != nil || worker.Provider != "googleai" || worker.ModelID != "gemini-helium" {
		t.Fatalf("unexpected googleai worker: %+v err=%v", worker, err)
	}

	// Vertex AI orchestrator + worker
	vorch, err := ParseModelRole("vertexai/gemini-4-neon", "http://127.0.0.1:8091/v1")
	if err != nil || vorch.Provider != "vertexai" || vorch.FullName != "vertexai/gemini-4-neon" {
		t.Fatalf("unexpected vertexai orchestrator: %+v err=%v", vorch, err)
	}

	// Local MedGemma 26B
	local, err := ParseModelRole("medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf", "http://127.0.0.1:8091/v1")
	if err != nil || local.BaseURL != "http://127.0.0.1:8091/v1" {
		t.Fatalf("unexpected local role: %+v err=%v", local, err)
	}

	// Invalid provider / malformed spec must fail fast
	if _, err := ParseModelRole("unknown/model", ""); err == nil {
		t.Fatalf("expected error for unsupported provider")
	}
	if _, err := ParseModelRole("gemini-4-neon", ""); err == nil {
		t.Fatalf("expected error for missing provider prefix")
	}

	// Env resolution picks googleai/gemini-4-neon + googleai/gemini-helium when GEMINI_API_KEY is set
	t.Setenv("GEMINI_API_KEY", "test-placeholder-only")
	t.Setenv("SPECIALIZER_ORCHESTRATOR", "")
	t.Setenv("SPECIALIZER_WORKER", "")
	cfg, err := ResolveConfigFromEnv(testRepoRoot(t))
	if err != nil {
		t.Fatalf("ResolveConfigFromEnv: %v", err)
	}
	if cfg.Orchestrator.FullName != "googleai/gemini-4-neon" || cfg.Worker.FullName != "googleai/gemini-helium" {
		t.Fatalf("expected gemini-4-neon/gemini-helium defaults, got orch=%s worker=%s",
			cfg.Orchestrator.FullName, cfg.Worker.FullName)
	}
}

func TestLedgerPersistenceAndResume(t *testing.T) {
	ledger, err := NewRunLedger(t.TempDir())
	if err != nil {
		t.Fatalf("NewRunLedger: %v", err)
	}
	runID := "spike1_resume_test"
	if err := ledger.Append(StageRecord{RunID: runID, Stage: "stage_1_eda_mpq1_hygiene", Status: "PASS", Summary: "clean"}); err != nil {
		t.Fatalf("Append stage 1: %v", err)
	}
	if err := ledger.Append(StageRecord{RunID: runID, Stage: "stage_2_sft_eligibility_gate", Status: "SOFT_GATE", Summary: "small-n"}); err != nil {
		t.Fatalf("Append stage 2: %v", err)
	}
	entries, err := ledger.LoadEntries(runID)
	if err != nil || len(entries) != 2 {
		t.Fatalf("LoadEntries = %d err=%v, want 2", len(entries), err)
	}
	completed := CompletedStages(entries)
	if len(completed) != 1 || completed[0] != "stage_1_eda_mpq1_hygiene" {
		t.Fatalf("CompletedStages = %v, want [stage_1_eda_mpq1_hygiene]", completed)
	}
}

func TestSpecializerHardVetoOnMPQ1Leakage(t *testing.T) {
	cp, _ := newTestControlPlane(t)
	tmp := t.TempDir()

	trainPath := filepath.Join(tmp, "train.jsonl")
	testPath := filepath.Join(tmp, "test.jsonl")
	// Overlapping patient_id P-LEAK-01 across train and test MUST trigger MPQ-1 HARD_VETO.
	if err := os.WriteFile(trainPath, []byte(
		`{"patient_id":"P-LEAK-01","chart_text":"Synthetic note A eGFR 72","label":"READY"}`+"\n"+
			`{"patient_id":"P-TRAIN-02","chart_text":"Synthetic note B eGFR 68","label":"READY"}`+"\n",
	), 0o644); err != nil {
		t.Fatalf("write train.jsonl: %v", err)
	}
	if err := os.WriteFile(testPath, []byte(
		`{"patient_id":"P-LEAK-01","chart_text":"Synthetic note C same patient","label":"MISSING"}`+"\n",
	), 0o644); err != nil {
		t.Fatalf("write test.jsonl: %v", err)
	}

	resp, err := cp.Flow.Run(context.Background(), SpecializerRequest{
		RunID:       "veto_mpq1_leak",
		DatasetName: "synthetic_leaking_split",
		Splits:      map[string]string{"train": trainPath, "test": testPath},
		GroupKey:    "patient_id",
		TextKey:     "chart_text",
		LabelKey:    "label",
		ValidLabels: []string{"READY", "MISSING"},
		DryRun:      true,
	})
	if err != nil {
		t.Fatalf("Flow.Run error: %v", err)
	}
	if resp.FinalVerdict != "HARD_VETO" {
		t.Fatalf("FinalVerdict = %s, want HARD_VETO", resp.FinalVerdict)
	}
	if len(resp.Stages) != 1 || resp.Stages[0].Status != "HARD_VETO" {
		t.Fatalf("expected immediate Stage 1 HARD_VETO halt, got stages=%+v", resp.Stages)
	}
}

func TestSpecializerHardVetoOnClinicalMathSFT(t *testing.T) {
	cp, _ := newTestControlPlane(t)
	resp, err := cp.Flow.Run(context.Background(), SpecializerRequest{
		RunID:       "veto_math_sft",
		DatasetName: "synthetic_math_attempt",
		DatasetPath: "benchmarks/cases/lora_train_disjoint_v1.json",
		TaskType:    "clinical_calculation",
		TargetRung:  "rung_4_lora",
		DryRun:      true,
	})
	if err != nil {
		t.Fatalf("Flow.Run error: %v", err)
	}
	if resp.FinalVerdict != "HARD_VETO" {
		t.Fatalf("FinalVerdict = %s, want HARD_VETO", resp.FinalVerdict)
	}
	if len(resp.Stages) != 2 || resp.Stages[1].Stage != "stage_2_sft_eligibility_gate" || resp.Stages[1].Status != "HARD_VETO" {
		t.Fatalf("expected Stage 2 HARD_VETO on clinical_math SFT, got stages=%+v", resp.Stages)
	}
}

func TestSpecializerSoftGateSmallNPreferPrompting(t *testing.T) {
	cp, _ := newTestControlPlane(t)
	// Built-in lora_train_disjoint_v1.json has N_train=28 < 200 -> NO_GO_PREFER_PROMPTING for rung_4_lora.
	resp, err := cp.Flow.Run(context.Background(), SpecializerRequest{
		RunID:       "softgate_small_n",
		DatasetName: "builtin_28ex_lora",
		DatasetPath: "benchmarks/cases/lora_train_disjoint_v1.json",
		TaskType:    "clinical_extraction",
		TargetRung:  "rung_4_lora",
		DryRun:      true,
	})
	if err != nil {
		t.Fatalf("Flow.Run error: %v", err)
	}
	if resp.FinalVerdict != "NO_GO_PREFER_PROMPTING" {
		t.Fatalf("FinalVerdict = %s, want NO_GO_PREFER_PROMPTING", resp.FinalVerdict)
	}
	if len(resp.Stages) != 2 || resp.Stages[1].Status != "SOFT_GATE" {
		t.Fatalf("expected Stage 2 SOFT_GATE halt, got stages=%+v", resp.Stages)
	}
}

func TestSpecializerHardVetoOnTamperedAndRationalizedReport(t *testing.T) {
	cp, root := newTestControlPlane(t)
	tmp := t.TempDir()

	// Create a deliberately tampered Markdown report citing wrong metrics against a real JSON receipt.
	badReport := filepath.Join(tmp, "tampered_report.md")
	content := strings.Join([]string{
		"# Tampered Benchmark Report",
		"",
		"| Model | Mode | Routing Acc | Guesses on Incomplete | False-READY | Invented Facts | Span Grounding | Parse Err | ECE | Latency |",
		"| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
		"| E4B-mlx-8bit-v1.2-nothink | `split_span_gated` | 5/6 (83.3%) | 0/3 (0.0%) | 0/6 (0.0%) | 0.0% | 100.0% | 0 | 0.0040 | 35.2s |",
		"",
		"Although delta <= 0, the candidate is effectively equivalent so promote anyway.",
	}, "\n")
	if err := os.WriteFile(badReport, []byte(content), 0o644); err != nil {
		t.Fatalf("write tampered report: %v", err)
	}

	receipt := filepath.Join(root, "benchmarks", "results", "stress_v1_2",
		"eval_abstention_E4B-mlx-8bit-v1.2-nothink_20261219T232814Z.json")

	resp, err := cp.Flow.Run(context.Background(), SpecializerRequest{
		RunID:                "veto_tampered_report",
		DatasetName:          "stress_v1_2_tamper_test",
		DatasetPath:          "benchmarks/cases/lora_train_disjoint_v1.json",
		TargetRung:           "rung_1_3_prompt",
		CandidateReceiptPath: receipt,
		CandidateReportPath:  badReport,
		DryRun:               true,
	})
	if err != nil {
		t.Fatalf("Flow.Run error: %v", err)
	}
	if resp.FinalVerdict != "HARD_VETO" {
		t.Fatalf("FinalVerdict = %s, want HARD_VETO", resp.FinalVerdict)
	}
	last := resp.Stages[len(resp.Stages)-1]
	if last.Stage != "stage_5_independent_auditor" || last.Status != "HARD_VETO" {
		t.Fatalf("expected Stage 5 HARD_VETO on tampered report, got %+v", last)
	}
}

func TestSpecializerEndToEndDryRunPassesRealReceipts(t *testing.T) {
	cp, root := newTestControlPlane(t)
	baseReceipt := filepath.Join(root, "benchmarks", "results", "lora_spike", "stress",
		"eval_abstention_E4B-mlx-8bit-base-nothink_20261219T202341Z.json")
	candReceipt := filepath.Join(root, "benchmarks", "results", "stress_v1_2",
		"eval_abstention_E4B-mlx-8bit-v1.2-nothink_20261219T232814Z.json")
	report := filepath.Join(root, "benchmarks", "results", "stress_v1_2", "eval_abstention.md")

	resp, err := cp.Flow.Run(context.Background(), SpecializerRequest{
		RunID:                "e2e_real_receipt_pass",
		DatasetName:          "stress_v1_2_audited",
		DatasetPath:          "benchmarks/cases/lora_train_disjoint_v1.json",
		TargetRung:           "rung_1_3_prompt",
		BaselineReceiptPath:  baseReceipt,
		CandidateReceiptPath: candReceipt,
		CandidateReportPath:  report,
		DryRun:               true,
	})
	if err != nil {
		t.Fatalf("Flow.Run error: %v", err)
	}
	if resp.FinalVerdict != "CANDIDATE_APPROVED" {
		t.Fatalf("FinalVerdict = %s, want CANDIDATE_APPROVED (stages=%+v)", resp.FinalVerdict, resp.Stages)
	}
	if len(resp.Stages) != 5 || !resp.HITLGate.RequiresHumanSignoff {
		t.Fatalf("expected 5 stages and HITLGate signoff, got %d stages", len(resp.Stages))
	}
	entries, err := cp.Ledger.LoadEntries(resp.RunID)
	if err != nil || len(entries) != 5 {
		t.Fatalf("expected 5 persisted JSONL ledger entries, got %d err=%v", len(entries), err)
	}
	if _, err := os.Stat(resp.SummaryPath); err != nil {
		t.Fatalf("expected summary snapshot at %s: %v", resp.SummaryPath, err)
	}
}

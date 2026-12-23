package main

import (
	"encoding/json"
	"time"
)

const (
	// NonDiagnosticNotice preserves HAI-DEF clinical safety framing across all Specializer artifacts.
	NonDiagnosticNotice = "MedGemma 2 Specializer (Experimental, HAI-DEF · SOC-2018 29-1000): " +
		"Optimization receipts and specialized adapters are research artifacts only. " +
		"Never deploy to clinical workflows without institutional validation, zero-PHI audit, " +
		"and independent clinician-in-the-loop (HITL) verification."
)

// HITLGate enforces explicit clinician/engineer verification before promoting any candidate.
type HITLGate struct {
	RequiresHumanSignoff  bool     `json:"requires_human_signoff"`
	NonDiagnosticNotice   string   `json:"non_diagnostic_notice"`
	VerificationChecklist []string `json:"verification_checklist"`
}

func newHITLGate(items []string) HITLGate {
	return HITLGate{
		RequiresHumanSignoff:  true,
		NonDiagnosticNotice:   NonDiagnosticNotice,
		VerificationChecklist: items,
	}
}

// ModelRoleConfig identifies a Genkit provider and model slug for a pipeline role.
type ModelRoleConfig struct {
	Provider  string `json:"provider"`   // "googleai", "vertexai", or "medgemma"
	ModelID   string `json:"model_id"`   // e.g. "gemini-4-neon", "gemini-helium", "medgemma-2-26B-A4B-it-Q4_K_M.gguf"
	FullName  string `json:"full_name"`  // "<provider>/<model_id>"
	BaseURL   string `json:"base_url,omitempty"`
}

// SpecializerConfig holds control-plane runtime settings.
type SpecializerConfig struct {
	RepoRoot     string          `json:"repo_root"`
	LedgerDir    string          `json:"ledger_dir"`
	PythonBin    string          `json:"python_bin"` // e.g., "uv" (invoked as `uv run python`) or direct python path
	Orchestrator ModelRoleConfig `json:"orchestrator"`
	Worker       ModelRoleConfig `json:"worker"`
	Target       ModelRoleConfig `json:"target"`
}

// SpecializerRequest parameterizes one end-to-end 5-stage Specializer control-plane run.
type SpecializerRequest struct {
	RunID                 string            `json:"run_id,omitempty"`
	DatasetName           string            `json:"dataset_name"`
	DatasetPath           string            `json:"dataset_path,omitempty"`
	Splits                map[string]string `json:"splits,omitempty"`       // Optional custom MPQ-1 splits: name -> JSON/JSONL path
	GroupKey              string            `json:"group_key,omitempty"`    // MPQ-1 grouping key (e.g. patient_id, pmid, pack_id)
	TextKey               string            `json:"text_key,omitempty"`
	LabelKey              string            `json:"label_key,omitempty"`
	ValidLabels           []string          `json:"valid_labels,omitempty"`
	TaskType              string            `json:"task_type,omitempty"`      // e.g. clinical_extraction, clinical_calculation, multi_step_math, arithmetic
	LossWeighting         string            `json:"loss_weighting,omitempty"` // unweighted, class_weighted, span_weighted
	TargetRung            string            `json:"target_rung,omitempty"`    // "rung_1_3_prompt" (default) or "rung_4_lora"
	BaselineReceiptPath   string            `json:"baseline_receipt_path,omitempty"`
	CandidateReceiptPath  string            `json:"candidate_receipt_path,omitempty"`
	PairedReceiptPath     string            `json:"paired_receipt_path,omitempty"`
	CandidateReportPath   string            `json:"candidate_report_path,omitempty"`
	CandidateProposalNote string            `json:"candidate_proposal_note,omitempty"`
	DryRun                bool              `json:"dry_run"` // Skip live LLM proposal calls (deterministic CI/offline verification)
}

// AuditVerdict is the typed result returned by zero-LLM deterministic auditor tools.
type AuditVerdict struct {
	Validator       string          `json:"validator"`
	Verdict         string          `json:"verdict"` // PASS, VETO, NO_GO_PREFER_PROMPTING, HARD_VETO
	Passed          bool            `json:"passed"`
	ExitCode        int             `json:"exit_code"`
	Violations      []string        `json:"violations,omitempty"`
	HardBlocks      []string        `json:"hard_blocks,omitempty"`
	SoftGates       []string        `json:"soft_gates,omitempty"`
	Warnings        []string        `json:"warnings,omitempty"`
	Recommendations []string        `json:"recommendations,omitempty"`
	RawJSON         json.RawMessage `json:"raw_json,omitempty"`
}

// StageRecord records the deterministic outcome of one pipeline stage.
type StageRecord struct {
	Timestamp  time.Time    `json:"timestamp"`
	RunID      string       `json:"run_id"`
	Stage      string       `json:"stage"`
	Status     string       `json:"status"` // PASS, SOFT_GATE, HARD_VETO, SKIPPED, ERROR
	Summary    string       `json:"summary"`
	DurationMS int64        `json:"duration_ms"`
	Audit      *AuditVerdict `json:"audit,omitempty"`
	Proposal   string       `json:"proposal,omitempty"`
}

// SpecializerResponse summarizes the complete 5-stage control-plane run.
type SpecializerResponse struct {
	RunID             string        `json:"run_id"`
	DatasetName       string        `json:"dataset_name"`
	FinalVerdict      string        `json:"final_verdict"` // READY_FOR_CANDIDATE, CANDIDATE_APPROVED, NO_GO_PREFER_PROMPTING, NO_GO_BASELINE_RETAINED, HARD_VETO
	RungReached       string        `json:"rung_reached"`
	OrchestratorModel string        `json:"orchestrator_model"`
	WorkerModel       string        `json:"worker_model"`
	TargetModel       string        `json:"target_model"`
	LedgerPath        string        `json:"ledger_path"`
	SummaryPath       string        `json:"summary_path"`
	Stages            []StageRecord `json:"stages"`
	HITLGate          HITLGate      `json:"hitl_gate"`
}

// ---- Tool I/O Schemas for Genkit Dev UI & Orchestrator Tool Calling ----

type DataHygieneInput struct {
	Splits      map[string]string `json:"splits,omitempty"`
	GroupKey    string            `json:"group_key,omitempty"`
	TextKey     string            `json:"text_key,omitempty"`
	LabelKey    string            `json:"label_key,omitempty"`
	ValidLabels []string          `json:"valid_labels,omitempty"`
}

type SFTGateInput struct {
	DatasetPath   string `json:"dataset_path,omitempty"`
	TaskType      string `json:"task_type,omitempty"`
	LossWeighting string `json:"loss_weighting,omitempty"`
}

type ReceiptAuditInput struct {
	ReportPath     string   `json:"report_path"`
	ReceiptPaths   []string `json:"receipt_paths"`
	PairedJSONPath string   `json:"paired_json_path,omitempty"`
}

type LedgerInspectInput struct {
	RunID string `json:"run_id"`
}

type LedgerInspectOutput struct {
	RunID           string        `json:"run_id"`
	LedgerPath      string        `json:"ledger_path"`
	EntryCount      int           `json:"entry_count"`
	CompletedStages []string      `json:"completed_stages"`
	Entries         []StageRecord `json:"entries"`
}

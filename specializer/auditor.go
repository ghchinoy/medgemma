package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
)

// DeterministicAuditor invokes zero-LLM Python validators in scripts/audit_receipts.py
// and translates their JSON outputs into strongly-typed Go hard-veto verdicts.
type DeterministicAuditor struct {
	repoRoot  string
	pythonBin string
}

func NewDeterministicAuditor(repoRoot, pythonBin string) *DeterministicAuditor {
	if strings.TrimSpace(pythonBin) == "" {
		pythonBin = "uv"
	}
	return &DeterministicAuditor{
		repoRoot:  repoRoot,
		pythonBin: pythonBin,
	}
}

func (a *DeterministicAuditor) runAuditCLI(ctx context.Context, subArgs []string) ([]byte, int, error) {
	scriptPath := filepath.Join(a.repoRoot, "scripts", "audit_receipts.py")
	var cmd *exec.Cmd
	if a.pythonBin == "uv" {
		args := append([]string{"run", "python", scriptPath}, subArgs...)
		cmd = exec.CommandContext(ctx, "uv", args...)
	} else {
		args := append([]string{scriptPath}, subArgs...)
		cmd = exec.CommandContext(ctx, a.pythonBin, args...)
	}
	cmd.Dir = a.repoRoot

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	err := cmd.Run()
	exitCode := 0
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			exitCode = exitErr.ExitCode()
		} else {
			return nil, -1, fmt.Errorf("execute audit_receipts.py %v: %w (stderr=%s)", subArgs, err, strings.TrimSpace(stderr.String()))
		}
	}

	out := bytes.TrimSpace(stdout.Bytes())
	if len(out) == 0 {
		return nil, exitCode, fmt.Errorf("audit_receipts.py %v returned empty stdout (exit=%d, stderr=%s)", subArgs, exitCode, strings.TrimSpace(stderr.String()))
	}
	return out, exitCode, nil
}

// RunDataHygiene enforces MPQ-1 entity-grouped split hygiene, normalized text dedup,
// and label validity via `scripts/audit_receipts.py data-hygiene --json`.
func (a *DeterministicAuditor) RunDataHygiene(ctx context.Context, in DataHygieneInput) (AuditVerdict, error) {
	args := []string{"data-hygiene", "--json"}
	if len(in.Splits) > 0 {
		names := make([]string, 0, len(in.Splits))
		for k := range in.Splits {
			names = append(names, k)
		}
		sort.Strings(names)
		for _, name := range names {
			args = append(args, "--split", fmt.Sprintf("%s=%s", name, in.Splits[name]))
		}
		if in.GroupKey != "" {
			args = append(args, "--group-key", in.GroupKey)
		}
		if in.TextKey != "" {
			args = append(args, "--text-key", in.TextKey)
		}
		if in.LabelKey != "" {
			args = append(args, "--label-key", in.LabelKey)
		}
		if len(in.ValidLabels) > 0 {
			args = append(args, "--valid-labels", strings.Join(in.ValidLabels, ","))
		}
	}

	raw, exitCode, err := a.runAuditCLI(ctx, args)
	if err != nil {
		return AuditVerdict{}, err
	}

	var parsed struct {
		Validator  string   `json:"validator"`
		Verdict    string   `json:"verdict"`
		Passed     bool     `json:"passed"`
		Violations []string `json:"violations"`
		Warnings   []string `json:"warnings"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return AuditVerdict{}, fmt.Errorf("decode data-hygiene JSON: %w", err)
	}

	verdict := parsed.Verdict
	if verdict == "" {
		if parsed.Passed && exitCode == 0 {
			verdict = "PASS"
		} else {
			verdict = "VETO"
		}
	}
	return AuditVerdict{
		Validator:  parsed.Validator,
		Verdict:    verdict,
		Passed:     parsed.Passed && exitCode == 0,
		ExitCode:   exitCode,
		Violations: parsed.Violations,
		Warnings:   parsed.Warnings,
		RawJSON:    raw,
	}, nil
}

// RunSFTGate enforces Model Specializer (arXiv:2612.25603v2) SFT eligibility gates:
// unconditional HARD_VETO on MPQ-1 leakage or multi-step clinical math, and soft-gating
// on N_train < 200 or >=80% class skew under unweighted loss.
func (a *DeterministicAuditor) RunSFTGate(ctx context.Context, in SFTGateInput) (AuditVerdict, error) {
	args := []string{"sft-gate", "--json"}
	if in.DatasetPath != "" {
		args = append(args, "--dataset", in.DatasetPath)
	}
	if in.TaskType != "" {
		args = append(args, "--task-type", in.TaskType)
	}
	if in.LossWeighting != "" {
		args = append(args, "--loss-weighting", in.LossWeighting)
	}

	raw, exitCode, err := a.runAuditCLI(ctx, args)
	if err != nil {
		return AuditVerdict{}, err
	}

	var parsed struct {
		SFTEligibility struct {
			Validator       string   `json:"validator"`
			Status          string   `json:"status"`
			Eligible        bool     `json:"eligible"`
			HardBlocks      []string `json:"hard_blocks"`
			SoftGates       []string `json:"soft_gates"`
			Recommendations []string `json:"recommendations"`
		} `json:"sft_eligibility"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return AuditVerdict{}, fmt.Errorf("decode sft-gate JSON: %w", err)
	}

	se := parsed.SFTEligibility
	return AuditVerdict{
		Validator:       se.Validator,
		Verdict:         se.Status,
		Passed:          se.Eligible && exitCode == 0,
		ExitCode:        exitCode,
		HardBlocks:      se.HardBlocks,
		SoftGates:       se.SoftGates,
		Recommendations: se.Recommendations,
		RawJSON:         raw,
	}, nil
}

// RunReceiptAudit executes the decoupled Receipt-Grounding & Anti-Rationalization auditor
// against authoritative JSON evaluation receipts (and optional paired bootstrap JSON).
func (a *DeterministicAuditor) RunReceiptAudit(ctx context.Context, in ReceiptAuditInput) (AuditVerdict, error) {
	if strings.TrimSpace(in.ReportPath) == "" || len(in.ReceiptPaths) == 0 {
		return AuditVerdict{}, fmt.Errorf("receipt audit requires report_path and at least one receipt_path")
	}

	args := []string{"receipts", "--json", "--report", in.ReportPath, "--receipts"}
	args = append(args, in.ReceiptPaths...)
	if strings.TrimSpace(in.PairedJSONPath) != "" {
		args = append(args, "--paired-json", in.PairedJSONPath)
	}

	raw, exitCode, err := a.runAuditCLI(ctx, args)
	if err != nil {
		return AuditVerdict{}, err
	}

	var parsed struct {
		Validator  string   `json:"validator"`
		Verdict    string   `json:"verdict"`
		Passed     bool     `json:"passed"`
		Violations []string `json:"violations"`
		Warnings   []string `json:"warnings"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return AuditVerdict{}, fmt.Errorf("decode receipts JSON: %w", err)
	}

	verdict := parsed.Verdict
	if verdict == "" {
		if parsed.Passed && exitCode == 0 {
			verdict = "PASS"
		} else {
			verdict = "VETO"
		}
	}
	return AuditVerdict{
		Validator:  parsed.Validator,
		Verdict:    verdict,
		Passed:     parsed.Passed && exitCode == 0,
		ExitCode:   exitCode,
		Violations: parsed.Violations,
		Warnings:   parsed.Warnings,
		RawJSON:    raw,
	}, nil
}

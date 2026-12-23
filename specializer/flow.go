package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/core"
	"github.com/firebase/genkit/go/genkit"
)

const orchestratorSystemPrompt = "You are the MedGemma 2 Specializer Orchestrator (adapted from " +
	"Model Specializer, arXiv:2612.25603v2). Your job is to propose the single highest-leverage, " +
	"lowest-cost clinical optimization step on the Adaptation Ladder (exhausting Rungs 1-3 " +
	"prompting, json_schema constraints, and deterministic rules before Rung 4 LoRA). " +
	"Never use reference-free LLM-as-a-judge loops, never rationalize delta <= 0 runs, " +
	"and never recommend SFT for clinical arithmetic or when N_train < 200."

// SpecializerControlPlane holds the registered Genkit flow, tools, ledger, worker, and deterministic auditor.
type SpecializerControlPlane struct {
	Config  SpecializerConfig
	Genkit  *genkit.Genkit
	Ledger  *RunLedger
	Auditor *DeterministicAuditor
	Worker  *AsyncLoRAWorker
	Flow    *core.Flow[SpecializerRequest, SpecializerResponse, struct{}]
}

// NewSpecializerControlPlane registers all deterministic Auditor + async LoRA tools and specializerFlow.
func NewSpecializerControlPlane(ctx context.Context, cfg SpecializerConfig) (*SpecializerControlPlane, error) {
	ledger, err := NewRunLedger(cfg.LedgerDir)
	if err != nil {
		return nil, err
	}
	g, err := InitGenkitWithPlugins(ctx, cfg)
	if err != nil {
		return nil, err
	}
	auditor := NewDeterministicAuditor(cfg.RepoRoot, cfg.PythonBin)
	worker, err := NewAsyncLoRAWorker(cfg.RepoRoot, cfg.LedgerDir, cfg.PythonBin)
	if err != nil {
		return nil, err
	}

	cp := &SpecializerControlPlane{
		Config:  cfg,
		Genkit:  g,
		Ledger:  ledger,
		Auditor: auditor,
		Worker:  worker,
	}

	// Register deterministic tools for Genkit Dev UI & orchestrator invocation.
	genkit.DefineTool(
		g,
		"auditMPQ1DataHygiene",
		"Zero-LLM MPQ-1 split hygiene auditor verifying disjoint group keys, zero cross-split duplicate texts, and valid labels.",
		func(tctx *ai.ToolContext, in DataHygieneInput) (AuditVerdict, error) {
			return auditor.RunDataHygiene(tctx.Context, in)
		},
	)

	genkit.DefineTool(
		g,
		"evaluateSFTEligibility",
		"Zero-LLM Model Specializer SFT eligibility gate (HARD_VETO on MPQ-1 leakage or math; NO_GO_PREFER_PROMPTING on N_train < 200 or >=80% unweighted skew).",
		func(tctx *ai.ToolContext, in SFTGateInput) (AuditVerdict, error) {
			return auditor.RunSFTGate(tctx.Context, in)
		},
	)

	genkit.DefineTool(
		g,
		"auditBenchmarkReceipts",
		"Decoupled zero-LLM Receipt-Grounding & Anti-Rationalization auditor cross-checking Markdown reports against authoritative JSON receipts.",
		func(tctx *ai.ToolContext, in ReceiptAuditInput) (AuditVerdict, error) {
			return auditor.RunReceiptAudit(tctx.Context, in)
		},
	)

	genkit.DefineTool(
		g,
		"inspectRunLedger",
		"Reads persisted JSONL stage records for a Specializer run ID to inspect progress or resume after interruption.",
		func(_ *ai.ToolContext, in LedgerInspectInput) (LedgerInspectOutput, error) {
			entries, err := ledger.LoadEntries(in.RunID)
			if err != nil {
				return LedgerInspectOutput{}, err
			}
			return LedgerInspectOutput{
				RunID:           in.RunID,
				LedgerPath:      ledger.LedgerPath(in.RunID),
				EntryCount:      len(entries),
				CompletedStages: CompletedStages(entries),
				Entries:         entries,
			}, nil
		},
	)

	genkit.DefineTool(
		g,
		"startTrainJob",
		"Acquires the Apple Silicon Single-Model-Owner RAM mutex, stops any repo-managed eval server, and starts an async mlx_lm.lora training job with checkpointing and optional class_weighted oversampling.",
		func(tctx *ai.ToolContext, in TrainJobRequest) (TrainJobHandle, error) {
			return worker.StartTrainJob(tctx.Context, in)
		},
	)

	genkit.DefineTool(
		g,
		"pollTrainJob",
		"Polls a background mlx_lm.lora job status from durable status.json + OS PID liveness, surfacing INTERRUPTED_RESUMABLE and last_checkpoint_path if interrupted.",
		func(_ *ai.ToolContext, in PollJobInput) (TrainJobStatus, error) {
			return worker.PollTrainJob(in.JobID)
		},
	)

	genkit.DefineTool(
		g,
		"fuseAdapter",
		"Acquires the Single-Model-Owner mutex and fuses trained LoRA adapters into a standalone MLX model via mlx_lm.fuse before serving.",
		func(tctx *ai.ToolContext, in FuseAdapterRequest) (FuseAdapterResult, error) {
			return worker.FuseAdapter(tctx.Context, in)
		},
	)

	cp.Flow = genkit.DefineFlow(
		g,
		"specializerFlow",
		func(fctx context.Context, req SpecializerRequest) (SpecializerResponse, error) {
			return cp.Execute(fctx, req)
		},
	)

	genkit.DefineFlow(
		g,
		"rung13ShootoutFlow",
		func(fctx context.Context, req ShootoutRequest) (ShootoutResponse, error) {
			return cp.RunRung13Shootout(fctx, req)
		},
	)

	return cp, nil
}

// Execute runs the 5-stage deterministic-gated Specializer state machine and persists every stage.
func (cp *SpecializerControlPlane) Execute(ctx context.Context, req SpecializerRequest) (SpecializerResponse, error) {
	runID := strings.TrimSpace(req.RunID)
	if runID == "" {
		runID = "spec_" + time.Now().UTC().Format("20060102T150405Z")
	}
	targetRung := strings.TrimSpace(req.TargetRung)
	if targetRung == "" {
		targetRung = "rung_1_3_prompt"
	}
	datasetName := strings.TrimSpace(req.DatasetName)
	if datasetName == "" {
		datasetName = "builtin_disjoint_lora_check"
	}

	resp := SpecializerResponse{
		RunID:             runID,
		DatasetName:       datasetName,
		RungReached:       "stage_0_init",
		OrchestratorModel: cp.Config.Orchestrator.FullName,
		WorkerModel:       cp.Config.Worker.FullName,
		TargetModel:       cp.Config.Target.FullName,
		LedgerPath:        cp.Ledger.LedgerPath(runID),
		Stages:            []StageRecord{},
	}

	recordStage := func(rec StageRecord) error {
		rec.RunID = runID
		if rec.Timestamp.IsZero() {
			rec.Timestamp = time.Now().UTC()
		}
		resp.Stages = append(resp.Stages, rec)
		return cp.Ledger.Append(rec)
	}

	finalize := func(verdict, rung string, checklist []string) (SpecializerResponse, error) {
		resp.FinalVerdict = verdict
		resp.RungReached = rung
		resp.HITLGate = newHITLGate(checklist)
		summaryPath, err := cp.Ledger.WriteSummary(resp)
		if err != nil {
			return resp, err
		}
		resp.SummaryPath = summaryPath
		return resp, nil
	}

	// ---- Stage 1: EDA & MPQ-1 Split Hygiene (Unconditional HARD_VETO on leakage) ----
	t0 := time.Now()
	hygiene, err := cp.Auditor.RunDataHygiene(ctx, DataHygieneInput{
		Splits:      req.Splits,
		GroupKey:    req.GroupKey,
		TextKey:     req.TextKey,
		LabelKey:    req.LabelKey,
		ValidLabels: req.ValidLabels,
	})
	if err != nil {
		_ = recordStage(StageRecord{
			Stage:      "stage_1_eda_mpq1_hygiene",
			Status:     "ERROR",
			Summary:    err.Error(),
			DurationMS: time.Since(t0).Milliseconds(),
		})
		return resp, err
	}
	if !hygiene.Passed {
		if err := recordStage(StageRecord{
			Stage:      "stage_1_eda_mpq1_hygiene",
			Status:     "HARD_VETO",
			Summary:    fmt.Sprintf("MPQ-1 data-hygiene VETO (%d violation(s))", len(hygiene.Violations)),
			DurationMS: time.Since(t0).Milliseconds(),
			Audit:      &hygiene,
		}); err != nil {
			return resp, err
		}
		return finalize("HARD_VETO", "stage_1_eda_mpq1_hygiene", []string{
			"Stage 1 MPQ-1 data-hygiene HARD VETO halted pipeline before baseline or training.",
			fmt.Sprintf("Resolve %d leakage/duplicate/label violation(s) before re-running.", len(hygiene.Violations)),
		})
	}
	if err := recordStage(StageRecord{
		Stage:      "stage_1_eda_mpq1_hygiene",
		Status:     "PASS",
		Summary:    "MPQ-1 split hygiene verified (zero group overlap, zero cross-split duplicates).",
		DurationMS: time.Since(t0).Milliseconds(),
		Audit:      &hygiene,
	}); err != nil {
		return resp, err
	}

	// ---- Stage 2: Adaptation Ladder & SFT Eligibility Gate ----
	t1 := time.Now()
	sftVerdict, err := cp.Auditor.RunSFTGate(ctx, SFTGateInput{
		DatasetPath:   req.DatasetPath,
		TaskType:      req.TaskType,
		LossWeighting: req.LossWeighting,
	})
	if err != nil {
		_ = recordStage(StageRecord{
			Stage:      "stage_2_sft_eligibility_gate",
			Status:     "ERROR",
			Summary:    err.Error(),
			DurationMS: time.Since(t1).Milliseconds(),
		})
		return resp, err
	}
	if len(sftVerdict.HardBlocks) > 0 || sftVerdict.Verdict == "HARD_VETO" {
		if err := recordStage(StageRecord{
			Stage:      "stage_2_sft_eligibility_gate",
			Status:     "HARD_VETO",
			Summary:    fmt.Sprintf("SFT Eligibility HARD VETO (%d hard block(s))", len(sftVerdict.HardBlocks)),
			DurationMS: time.Since(t1).Milliseconds(),
			Audit:      &sftVerdict,
		}); err != nil {
			return resp, err
		}
		return finalize("HARD_VETO", "stage_2_sft_eligibility_gate", []string{
			"Stage 2 SFT Eligibility Gate issued an unconditional HARD VETO (e.g., clinical math SFT or MPQ-1 leakage).",
			"Delegate clinical arithmetic to deterministic tools and resolve data hygiene blocks.",
		})
	}
	if targetRung == "rung_4_lora" && !sftVerdict.Passed {
		if err := recordStage(StageRecord{
			Stage:      "stage_2_sft_eligibility_gate",
			Status:     "SOFT_GATE",
			Summary:    fmt.Sprintf("Rung 4 LoRA blocked by soft gate (%s): exhaust Rungs 1-3 first.", sftVerdict.Verdict),
			DurationMS: time.Since(t1).Milliseconds(),
			Audit:      &sftVerdict,
		}); err != nil {
			return resp, err
		}
		return finalize("NO_GO_PREFER_PROMPTING", "stage_2_sft_eligibility_gate", []string{
			fmt.Sprintf("SFT Gate returned %s for requested target_rung=rung_4_lora.", sftVerdict.Verdict),
			"Exhaust Adaptation Ladder Rungs 1-3 (prompting, json_schema, deterministic rules) or expand corpus to N_train >= 200.",
		})
	}
	stage2Status := "PASS"
	stage2Summary := fmt.Sprintf("SFT gate status=%s; permitted to proceed for target_rung=%s.", sftVerdict.Verdict, targetRung)
	if !sftVerdict.Passed {
		stage2Status = "SOFT_GATE"
		stage2Summary = fmt.Sprintf("SFT soft-gated (%s), which is expected for target_rung=%s (Rung 1-3 prompting/rules).", sftVerdict.Verdict, targetRung)
	}
	if err := recordStage(StageRecord{
		Stage:      "stage_2_sft_eligibility_gate",
		Status:     stage2Status,
		Summary:    stage2Summary,
		DurationMS: time.Since(t1).Milliseconds(),
		Audit:      &sftVerdict,
	}); err != nil {
		return resp, err
	}

	// ---- Stage 3: Baseline Receipt Verification ----
	t2 := time.Now()
	baselineSummary := "No baseline receipt provided (control-plane preflight mode)."
	if strings.TrimSpace(req.BaselineReceiptPath) != "" {
		resolved := resolveRepoPath(cp.Config.RepoRoot, req.BaselineReceiptPath)
		raw, rerr := os.ReadFile(resolved)
		if rerr != nil {
			_ = recordStage(StageRecord{
				Stage:      "stage_3_baseline_eval",
				Status:     "ERROR",
				Summary:    fmt.Sprintf("read baseline receipt %s: %v", resolved, rerr),
				DurationMS: time.Since(t2).Milliseconds(),
			})
			return resp, fmt.Errorf("read baseline receipt: %w", rerr)
		}
		var receiptMeta map[string]any
		if uerr := json.Unmarshal(raw, &receiptMeta); uerr != nil {
			return resp, fmt.Errorf("parse baseline receipt %s: %w", resolved, uerr)
		}
		baselineSummary = fmt.Sprintf("Verified baseline JSON receipt %s (%d bytes, label=%v).",
			filepath.Base(resolved), len(raw), receiptMeta["label"])
	}
	if err := recordStage(StageRecord{
		Stage:      "stage_3_baseline_eval",
		Status:     "PASS",
		Summary:    baselineSummary,
		DurationMS: time.Since(t2).Milliseconds(),
	}); err != nil {
		return resp, err
	}

	// ---- Stage 4: Candidate Proposal (Live Orchestrator or Deterministic DryRun) ----
	t3 := time.Now()
	proposalText := strings.TrimSpace(req.CandidateProposalNote)
	if req.DryRun {
		if proposalText == "" {
			proposalText = fmt.Sprintf(
				"[dry-run] Target rung=%s on dataset=%s; orchestrator=%s, worker=%s, target=%s.",
				targetRung, datasetName, cp.Config.Orchestrator.FullName, cp.Config.Worker.FullName, cp.Config.Target.FullName,
			)
		}
		if err := recordStage(StageRecord{
			Stage:      "stage_4_candidate_proposal",
			Status:     "PASS",
			Summary:    "Recorded deterministic dry-run candidate proposal (no external LLM call).",
			DurationMS: time.Since(t3).Milliseconds(),
			Proposal:   proposalText,
		}); err != nil {
			return resp, err
		}
	} else {
		prompt := fmt.Sprintf(
			"Dataset: %s\nTarget Rung: %s\nTarget Model: %s\nBaseline Summary: %s\nSFT Gate Verdict: %s\n\n"+
				"Propose ONE concise, concrete next experiment step (3-5 bullets) obeying the Adaptation Ladder and zero-PHI guardrails.",
			datasetName, targetRung, cp.Config.Target.FullName, baselineSummary, sftVerdict.Verdict,
		)
		genResp, gerr := genkit.Generate(ctx, cp.Genkit,
			ai.WithModelName(cp.Config.Orchestrator.FullName),
			ai.WithSystem(orchestratorSystemPrompt),
			ai.WithPrompt(prompt),
		)
		if gerr != nil {
			_ = recordStage(StageRecord{
				Stage:      "stage_4_candidate_proposal",
				Status:     "ERROR",
				Summary:    fmt.Sprintf("orchestrator %s failed: %v", cp.Config.Orchestrator.FullName, gerr),
				DurationMS: time.Since(t3).Milliseconds(),
			})
			return resp, gerr
		}
		proposalText = strings.TrimSpace(genResp.Text())
		if err := recordStage(StageRecord{
			Stage:      "stage_4_candidate_proposal",
			Status:     "PASS",
			Summary:    fmt.Sprintf("Generated candidate proposal via orchestrator %s.", cp.Config.Orchestrator.FullName),
			DurationMS: time.Since(t3).Milliseconds(),
			Proposal:   proposalText,
		}); err != nil {
			return resp, err
		}
	}

	// ---- Stage 5: Decoupled Independent Hard-Veto Receipt Auditor ----
	t4 := time.Now()
	if strings.TrimSpace(req.CandidateReportPath) == "" {
		if err := recordStage(StageRecord{
			Stage:      "stage_5_independent_auditor",
			Status:     "SKIPPED",
			Summary:    "No candidate_report_path supplied; awaiting candidate evaluation receipt.",
			DurationMS: time.Since(t4).Milliseconds(),
		}); err != nil {
			return resp, err
		}
		return finalize("READY_FOR_CANDIDATE", targetRung, []string{
			"MPQ-1 split hygiene and SFT eligibility gates passed.",
			"Execute candidate evaluation and re-run Stage 5 Independent Receipt Auditor before promotion.",
		})
	}

	receiptPaths := []string{}
	if strings.TrimSpace(req.BaselineReceiptPath) != "" {
		receiptPaths = append(receiptPaths, req.BaselineReceiptPath)
	}
	if strings.TrimSpace(req.CandidateReceiptPath) != "" {
		receiptPaths = append(receiptPaths, req.CandidateReceiptPath)
	}
	receiptVerdict, err := cp.Auditor.RunReceiptAudit(ctx, ReceiptAuditInput{
		ReportPath:     req.CandidateReportPath,
		ReceiptPaths:   receiptPaths,
		PairedJSONPath: req.PairedReceiptPath,
	})
	if err != nil {
		_ = recordStage(StageRecord{
			Stage:      "stage_5_independent_auditor",
			Status:     "ERROR",
			Summary:    err.Error(),
			DurationMS: time.Since(t4).Milliseconds(),
		})
		return resp, err
	}
	if !receiptVerdict.Passed {
		if err := recordStage(StageRecord{
			Stage:      "stage_5_independent_auditor",
			Status:     "HARD_VETO",
			Summary:    fmt.Sprintf("Independent Receipt Auditor VETO (%d violation(s))", len(receiptVerdict.Violations)),
			DurationMS: time.Since(t4).Milliseconds(),
			Audit:      &receiptVerdict,
		}); err != nil {
			return resp, err
		}
		return finalize("HARD_VETO", "stage_5_independent_auditor", []string{
			"Stage 5 Decoupled Receipt Auditor issued HARD VETO (ungrounded metric or post-hoc rationalization detected).",
			"Candidate promotion is blocked until report figures match authoritative JSON receipts verbatim.",
		})
	}

	if err := recordStage(StageRecord{
		Stage:      "stage_5_independent_auditor",
		Status:     "PASS",
		Summary:    "Independent Receipt Auditor verified 100% receipt grounding and anti-rationalization compliance.",
		DurationMS: time.Since(t4).Milliseconds(),
		Audit:      &receiptVerdict,
	}); err != nil {
		return resp, err
	}

	finalVerdict := "CANDIDATE_APPROVED"
	if req.PairedReceiptPath != "" {
		if retained, ok := checkBaselineRetained(cp.Config.RepoRoot, req.PairedReceiptPath); ok && retained {
			finalVerdict = "NO_GO_BASELINE_RETAINED"
		}
	}

	return finalize(finalVerdict, targetRung, []string{
		fmt.Sprintf("All 5 control-plane stages completed with final verdict: %s.", finalVerdict),
		"Verify ledger JSONL and paired bootstrap 95% CIs before any clinical pilot promotion.",
		"HAI-DEF non-diagnostic notice preserved; zero real PHI permitted.",
	})
}

func resolveRepoPath(repoRoot, p string) string {
	if filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(repoRoot, p)
}

func checkBaselineRetained(repoRoot, pairedPath string) (bool, bool) {
	raw, err := os.ReadFile(resolveRepoPath(repoRoot, pairedPath))
	if err != nil {
		return false, false
	}
	var doc struct {
		BaselineRetained *bool `json:"baseline_retained"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil || doc.BaselineRetained == nil {
		return false, false
	}
	return *doc.BaselineRetained, true
}

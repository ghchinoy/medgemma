package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
)

// ---- Spike 2: Closed-Loop Rung 1-3 Prompt/Boundary Optimization Shootout ----

type ShootoutRequest struct {
	RunID                 string `json:"run_id,omitempty"`
	ArmName               string `json:"arm_name"`                  // e.g. "vertexai_neon_helium" or "local_26b"
	Iterations            int    `json:"iterations,omitempty"`      // default 3
	MaxValRows            int    `json:"max_val_rows,omitempty"`    // default 48
	TargetBaseURL         string `json:"target_base_url,omitempty"` // default http://127.0.0.1:8092/v1
	TargetModel           string `json:"target_model"`              // e.g. medgemma-2-E4B-it-Q8_0.gguf
	BaselineTestReceipt   string `json:"baseline_test_receipt,omitempty"`
	RunFinalBlindTest     bool   `json:"run_final_blind_test"`
	OutputDir             string `json:"output_dir"`
}

type EvalSummary struct {
	OutJSON                string          `json:"out_json"`
	Split                  string          `json:"split"`
	NEval                  int             `json:"n_eval"`
	ExactAccuracyPct       float64         `json:"exact_accuracy_pct"`
	MacroF1                float64         `json:"macro_f1"`
	UnparseablePct         float64         `json:"unparseable_pct"`
	FalseEligiblePct       float64         `json:"false_eligible_pct"`
	GuessesOnIncompletePct float64         `json:"guesses_on_incomplete_pct"`
	SentenceGroundingPct   float64         `json:"sentence_grounding_pct"`
	NotApplicableF1        float64         `json:"not_applicable_f1"`
	AllAspectPass          bool            `json:"all_aspect_pass"`
	WallS                  float64         `json:"wall_s"`
	ErrorSliceSummary      json.RawMessage `json:"error_slice_summary"`
}

type CandidateProposal struct {
	Hypothesis    string `json:"hypothesis"`
	BoundaryRules string `json:"boundary_rules"`
}

type ShootoutIterationRecord struct {
	Iteration          int                `json:"iteration"`
	Role               string             `json:"role"` // "baseline" or "candidate"
	WorkerDiagnosis    string             `json:"worker_diagnosis,omitempty"`
	WorkerLatencyS     float64            `json:"worker_latency_s,omitempty"`
	Proposal           *CandidateProposal `json:"proposal,omitempty"`
	OrchestratorLatS   float64            `json:"orchestrator_latency_s,omitempty"`
	ProposalParseError string             `json:"proposal_parse_error,omitempty"`
	GuardVetoReason    string             `json:"guard_veto_reason,omitempty"`
	ValMetrics         *EvalSummary       `json:"val_metrics,omitempty"`
	RetainedAsBest     bool               `json:"retained_as_best"`
}

type ShootoutResponse struct {
	RunID                 string                    `json:"run_id"`
	ArmName               string                    `json:"arm_name"`
	OrchestratorModel     string                    `json:"orchestrator_model"`
	WorkerModel           string                    `json:"worker_model"`
	TargetModel           string                    `json:"target_model"`
	Iterations            []ShootoutIterationRecord `json:"iterations"`
	BestValIteration      int                       `json:"best_val_iteration"`
	BestValMacroF1        float64                   `json:"best_val_macro_f1"`
	BestValAccuracyPct    float64                   `json:"best_val_accuracy_pct"`
	BestBoundaryRules     string                    `json:"best_boundary_rules"`
	ProposalParseFailures int                       `json:"proposal_parse_failures"`
	GuardVetoes           int                       `json:"guard_vetoes"`
	BlindTestMetrics      *EvalSummary              `json:"blind_test_metrics,omitempty"`
	PairedTestComparison  json.RawMessage           `json:"paired_test_comparison,omitempty"`
	TotalWallS            float64                   `json:"total_wall_s"`
	HITLGate              HITLGate                  `json:"hitl_gate"`
}

var (
	jsonFenceRe     = regexp.MustCompile("(?s)```(?:json)?\\s*(\\{.*?\\})\\s*```")
	patientLeakRe   = regexp.MustCompile(`(?i)\b(?:sigir-\d+|trec-\d+|nct\d{6,}|annotation_id\s*[:=]\s*\d+)\b`)
)

// ParseCandidateProposal extracts a strict CandidateProposal JSON object from orchestrator output.
func ParseCandidateProposal(raw string) (CandidateProposal, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return CandidateProposal{}, fmt.Errorf("empty orchestrator response")
	}
	candidate := trimmed
	if m := jsonFenceRe.FindStringSubmatch(trimmed); len(m) > 1 {
		candidate = m[1]
	} else {
		start := strings.Index(trimmed, "{")
		end := strings.LastIndex(trimmed, "}")
		if start != -1 && end > start {
			candidate = trimmed[start : end+1]
		}
	}
	var prop CandidateProposal
	if err := json.Unmarshal([]byte(candidate), &prop); err != nil {
		return CandidateProposal{}, fmt.Errorf("json decode proposal: %w", err)
	}
	prop.Hypothesis = strings.TrimSpace(prop.Hypothesis)
	prop.BoundaryRules = strings.TrimSpace(prop.BoundaryRules)
	if prop.Hypothesis == "" || prop.BoundaryRules == "" {
		return CandidateProposal{}, fmt.Errorf("proposal missing non-empty hypothesis or boundary_rules")
	}
	return prop, nil
}

// ValidateProposalZeroLeakage vetoes any orchestrator prompt that attempts to memorize
// specific patient IDs, trial IDs, or annotation IDs from the validation error slice.
func ValidateProposalZeroLeakage(prop CandidateProposal) (bool, string) {
	if len(prop.BoundaryRules) > 3500 {
		return false, fmt.Sprintf("boundary_rules too long (%d chars > 3500 cap)", len(prop.BoundaryRules))
	}
	if match := patientLeakRe.FindString(prop.BoundaryRules); match != "" {
		return false, fmt.Sprintf("prompt memorization VETO: detected dataset identifier %q in boundary_rules", match)
	}
	return true, ""
}

// ShouldRetainCandidate enforces deterministic Non-Compensatory Baseline Retention on validation:
// never regress UNPARSEABLE or All-Aspect Pass; among passing (or tied-status) candidates,
// higher Macro-F1 wins with tie-breaking on lower False-Eligible and higher exact accuracy.
func ShouldRetainCandidate(best, cand EvalSummary) bool {
	if cand.UnparseablePct > best.UnparseablePct {
		return false
	}
	if best.AllAspectPass && !cand.AllAspectPass {
		return false
	}
	if !best.AllAspectPass && cand.AllAspectPass {
		return true
	}
	if cand.MacroF1 > best.MacroF1+1e-4 {
		return true
	}
	if cand.MacroF1 >= best.MacroF1-1e-4 {
		if cand.FalseEligiblePct < best.FalseEligiblePct-1e-4 {
			return true
		}
		if cand.ExactAccuracyPct > best.ExactAccuracyPct+1e-4 && cand.FalseEligiblePct <= best.FalseEligiblePct+1e-4 {
			return true
		}
	}
	return false
}

func (cp *SpecializerControlPlane) runTrialGPTEval(
	ctx context.Context,
	split string,
	maxValRows int,
	baseURL, model, label, boundaryRules, outJSON string,
	reuseIfExists bool,
) (EvalSummary, error) {
	scriptPath := filepath.Join(cp.Config.RepoRoot, "scripts", "trialgpt_eval_runner.py")
	args := []string{
		"run", "python", scriptPath, "eval",
		"--split", split,
		"--max-val-rows", strconv.Itoa(maxValRows),
		"--base-url", baseURL,
		"--model", model,
		"--label", label,
		"--out-json", outJSON,
	}
	if reuseIfExists {
		args = append(args, "--reuse-if-exists")
	}
	if strings.TrimSpace(boundaryRules) != "" {
		rulesFile := strings.TrimSuffix(outJSON, ".json") + "_boundary_rules.txt"
		if err := os.MkdirAll(filepath.Dir(rulesFile), 0o755); err != nil {
			return EvalSummary{}, err
		}
		if err := os.WriteFile(rulesFile, []byte(boundaryRules+"\n"), 0o644); err != nil {
			return EvalSummary{}, err
		}
		args = append(args, "--boundary-rules-file", rulesFile)
	}

	cmd := exec.CommandContext(ctx, "uv", args...)
	cmd.Dir = cp.Config.RepoRoot
	cmd.Env = append(os.Environ(), "NO_PROXY=127.0.0.1,localhost", "no_proxy=127.0.0.1,localhost")
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return EvalSummary{}, fmt.Errorf("trialgpt_eval_runner eval failed: %w (stderr=%s)", err, strings.TrimSpace(stderr.String()))
	}
	var sum EvalSummary
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &sum); err != nil {
		return EvalSummary{}, fmt.Errorf("decode trialgpt eval summary: %w (stdout=%s)", err, stdout.String())
	}
	return sum, nil
}

func (cp *SpecializerControlPlane) runTrialGPTPair(
	ctx context.Context,
	baselineJSON, candidateJSON, outJSON string,
) (json.RawMessage, error) {
	scriptPath := filepath.Join(cp.Config.RepoRoot, "scripts", "trialgpt_eval_runner.py")
	cmd := exec.CommandContext(ctx, "uv", "run", "python", scriptPath, "pair",
		"--baseline", baselineJSON,
		"--candidate", candidateJSON,
		"--out-json", outJSON,
	)
	cmd.Dir = cp.Config.RepoRoot
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("trialgpt_eval_runner pair failed: %w (stderr=%s)", err, strings.TrimSpace(stderr.String()))
	}
	return bytes.TrimSpace(stdout.Bytes()), nil
}

// RunRung13Shootout executes the closed-loop 3-iteration Rung 1-3 prompt/boundary optimization
// on disjoint TrialGPT validation patients, then optionally evaluates the retained winner ONCE
// on the blind locked N_test=72 held-out split.
func (cp *SpecializerControlPlane) RunRung13Shootout(ctx context.Context, req ShootoutRequest) (ShootoutResponse, error) {
	tAll := time.Now()
	iters := req.Iterations
	if iters <= 0 {
		iters = 3
	}
	maxVal := req.MaxValRows
	if maxVal <= 0 {
		maxVal = 48
	}
	targetURL := strings.TrimSpace(req.TargetBaseURL)
	if targetURL == "" {
		targetURL = "http://127.0.0.1:8092/v1"
	}
	runID := strings.TrimSpace(req.RunID)
	if runID == "" {
		runID = fmt.Sprintf("shootout_%s_%s", sanitizeRunID(req.ArmName), time.Now().UTC().Format("20060102T150405Z"))
	}
	outDir := req.OutputDir
	if outDir == "" {
		outDir = filepath.Join(cp.Config.LedgerDir, runID)
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return ShootoutResponse{}, err
	}

	resp := ShootoutResponse{
		RunID:             runID,
		ArmName:           req.ArmName,
		OrchestratorModel: cp.Config.Orchestrator.FullName,
		WorkerModel:       cp.Config.Worker.FullName,
		TargetModel:       req.TargetModel,
		Iterations:        []ShootoutIterationRecord{},
	}

	// Iteration 0: Baseline on disjoint validation split (reuse cached iter0 receipt if present).
	baseValJSON := filepath.Join(outDir, "val_iter0_baseline.json")
	bestVal, err := cp.runTrialGPTEval(ctx, "val", maxVal, targetURL, req.TargetModel, req.ArmName+"_iter0_base", "", baseValJSON, true)
	if err != nil {
		return resp, fmt.Errorf("iter 0 baseline eval: %w", err)
	}
	resp.Iterations = append(resp.Iterations, ShootoutIterationRecord{
		Iteration:      0,
		Role:           "baseline",
		ValMetrics:     &bestVal,
		RetainedAsBest: true,
	})
	resp.BestValIteration = 0
	resp.BestValMacroF1 = bestVal.MacroF1
	resp.BestValAccuracyPct = bestVal.ExactAccuracyPct
	bestRules := ""

	historyLines := []string{
		fmt.Sprintf("Iter 0 (Baseline): exact_acc=%.1f%%, macro_f1=%.4f, not_applicable_f1=%.4f, false_eligible=%.1f%%, guesses_incomplete=%.1f%%",
			bestVal.ExactAccuracyPct, bestVal.MacroF1, bestVal.NotApplicableF1, bestVal.FalseEligiblePct, bestVal.GuessesOnIncompletePct),
	}

	// Iterations 1..N: Worker diagnosis -> Orchestrator proposal -> Zero-Leakage Guard -> Local E4B Val Eval.
	for it := 1; it <= iters; it++ {
		rec := ShootoutIterationRecord{Iteration: it, Role: "candidate"}

		// 1. Worker diagnoses top clinical boundary confusions from the best-so-far error slice.
		wStart := time.Now()
		workerPrompt := fmt.Sprintf(
			"You are a concise clinical error-analysis worker. Below are validation metrics and misclassified examples "+
				"from a 6-class clinical trial criterion classifier (labels: included, not included, excluded, not excluded, "+
				"not enough information, not applicable).\n\n"+
				"Best-so-far val metrics:\n%s\n\nError slice JSON:\n%s\n\n"+
				"In <= 6 concise bullet points, diagnose the top 2 systematic boundary confusions (especially 'not applicable' "+
				"vs 'not enough information'/'not excluded', and False-Eligible over-prediction). Never cite patient IDs.",
			strings.Join(historyLines, "\n"), string(bestVal.ErrorSliceSummary),
		)
		wResp, werr := genkit.Generate(ctx, cp.Genkit,
			ai.WithModelName(cp.Config.Worker.FullName),
			ai.WithPrompt(workerPrompt),
		)
		rec.WorkerLatencyS = time.Since(wStart).Seconds()
		if werr != nil {
			rec.WorkerDiagnosis = fmt.Sprintf("worker_error: %v", werr)
		} else {
			rec.WorkerDiagnosis = strings.TrimSpace(wResp.Text())
		}

		// 2. Orchestrator synthesizes a generalized Boundary Rules block as strict JSON.
		oStart := time.Now()
		orchPrompt := fmt.Sprintf(
			"You are optimizing ONLY the 'Additional Boundary Rules' appended to the system prompt of MedGemma 2 E4B "+
				"for 6-class TrialGPT criterion classification (Rung 1-3 prompting, zero fine-tuning).\n\n"+
				"Experiment History:\n%s\n\nCurrent Best Boundary Rules:\n%s\n\nWorker Diagnosis:\n%s\n\n"+
				"Requirements:\n"+
				"1. Produce generalized clinical label-boundary rules (especially clarifying when to output 'not applicable' "+
				"[e.g., sex/age/disease-specific criterion irrelevant to this patient's condition] vs 'not enough information' "+
				"[missing lab/history] vs 'not excluded' [exclusion condition explicitly absent]).\n"+
				"2. NEVER mention specific patient IDs, NCT trial IDs, or annotation IDs.\n"+
				"3. Keep boundary_rules concise (<= 1800 chars, numbered rules).\n"+
				"4. Return ONLY a single JSON object with keys {\"hypothesis\": \"...\", \"boundary_rules\": \"...\"}.",
			strings.Join(historyLines, "\n"),
			fallbackStr(bestRules, "(none yet — base system prompt only)"),
			rec.WorkerDiagnosis,
		)
		oResp, oerr := genkit.Generate(ctx, cp.Genkit,
			ai.WithModelName(cp.Config.Orchestrator.FullName),
			ai.WithSystem(orchestratorSystemPrompt),
			ai.WithPrompt(orchPrompt),
		)
		rec.OrchestratorLatS = time.Since(oStart).Seconds()
		if oerr != nil {
			rec.ProposalParseError = fmt.Sprintf("orchestrator_call_error: %v", oerr)
			resp.ProposalParseFailures++
			resp.Iterations = append(resp.Iterations, rec)
			historyLines = append(historyLines, fmt.Sprintf("Iter %d: FAILED (%s)", it, rec.ProposalParseError))
			continue
		}

		prop, perr := ParseCandidateProposal(oResp.Text())
		if perr != nil {
			rec.ProposalParseError = perr.Error()
			resp.ProposalParseFailures++
			resp.Iterations = append(resp.Iterations, rec)
			historyLines = append(historyLines, fmt.Sprintf("Iter %d: PARSE_ERROR (%s)", it, perr.Error()))
			continue
		}
		rec.Proposal = &prop

		if ok, reason := ValidateProposalZeroLeakage(prop); !ok {
			rec.GuardVetoReason = reason
			resp.GuardVetoes++
			resp.Iterations = append(resp.Iterations, rec)
			historyLines = append(historyLines, fmt.Sprintf("Iter %d: GUARD_VETO (%s)", it, reason))
			continue
		}

		// 3. Evaluate candidate on local MedGemma 2 E4B over disjoint val split.
		candValJSON := filepath.Join(outDir, fmt.Sprintf("val_iter%d_cand.json", it))
		candVal, cerr := cp.runTrialGPTEval(
			ctx, "val", maxVal, targetURL, req.TargetModel,
			fmt.Sprintf("%s_iter%d", req.ArmName, it), prop.BoundaryRules, candValJSON, false,
		)
		if cerr != nil {
			rec.ProposalParseError = fmt.Sprintf("val_eval_error: %v", cerr)
			resp.Iterations = append(resp.Iterations, rec)
			continue
		}
		rec.ValMetrics = &candVal

		if ShouldRetainCandidate(bestVal, candVal) {
			rec.RetainedAsBest = true
			bestVal = candVal
			bestRules = prop.BoundaryRules
			resp.BestValIteration = it
			resp.BestValMacroF1 = candVal.MacroF1
			resp.BestValAccuracyPct = candVal.ExactAccuracyPct
			resp.BestBoundaryRules = bestRules
		}

		historyLines = append(historyLines, fmt.Sprintf(
			"Iter %d (retained=%t): exact_acc=%.1f%%, macro_f1=%.4f, not_applicable_f1=%.4f, false_eligible=%.1f%%, guesses_incomplete=%.1f%% | hypothesis=%s",
			it, rec.RetainedAsBest, candVal.ExactAccuracyPct, candVal.MacroF1, candVal.NotApplicableF1,
			candVal.FalseEligiblePct, candVal.GuessesOnIncompletePct, prop.Hypothesis,
		))
		resp.Iterations = append(resp.Iterations, rec)
	}

	// Final Blind Held-Out Test Evaluation (ONLY ONCE, never seen by optimizer!).
	if req.RunFinalBlindTest {
		testOut := filepath.Join(outDir, fmt.Sprintf("test_blind_%s.json", sanitizeRunID(req.ArmName)))
		testSum, terr := cp.runTrialGPTEval(
			ctx, "test", maxVal, targetURL, req.TargetModel,
			fmt.Sprintf("%s_best_iter%d_blind_test", req.ArmName, resp.BestValIteration),
			bestRules, testOut, false,
		)
		if terr != nil {
			return resp, fmt.Errorf("blind test eval: %w", terr)
		}
		resp.BlindTestMetrics = &testSum

		if strings.TrimSpace(req.BaselineTestReceipt) != "" {
			pairOut := filepath.Join(outDir, fmt.Sprintf("paired_test_%s.json", sanitizeRunID(req.ArmName)))
			paired, perr := cp.runTrialGPTPair(ctx, resolveRepoPath(cp.Config.RepoRoot, req.BaselineTestReceipt), testOut, pairOut)
			if perr != nil {
				return resp, fmt.Errorf("paired blind test comparison: %w", perr)
			}
			resp.PairedTestComparison = paired
		}
	}

	resp.TotalWallS = time.Since(tAll).Seconds()
	resp.HITLGate = newHITLGate([]string{
		fmt.Sprintf("Arm=%s (orchestrator=%s, worker=%s, target=%s)", req.ArmName, resp.OrchestratorModel, resp.WorkerModel, resp.TargetModel),
		fmt.Sprintf("Best val iteration=%d (Macro-F1=%.4f, Exact Acc=%.1f%%); guard_vetoes=%d, parse_failures=%d",
			resp.BestValIteration, resp.BestValMacroF1, resp.BestValAccuracyPct, resp.GuardVetoes, resp.ProposalParseFailures),
		"Verify blind held-out paired bootstrap 95% CIs and Baseline Retention before promoting any prompt.",
	})

	summaryFile := filepath.Join(outDir, fmt.Sprintf("shootout_%s_summary.json", sanitizeRunID(req.ArmName)))
	if raw, merr := json.MarshalIndent(resp, "", "  "); merr == nil {
		_ = os.WriteFile(summaryFile, append(raw, '\n'), 0o644)
	}
	return resp, nil
}

func fallbackStr(v, fb string) string {
	if strings.TrimSpace(v) == "" {
		return fb
	}
	return v
}

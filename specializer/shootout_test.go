package main

import "testing"

func TestParseCandidateProposalAndZeroLeakageGuard(t *testing.T) {
	raw := "```json\n{\"hypothesis\":\"Clarify not applicable for sex-specific criteria\",\"boundary_rules\":\"1. Use not applicable when criterion targets a different sex or unrelated condition.\"}\n```"
	prop, err := ParseCandidateProposal(raw)
	if err != nil {
		t.Fatalf("ParseCandidateProposal failed: %v", err)
	}
	if ok, reason := ValidateProposalZeroLeakage(prop); !ok {
		t.Fatalf("expected valid clean proposal, got veto: %s", reason)
	}

	// Leaking a TrialGPT patient/trial ID or PubMedQA PMID must be vetoed deterministically.
	leaky := CandidateProposal{
		Hypothesis:    "Memorize patient",
		BoundaryRules: "For patient sigir-20141, always output not applicable.",
	}
	if ok, _ := ValidateProposalZeroLeakage(leaky); ok {
		t.Fatalf("expected zero-leakage guard to veto patient ID memorization")
	}

	leakyPMID := CandidateProposal{
		Hypothesis:    "Memorize PubMed study",
		BoundaryRules: "For PMID 21645374, always output yes.",
	}
	if ok, _ := ValidateProposalZeroLeakage(leakyPMID); ok {
		t.Fatalf("expected zero-leakage guard to veto PMID memorization")
	}
}

func TestEvalRunnerScriptRouting(t *testing.T) {
	cp, _ := newTestControlPlane(t)
	if got := cp.evalRunnerScript("trialgpt"); got == "" || got[len(got)-len("trialgpt_eval_runner.py"):] != "trialgpt_eval_runner.py" {
		t.Fatalf("unexpected trialgpt runner: %s", got)
	}
	if got := cp.evalRunnerScript("pubmedqa"); got == "" || got[len(got)-len("pubmedqa_eval_runner.py"):] != "pubmedqa_eval_runner.py" {
		t.Fatalf("unexpected pubmedqa runner: %s", got)
	}
}

func TestShouldRetainCandidateBaselineRetention(t *testing.T) {
	base := EvalSummary{MacroF1: 0.50, ExactAccuracyPct: 52.0, FalseEligiblePct: 25.0, UnparseablePct: 0.0}
	better := EvalSummary{MacroF1: 0.58, ExactAccuracyPct: 60.0, FalseEligiblePct: 20.0, UnparseablePct: 0.0}
	worse := EvalSummary{MacroF1: 0.48, ExactAccuracyPct: 55.0, FalseEligiblePct: 20.0, UnparseablePct: 0.0}
	unparseable := EvalSummary{MacroF1: 0.65, ExactAccuracyPct: 70.0, FalseEligiblePct: 10.0, UnparseablePct: 2.0}

	if !ShouldRetainCandidate(base, better) {
		t.Fatalf("expected higher Macro-F1 candidate to be retained")
	}
	if ShouldRetainCandidate(base, worse) {
		t.Fatalf("expected lower Macro-F1 candidate to be rejected (Baseline Retention)")
	}
	if ShouldRetainCandidate(base, unparseable) {
		t.Fatalf("expected candidate with regressed UNPARSEABLE rate to be rejected")
	}

	passing := EvalSummary{MacroF1: 0.61, ExactAccuracyPct: 69.4, FalseEligiblePct: 13.3, UnparseablePct: 0.0, AllAspectPass: true}
	higherButFailing := EvalSummary{MacroF1: 0.67, ExactAccuracyPct: 72.2, FalseEligiblePct: 26.7, UnparseablePct: 0.0, AllAspectPass: false}
	if !ShouldRetainCandidate(base, passing) {
		t.Fatalf("expected All-Aspect-Pass candidate to beat non-passing baseline")
	}
	if ShouldRetainCandidate(passing, higherButFailing) {
		t.Fatalf("expected Non-Compensatory All-Aspect Pass to block False-Eligible regression")
	}
}

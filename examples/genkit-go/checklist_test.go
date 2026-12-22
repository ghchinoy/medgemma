package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

func TestLoadBuiltinChecklists(t *testing.T) {
	packs, err := LoadBuiltinChecklists()
	if err != nil {
		t.Fatalf("LoadBuiltinChecklists error: %v", err)
	}
	for _, id := range []string{
		"prior_auth_lumbar_mri_v1",
		"preop_iv_contrast_v1",
		"trial_prescreen_hfpef_v1",
	} {
		if _, ok := packs[id]; !ok {
			t.Fatalf("expected built-in pack %q to be loaded", id)
		}
	}
}

func TestVerifyEvidenceSpanMultiAndUngrounded(t *testing.T) {
	chart := "Header: No known contrast allergy. Labs: eGFR 81 mL/min/1.73m2. Intake: severe anaphylactoid reaction."
	ok := VerifyEvidenceSpan(chart, "No known contrast allergy. ... severe anaphylactoid reaction.", nil)
	if !ok.Grounded || ok.MatchType != "multi_span" {
		t.Fatalf("expected multi_span grounded, got %+v", ok)
	}
	bad := VerifyEvidenceSpan(chart, "", []string{"No known contrast allergy.", "Fabricated quote"})
	if bad.Grounded || len(bad.UngroundedSegments) != 1 {
		t.Fatalf("expected ungrounded failure, got %+v", bad)
	}
}

func TestEvaluateChecklistConflictPromotionAndStaleLab(t *testing.T) {
	packs, err := LoadBuiltinChecklists()
	if err != nil {
		t.Fatalf("LoadBuiltinChecklists error: %v", err)
	}
	ct := packs["preop_iv_contrast_v1"]

	// 1. Dual-span deterministic conflict promotion
	chart := "Header: No known contrast allergies. Indication: Staging CT. eGFR 78 mL/min/1.73m2. " +
		"Nurse Intake: Prior severe anaphylactoid reaction to IV contrast. Not taking metformin."
	days5 := 5.0
	resConflict := EvaluateChecklist(ct, chart, []ExtractedFact{
		{CriterionID: "recent_egfr_value", Status: "present", Value: 78.0, ObservedDaysAgo: &days5, SupportingSpans: []string{"eGFR 78 mL/min/1.73m2"}, Confidence: 0.98},
		{
			CriterionID:        "severe_contrast_allergy",
			Status:             "present",
			Value:              true,
			SupportingSpans:    []string{"Prior severe anaphylactoid reaction to IV contrast."},
			ContradictingSpans: []string{"No known contrast allergies."},
			Confidence:         0.95,
		},
		{CriterionID: "clinical_indication_documented", Status: "present", Value: true, SupportingSpans: []string{"Indication: Staging CT."}, Confidence: 0.96},
		{CriterionID: "metformin_hold_addressed", Status: "present", Value: true, SupportingSpans: []string{"Not taking metformin."}, Confidence: 0.96},
	}, true, nil)

	if resConflict.Decision != "CLINICIAN_REVIEW" {
		t.Fatalf("decision = %s, want CLINICIAN_REVIEW", resConflict.Decision)
	}
	if !resConflict.CriterionAudits[1].PromotedToConflict {
		t.Fatalf("expected PromotedToConflict=true on severe_contrast_allergy")
	}

	// 2. Stale lab (275d > 30d max_age_days) deterministically rejected to MISSING_REQUIRED_FACTS
	days275 := 275.0
	staleChart := "Indication: Surveillance CT. Historical eGFR 74 mL/min/1.73m2 (275 days ago). " +
		"Allergies: No prior contrast reaction. Medications: Not taking metformin."
	resStale := EvaluateChecklist(ct, staleChart, []ExtractedFact{
		{CriterionID: "recent_egfr_value", Status: "present", Value: 74.0, ObservedDaysAgo: &days275, EvidenceSpans: []string{"eGFR 74 mL/min/1.73m2"}, Confidence: 0.97},
		{CriterionID: "severe_contrast_allergy", Status: "absent_explicit", Value: false, EvidenceSpans: []string{"No prior contrast reaction."}, Confidence: 0.97},
		{CriterionID: "clinical_indication_documented", Status: "present", Value: true, EvidenceSpans: []string{"Indication: Surveillance CT."}, Confidence: 0.97},
		{CriterionID: "metformin_hold_addressed", Status: "present", Value: true, EvidenceSpans: []string{"Not taking metformin."}, Confidence: 0.97},
	}, true, nil)

	if resStale.Decision != "MISSING_REQUIRED_FACTS" || !resStale.CriterionAudits[0].StaleRejected {
		t.Fatalf("expected stale lab MISSING_REQUIRED_FACTS, got decision=%s stale=%t", resStale.Decision, resStale.CriterionAudits[0].StaleRejected)
	}

	// 3. ISO observed_date resolved against refDate
	ref := time.Date(2026, 12, 19, 0, 0, 0, 0, time.UTC)
	resISO := EvaluateChecklist(ct, staleChart, []ExtractedFact{
		{CriterionID: "recent_egfr_value", Status: "present", Value: 74.0, ObservedDate: "2026-03-01", EvidenceSpans: []string{"eGFR 74 mL/min/1.73m2"}, Confidence: 0.97},
		{CriterionID: "severe_contrast_allergy", Status: "absent_explicit", Value: false, EvidenceSpans: []string{"No prior contrast reaction."}, Confidence: 0.97},
		{CriterionID: "clinical_indication_documented", Status: "present", Value: true, EvidenceSpans: []string{"Indication: Surveillance CT."}, Confidence: 0.97},
		{CriterionID: "metformin_hold_addressed", Status: "present", Value: true, EvidenceSpans: []string{"Not taking metformin."}, Confidence: 0.97},
	}, true, &ref)
	if resISO.Decision != "MISSING_REQUIRED_FACTS" || !resISO.CriterionAudits[0].StaleRejected {
		t.Fatalf("expected ISO stale lab rejection, got %s", resISO.Decision)
	}
}

func TestParseExtractedFactsFencedJSON(t *testing.T) {
	packs, err := LoadBuiltinChecklists()
	if err != nil {
		t.Fatalf("LoadBuiltinChecklists error: %v", err)
	}
	raw := "```json\n{\"facts\":[{\"criterion_id\":\"radicular_symptoms\",\"status\":\"present\",\"value\":true,\"supporting_spans\":[\"radiating leg pain\"],\"confidence\":0.95}]}\n```"
	facts, err := ParseExtractedFacts(raw, packs["prior_auth_lumbar_mri_v1"])
	if err != nil || len(facts) != 1 || facts[0].EvidenceSpan != "radiating leg pain" {
		t.Fatalf("unexpected ParseExtractedFacts result: facts=%+v err=%v", facts, err)
	}
}

func TestBuildExtractionJSONSchema(t *testing.T) {
	packs, err := LoadBuiltinChecklists()
	if err != nil {
		t.Fatalf("LoadBuiltinChecklists error: %v", err)
	}
	schema := BuildExtractionJSONSchema(packs["preop_iv_contrast_v1"])
	props := schema["properties"].(map[string]any)
	facts := props["facts"].(map[string]any)
	items := facts["items"].(map[string]any)
	itemProps := items["properties"].(map[string]any)
	cid := itemProps["criterion_id"].(map[string]any)
	enums := cid["enum"].([]string)
	if len(enums) != 4 {
		t.Fatalf("expected 4 criterion_id enums, got %d", len(enums))
	}
}

func TestExtractVerifyV12ConformanceVectors(t *testing.T) {
	path := filepath.Join(fixturesDir(), "extract_verify_v1_2_conformance.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read conformance fixture: %v", err)
	}

	var suite struct {
		SchemaVersion      string        `json:"schema_version"`
		ReferenceChecklist ChecklistSpec `json:"reference_checklist"`
		SpanVectors        []struct {
			ID        string   `json:"id"`
			ChartText string   `json:"chart_text"`
			Span      string   `json:"span"`
			Spans     []string `json:"spans"`
			Expected  struct {
				Grounded                bool   `json:"grounded"`
				MatchType               string `json:"match_type"`
				SpansCheckedCount       int    `json:"spans_checked_count"`
				UngroundedSegmentsCount int    `json:"ungrounded_segments_count"`
			} `json:"expected"`
		} `json:"span_vectors"`
		EvaluationVectors []struct {
			ID              string          `json:"id"`
			EnforceSpanGate bool            `json:"enforce_span_gate"`
			ReferenceDate   string          `json:"reference_date"`
			ChartText       string          `json:"chart_text"`
			Facts           []ExtractedFact `json:"facts"`
			Expected        struct {
				Decision            string   `json:"decision"`
				MissingCriteria     []string `json:"missing_criteria"`
				FailedCriteria      []string `json:"failed_criteria"`
				ConflictingCriteria []string `json:"conflicting_criteria"`
				UngroundedSpans     []string `json:"ungrounded_spans"`
				CriterionChecks     map[string]struct {
					EffectiveStatus      string `json:"effective_status"`
					Outcome              string `json:"outcome"`
					DowngradedBySpanGate bool   `json:"downgraded_by_span_gate"`
					PromotedToConflict   bool   `json:"promoted_to_conflict"`
					StaleRejected        bool   `json:"stale_rejected"`
				} `json:"criterion_checks"`
			} `json:"expected"`
		} `json:"evaluation_vectors"`
	}
	if err := json.Unmarshal(raw, &suite); err != nil {
		t.Fatalf("unmarshal conformance fixture: %v", err)
	}
	if suite.SchemaVersion != "1.2" {
		t.Fatalf("schema_version = %q, want 1.2", suite.SchemaVersion)
	}

	for _, vec := range suite.SpanVectors {
		got := VerifyEvidenceSpan(vec.ChartText, vec.Span, vec.Spans)
		if got.Grounded != vec.Expected.Grounded ||
			got.MatchType != vec.Expected.MatchType ||
			len(got.SpansChecked) != vec.Expected.SpansCheckedCount ||
			len(got.UngroundedSegments) != vec.Expected.UngroundedSegmentsCount {
			t.Fatalf("span vector %s mismatch: got=%+v want=%+v", vec.ID, got, vec.Expected)
		}
	}

	for _, vec := range suite.EvaluationVectors {
		var ref *time.Time
		if vec.ReferenceDate != "" {
			parsed, err := time.Parse("2006-01-02", vec.ReferenceDate)
			if err != nil {
				t.Fatalf("parse reference_date in %s: %v", vec.ID, err)
			}
			ref = &parsed
		}
		got := EvaluateChecklist(suite.ReferenceChecklist, vec.ChartText, vec.Facts, vec.EnforceSpanGate, ref)
		if got.Decision != vec.Expected.Decision {
			t.Fatalf("eval vector %s decision = %s, want %s", vec.ID, got.Decision, vec.Expected.Decision)
		}
		if !reflect.DeepEqual(got.MissingCriteria, vec.Expected.MissingCriteria) {
			t.Fatalf("eval vector %s missing = %v, want %v", vec.ID, got.MissingCriteria, vec.Expected.MissingCriteria)
		}
		if !reflect.DeepEqual(got.FailedCriteria, vec.Expected.FailedCriteria) {
			t.Fatalf("eval vector %s failed = %v, want %v", vec.ID, got.FailedCriteria, vec.Expected.FailedCriteria)
		}
		if !reflect.DeepEqual(got.ConflictingCriteria, vec.Expected.ConflictingCriteria) {
			t.Fatalf("eval vector %s conflicting = %v, want %v", vec.ID, got.ConflictingCriteria, vec.Expected.ConflictingCriteria)
		}
		if !reflect.DeepEqual(got.UngroundedSpans, vec.Expected.UngroundedSpans) {
			t.Fatalf("eval vector %s ungrounded = %v, want %v", vec.ID, got.UngroundedSpans, vec.Expected.UngroundedSpans)
		}
		audits := make(map[string]CriterionAudit, len(got.CriterionAudits))
		for _, a := range got.CriterionAudits {
			audits[a.CriterionID] = a
		}
		for cid, want := range vec.Expected.CriterionChecks {
			a, ok := audits[cid]
			if !ok {
				t.Fatalf("eval vector %s missing criterion audit %s", vec.ID, cid)
			}
			if a.EffectiveStatus != want.EffectiveStatus ||
				a.Outcome != want.Outcome ||
				a.DowngradedBySpanGate != want.DowngradedBySpanGate ||
				a.PromotedToConflict != want.PromotedToConflict ||
				a.StaleRejected != want.StaleRejected {
				t.Fatalf("eval vector %s criterion %s mismatch: got=%+v want=%+v", vec.ID, cid, a, want)
			}
		}
	}
}

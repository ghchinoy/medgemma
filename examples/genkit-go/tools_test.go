package main

import (
	"testing"
)

func TestCalculateCURB65(t *testing.T) {
	got := CalculateCURB65(CURB65Input{
		Confusion:       false,
		BUNMgDL:         24.0,
		RespiratoryRate: 32,
		SBPMmHg:         110,
		DBPMmHg:         68,
		Age:             72,
	})
	if got.Score != 3 {
		t.Fatalf("CURB-65 score = %d, want 3", got.Score)
	}
}

func TestCalculateCHA2DS2VASc(t *testing.T) {
	got := CalculateCHA2DS2VASc(CHA2DS2VAScInput{
		Age:             76,
		Sex:             "female",
		CHF:             false,
		Hypertension:    true,
		Diabetes:        true,
		StrokeTIATE:     false,
		VascularDisease: false,
	})
	if got.Score != 5 {
		t.Fatalf("CHA2DS2-VASc score = %d, want 5", got.Score)
	}
}

func TestCalculateCKDEPIEGFR(t *testing.T) {
	got := CalculateCKDEPIEGFR(EGFRInput{
		SerumCreatinineMgDL: 1.48,
		Age:                 76,
		Sex:                 "female",
	})
	if got.EGFR < 34.0 || got.EGFR > 40.0 {
		t.Fatalf("CKD-EPI eGFR = %.1f, want between 34.0 and 40.0", got.EGFR)
	}
}

func TestSearchClinicalGuidelinesAndCitations(t *testing.T) {
	docs, err := SearchClinicalGuidelines(GuidelineSearchInput{
		Query: "metformin chronic kidney disease eGFR",
	})
	if err != nil {
		t.Fatalf("SearchClinicalGuidelines error: %v", err)
	}
	if len(docs) == 0 || docs[0].SourceID != "KDIGO-CKD-2024-METFORMIN" {
		t.Fatalf("unexpected top guideline: %+v", docs)
	}

	retrieved := map[string]struct{}{"KDIGO-CKD-2024-METFORMIN": {}}
	okAudit := VerifyCitations("Reduce dose [Source: KDIGO-CKD-2024-METFORMIN].", retrieved)
	if !okAudit.CitationGatePassed {
		t.Fatalf("expected citation gate pass, got %+v", okAudit)
	}
	badAudit := VerifyCitations("See [Source: FAKE-999].", retrieved)
	if badAudit.CitationGatePassed {
		t.Fatalf("expected citation gate fail on ungrounded ID, got %+v", badAudit)
	}
}

func TestGetSyntheticFHIRSummary(t *testing.T) {
	summary, err := GetSyntheticFHIRSummary()
	if err != nil {
		t.Fatalf("GetSyntheticFHIRSummary error: %v", err)
	}
	labs, ok := summary["labs"].([]map[string]any)
	if !ok || len(labs) != 4 {
		t.Fatalf("expected 4 synthetic labs, got %d", len(labs))
	}
}

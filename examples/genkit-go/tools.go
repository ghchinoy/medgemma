package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// HITLGate enforces mandatory clinician-in-the-loop verification under HAI-DEF framing.
type HITLGate struct {
	RequiresClinicianSignoff bool     `json:"requires_clinician_signoff"`
	SOC2018Group             string   `json:"soc_2018_group"`
	NonDiagnosticNotice      string   `json:"non_diagnostic_notice"`
	VerificationChecklist    []string `json:"verification_checklist"`
}

func NewHITLGate(checklist []string) HITLGate {
	return HITLGate{
		RequiresClinicianSignoff: true,
		SOC2018Group:             "29-1000 Healthcare Diagnosing or Treating Practitioners",
		NonDiagnosticNotice: "HAI-DEF research prototype only. Independent clinician verification " +
			"of all extracted inputs, deterministic tool outputs, and clinical context is mandatory.",
		VerificationChecklist: checklist,
	}
}

// ---- Deterministic Clinical Calculators ----

type CURB65Input struct {
	Confusion       bool    `json:"confusion"`
	BUNMgDL         float64 `json:"bun_mg_dl"`
	RespiratoryRate int     `json:"respiratory_rate"`
	SBPMmHg         int     `json:"sbp_mmhg"`
	DBPMmHg         int     `json:"dbp_mmhg"`
	Age             int     `json:"age"`
}

type CURB65Output struct {
	Calculator   string `json:"calculator"`
	Score        int    `json:"score"`
	MaxScore     int    `json:"max_score"`
	SeverityTier string `json:"severity_tier"`
}

func CalculateCURB65(in CURB65Input) CURB65Output {
	score := 0
	if in.Confusion {
		score++
	}
	if in.BUNMgDL > 19.0 {
		score++
	}
	if in.RespiratoryRate >= 30 {
		score++
	}
	if in.SBPMmHg < 90 || in.DBPMmHg <= 60 {
		score++
	}
	if in.Age >= 65 {
		score++
	}
	tier := "severe (3-5)"
	if score <= 1 {
		tier = "low (0-1)"
	} else if score == 2 {
		tier = "moderate (2)"
	}
	return CURB65Output{
		Calculator:   "CURB-65",
		Score:        score,
		MaxScore:     5,
		SeverityTier: tier,
	}
}

type CHA2DS2VAScInput struct {
	Age             int    `json:"age"`
	Sex             string `json:"sex"`
	CHF             bool   `json:"chf"`
	Hypertension    bool   `json:"hypertension"`
	Diabetes        bool   `json:"diabetes"`
	StrokeTIATE     bool   `json:"stroke_tia_te"`
	VascularDisease bool   `json:"vascular_disease"`
}

type ScoreOutput struct {
	Calculator string `json:"calculator"`
	Score      int    `json:"score"`
	MaxScore   int    `json:"max_score"`
}

func CalculateCHA2DS2VASc(in CHA2DS2VAScInput) ScoreOutput {
	score := 0
	if in.CHF {
		score++
	}
	if in.Hypertension {
		score++
	}
	if in.Age >= 75 {
		score += 2
	} else if in.Age >= 65 {
		score++
	}
	if in.Diabetes {
		score++
	}
	if in.StrokeTIATE {
		score += 2
	}
	if in.VascularDisease {
		score++
	}
	if strings.EqualFold(in.Sex, "female") {
		score++
	}
	return ScoreOutput{Calculator: "CHA2DS2-VASc", Score: score, MaxScore: 9}
}

type EGFRInput struct {
	SerumCreatinineMgDL float64 `json:"serum_creatinine_mg_dl"`
	Age                 int     `json:"age"`
	Sex                 string  `json:"sex"`
}

type EGFROutput struct {
	Calculator string  `json:"calculator"`
	EGFR       float64 `json:"egfr_ml_min_1_73m2"`
	Formula    string  `json:"formula"`
}

// CalculateCKDEPIEGFR computes the 2021 race-free CKD-EPI eGFR equation.
func CalculateCKDEPIEGFR(in EGFRInput) EGFROutput {
	isFemale := strings.EqualFold(in.Sex, "female")
	kappa, alpha, sexFactor := 0.9, -0.302, 1.0
	if isFemale {
		kappa, alpha, sexFactor = 0.7, -0.241, 1.012
	}
	ratio := in.SerumCreatinineMgDL / kappa
	egfr := 142.0 * math.Pow(math.Min(ratio, 1.0), alpha) * math.Pow(math.Max(ratio, 1.0), -1.200) * math.Pow(0.9938, float64(in.Age)) * sexFactor
	return EGFROutput{
		Calculator: "CKD-EPI 2021 eGFR",
		EGFR:       math.Round(egfr*10) / 10,
		Formula:    "2021 race-free CKD-EPI",
	}
}

// ---- Local Clinical Guidelines & Citation Gate ----

type GuidelineDoc struct {
	SourceID     string `json:"source_id"`
	Organization string `json:"organization"`
	Year         int    `json:"year"`
	Topic        string `json:"topic"`
	Title        string `json:"title"`
	Passage      string `json:"passage"`
}

type GuidelineSearchInput struct {
	Query      string `json:"query"`
	MaxResults int    `json:"max_results,omitempty"`
}

type CitationAudit struct {
	CitedIDs            []string `json:"cited_ids"`
	GroundedIDs         []string `json:"grounded_ids"`
	UngroundedIDs       []string `json:"ungrounded_ids"`
	CitationGatePassed  bool     `json:"citation_gate_passed"`
}

var (
	tokenRe    = regexp.MustCompile(`[a-z0-9]+`)
	citationRe = regexp.MustCompile(`\[Source:\s*([A-Za-z0-9_-]+)\]`)
)

func fixturesDir() string {
	if env := os.Getenv("MEDGEMMA_FIXTURES_DIR"); env != "" {
		return env
	}
	return filepath.Join("..", "..", "workflows", "fixtures")
}

func SearchClinicalGuidelines(in GuidelineSearchInput) ([]GuidelineDoc, error) {
	raw, err := os.ReadFile(filepath.Join(fixturesDir(), "guidelines.json"))
	if err != nil {
		return nil, fmt.Errorf("read guidelines fixture: %w", err)
	}
	var corpus []GuidelineDoc
	if err := json.Unmarshal(raw, &corpus); err != nil {
		return nil, fmt.Errorf("parse guidelines fixture: %w", err)
	}
	maxRes := in.MaxResults
	if maxRes <= 0 {
		maxRes = 2
	}

	qTokens := map[string]struct{}{}
	for _, t := range tokenRe.FindAllString(strings.ToLower(in.Query), -1) {
		if len(t) > 2 {
			qTokens[t] = struct{}{}
		}
	}

	type scoredDoc struct {
		score int
		doc   GuidelineDoc
	}
	var hits []scoredDoc
	for _, doc := range corpus {
		hay := strings.ToLower(doc.Topic + " " + doc.Title + " " + doc.Passage)
		seen := map[string]struct{}{}
		score := 0
		for _, t := range tokenRe.FindAllString(hay, -1) {
			if _, ok := qTokens[t]; ok {
				if _, dup := seen[t]; !dup {
					seen[t] = struct{}{}
					score++
				}
			}
		}
		if score > 0 {
			hits = append(hits, scoredDoc{score: score, doc: doc})
		}
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].score > hits[j].score })
	if len(hits) > maxRes {
		hits = hits[:maxRes]
	}
	out := make([]GuidelineDoc, 0, len(hits))
	for _, h := range hits {
		out = append(out, h.doc)
	}
	return out, nil
}

func VerifyCitations(text string, retrieved map[string]struct{}) CitationAudit {
	matches := citationRe.FindAllStringSubmatch(text, -1)
	citedSet := map[string]struct{}{}
	for _, m := range matches {
		if len(m) > 1 {
			citedSet[m[1]] = struct{}{}
		}
	}
	var cited, grounded, ungrounded []string
	for id := range citedSet {
		cited = append(cited, id)
		if _, ok := retrieved[id]; ok {
			grounded = append(grounded, id)
		} else {
			ungrounded = append(ungrounded, id)
		}
	}
	sort.Strings(cited)
	sort.Strings(grounded)
	sort.Strings(ungrounded)
	return CitationAudit{
		CitedIDs:           cited,
		GroundedIDs:        grounded,
		UngroundedIDs:      ungrounded,
		CitationGatePassed: len(grounded) > 0 && len(ungrounded) == 0,
	}
}

// ---- Synthetic FHIR R4 Bundle Readers (Zero Real PHI) ----

type fhirBundle struct {
	Entry []struct {
		Resource map[string]any `json:"resource"`
	} `json:"entry"`
}

func loadFHIRResources(resourceType string) ([]map[string]any, error) {
	raw, err := os.ReadFile(filepath.Join(fixturesDir(), "synthetic_fhir_bundle.json"))
	if err != nil {
		return nil, fmt.Errorf("read synthetic FHIR bundle: %w", err)
	}
	var b fhirBundle
	if err := json.Unmarshal(raw, &b); err != nil {
		return nil, fmt.Errorf("parse synthetic FHIR bundle: %w", err)
	}
	var out []map[string]any
	for _, e := range b.Entry {
		if rt, _ := e.Resource["resourceType"].(string); rt == resourceType {
			out = append(out, e.Resource)
		}
	}
	return out, nil
}

type EmptyInput struct{}

func GetSyntheticFHIRSummary() (map[string]any, error) {
	patients, err := loadFHIRResources("Patient")
	if err != nil {
		return nil, err
	}
	conditions, err := loadFHIRResources("Condition")
	if err != nil {
		return nil, err
	}
	meds, err := loadFHIRResources("MedicationRequest")
	if err != nil {
		return nil, err
	}
	labs, err := loadFHIRResources("Observation")
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"notice":      "100% synthetic FHIR R4 bundle; zero real PHI.",
		"patient":     patients,
		"conditions":  conditions,
		"medications": meds,
		"labs":        labs,
	}, nil
}

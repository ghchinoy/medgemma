package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const extractorSystemPrompt = "You are MedGemma 2 acting strictly as a grounded clinical chart " +
	"fact extractor under clinician oversight (HAI-DEF non-diagnostic research assistant). " +
	"Your ONLY job is to read the provided clinical chart and report whether each requested " +
	"fact is documented. Do NOT make coverage, eligibility, or clinical decisions.\n\n" +
	"Strict epistemic rules:\n" +
	"1. Use status='present' ONLY when the chart explicitly documents the fact as present or " +
	"provides the numeric/categorical measurement.\n" +
	"2. Use status='absent_explicit' ONLY for clinical pertinent negatives or explicit refusals " +
	"(e.g., 'denies bowel/bladder incontinence', 'no known contrast allergy', 'not on dialysis').\n" +
	"3. Use status='not_documented' whenever the fact is omitted, unknown, ordered/pending " +
	"without results, OR explicitly noted as not performed / not available in today's chart. " +
	"NEVER guess, assume, or infer unstated facts.\n" +
	"4. ALWAYS scan the entire chart (headers, templated ROS, HPI, labs, and later addenda) " +
	"for contradictions. Copy quotes showing the fact/condition is present into " +
	"'supporting_spans' and quotes denying it or reporting a conflicting value into " +
	"'contradicting_spans'. Whenever two sections disagree, include BOTH exact quotes and set " +
	"status='conflicting'.\n" +
	"5. Whenever status is NOT 'not_documented', copy verbatim substring(s) from the chart into " +
	"'evidence_spans' (and supporting_spans/contradicting_spans). Never paraphrase.\n" +
	"6. If a criterion specifies max_age_days and an age in days is stated, extract numeric " +
	"'observed_days_ago' or ISO 'observed_date' so the deterministic engine checks recency.\n" +
	"7. Return ONLY valid JSON matching the requested schema."

// ---- Declarative Checklist Pack Schema (shared with workflows/fixtures/checklists/*.json) ----

type RuleSpec struct {
	Operator      string   `json:"operator"`
	Threshold     *float64 `json:"threshold,omitempty"`
	AllowedValues []string `json:"allowed_values,omitempty"`
	Unit          string   `json:"unit,omitempty"`
	AbsentMeans   string   `json:"absent_means,omitempty"`
	MaxAgeDays    *int     `json:"max_age_days,omitempty"`
}

type CriterionSpec struct {
	CriterionID        string   `json:"criterion_id"`
	Label              string   `json:"label"`
	PolicyQuote        string   `json:"policy_quote"`
	ExtractionQuestion string   `json:"extraction_question"`
	ExpectedType       string   `json:"expected_type"`
	Rule               RuleSpec `json:"rule"`
	Required           bool     `json:"required"`
}

type ChecklistSpec struct {
	PackID              string          `json:"pack_id"`
	Title               string          `json:"title"`
	Domain              string          `json:"domain"`
	SOC2018Codes        []string        `json:"soc_2018_codes"`
	PolicySource        string          `json:"policy_source"`
	NonDiagnosticNotice string          `json:"non_diagnostic_notice"`
	Criteria            []CriterionSpec `json:"criteria"`
}

type ExtractedFact struct {
	CriterionID        string   `json:"criterion_id"`
	Status             string   `json:"status"`
	Value              any      `json:"value"`
	EvidenceSpan       string   `json:"evidence_span,omitempty"`
	EvidenceSpans      []string `json:"evidence_spans,omitempty"`
	SupportingSpans    []string `json:"supporting_spans,omitempty"`
	ContradictingSpans []string `json:"contradicting_spans,omitempty"`
	ObservedDaysAgo    *float64 `json:"observed_days_ago,omitempty"`
	ObservedDate       string   `json:"observed_date,omitempty"`
	Confidence         float64  `json:"confidence"`
	Notes              string   `json:"notes,omitempty"`
}

type SpanCheckResult struct {
	Grounded           bool     `json:"grounded"`
	MatchType          string   `json:"match_type"`
	Span               string   `json:"span"`
	SpansChecked       []string `json:"spans_checked"`
	UngroundedSegments []string `json:"ungrounded_segments"`
}

type CriterionAudit struct {
	CriterionID                string          `json:"criterion_id"`
	Label                      string          `json:"label"`
	PolicyQuote                string          `json:"policy_quote"`
	Required                   bool            `json:"required"`
	RawStatus                  string          `json:"raw_status"`
	EffectiveStatus            string          `json:"effective_status"`
	ExtractedValue             any             `json:"extracted_value"`
	ObservedDaysAgo            *float64        `json:"observed_days_ago,omitempty"`
	MaxAgeDays                 *int            `json:"max_age_days,omitempty"`
	Confidence                 float64         `json:"confidence"`
	SpanCheck                  SpanCheckResult `json:"span_check"`
	GroundedSupportingSpans    []string        `json:"grounded_supporting_spans"`
	GroundedContradictingSpans []string        `json:"grounded_contradicting_spans"`
	DowngradedBySpanGate       bool            `json:"downgraded_by_span_gate"`
	PromotedToConflict         bool            `json:"promoted_to_conflict"`
	StaleRejected              bool            `json:"stale_rejected"`
	Outcome                    string          `json:"outcome"`
	Reason                     string          `json:"reason"`
}

type VerificationResult struct {
	PackID              string           `json:"pack_id"`
	Title               string           `json:"title"`
	Domain              string           `json:"domain"`
	Decision            string           `json:"decision"`
	SpanGateEnforced    bool             `json:"span_gate_enforced"`
	MissingCriteria     []string         `json:"missing_criteria"`
	FailedCriteria      []string         `json:"failed_criteria"`
	ConflictingCriteria []string         `json:"conflicting_criteria"`
	UngroundedSpans     []string         `json:"ungrounded_spans"`
	CriterionAudits     []CriterionAudit `json:"criterion_audits"`
	MeanConfidence      float64          `json:"mean_confidence"`
	HITLGate            HITLGate         `json:"hitl_gate"`
}

type ChecklistVerifyRequest struct {
	PackID    string `json:"pack_id"`
	ChartText string `json:"chart_text"`
}

type ChecklistVerifyResponse struct {
	Model          string             `json:"model"`
	Endpoint       string             `json:"endpoint"`
	ParseError     string             `json:"parse_error,omitempty"`
	SpanGatedAudit VerificationResult `json:"span_gated_audit"`
}

var (
	wsRe       = regexp.MustCompile(`\s+`)
	punctRe    = regexp.MustCompile(`[^\w\s.%/-]`)
	alnumRe    = regexp.MustCompile(`[A-Za-z0-9]`)
	ellipsisRe = regexp.MustCompile(`\s*(?:\.\.\.|…)\s*`)
	numberRe   = regexp.MustCompile(`-?\d+(?:\.\d+)?`)
	fencedRe   = regexp.MustCompile("(?s)```(?:json)?\\s*(\\{.*?\\})\\s*```")
)

func LoadBuiltinChecklists() (map[string]ChecklistSpec, error) {
	dir := filepath.Join(fixturesDir(), "checklists")
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read checklists dir: %w", err)
	}
	packs := make(map[string]ChecklistSpec)
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			return nil, fmt.Errorf("read checklist %s: %w", entry.Name(), err)
		}
		var spec ChecklistSpec
		if err := json.Unmarshal(raw, &spec); err != nil {
			return nil, fmt.Errorf("parse checklist %s: %w", entry.Name(), err)
		}
		packs[spec.PackID] = spec
	}
	return packs, nil
}

func normalizeWS(s string) string {
	return strings.ToLower(strings.TrimSpace(wsRe.ReplaceAllString(s, " ")))
}

func normalizePunct(s string) string {
	cleaned := punctRe.ReplaceAllString(strings.ToLower(s), " ")
	return strings.TrimSpace(wsRe.ReplaceAllString(cleaned, " "))
}

func verifySingleSegment(chartText, segment string, minAlnum int) (bool, string) {
	trimmed := strings.TrimSpace(segment)
	if trimmed == "" {
		return false, "empty"
	}
	if len(alnumRe.FindAllString(trimmed, -1)) < minAlnum {
		return false, "too_short"
	}
	if strings.Contains(chartText, trimmed) {
		return true, "exact"
	}
	if strings.Contains(normalizeWS(chartText), normalizeWS(trimmed)) {
		return true, "normalized"
	}
	norm := normalizePunct(trimmed)
	if norm != "" && strings.Contains(normalizePunct(chartText), norm) {
		return true, "punct_normalized"
	}
	return false, "ungrounded"
}

// VerifyEvidenceSpan deterministically checks that every verbatim quote segment appears in chartText.
func VerifyEvidenceSpan(chartText, span string, spans []string) SpanCheckResult {
	var segments []string
	splitAdd := func(raw string) {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			return
		}
		for _, part := range ellipsisRe.Split(trimmed, -1) {
			if p := strings.TrimSpace(part); p != "" {
				segments = append(segments, p)
			}
		}
	}
	if len(spans) > 0 {
		for _, s := range spans {
			splitAdd(s)
		}
	} else {
		splitAdd(span)
	}

	if len(segments) == 0 {
		return SpanCheckResult{
			Grounded:           false,
			MatchType:          "empty",
			Span:               "",
			SpansChecked:       []string{},
			UngroundedSegments: []string{},
		}
	}

	if len(segments) == 1 {
		ok, mt := verifySingleSegment(chartText, segments[0], 4)
		ungrounded := []string{}
		if !ok {
			ungrounded = []string{segments[0]}
		}
		return SpanCheckResult{
			Grounded:           ok,
			MatchType:          mt,
			Span:               segments[0],
			SpansChecked:       segments,
			UngroundedSegments: ungrounded,
		}
	}

	ungrounded := []string{}
	for _, seg := range segments {
		if ok, _ := verifySingleSegment(chartText, seg, 4); !ok {
			ungrounded = append(ungrounded, seg)
		}
	}
	joined := strings.Join(segments, " ... ")
	if len(ungrounded) == 0 {
		return SpanCheckResult{
			Grounded:           true,
			MatchType:          "multi_span",
			Span:               joined,
			SpansChecked:       segments,
			UngroundedSegments: []string{},
		}
	}
	return SpanCheckResult{
		Grounded:           false,
		MatchType:          "ungrounded",
		Span:               joined,
		SpansChecked:       segments,
		UngroundedSegments: ungrounded,
	}
}

func coerceFloat(v any) (float64, bool) {
	switch t := v.(type) {
	case float64:
		return t, true
	case int:
		return float64(t), true
	case int64:
		return float64(t), true
	case string:
		m := numberRe.FindString(t)
		if m != "" {
			if f, err := strconv.ParseFloat(m, 64); err == nil {
				return f, true
			}
		}
	}
	return 0, false
}

func groundedList(chartText string, spans []string) []string {
	out := []string{}
	seen := map[string]struct{}{}
	for _, s := range spans {
		chk := VerifyEvidenceSpan(chartText, s, nil)
		if chk.Grounded {
			n := normalizeWS(chk.Span)
			if _, ok := seen[n]; !ok {
				seen[n] = struct{}{}
				out = append(out, chk.Span)
			}
		}
	}
	return out
}

func resolveAgeDays(fact ExtractedFact, refDate *time.Time) *float64 {
	if fact.ObservedDaysAgo != nil {
		v := *fact.ObservedDaysAgo
		return &v
	}
	if fact.ObservedDate != "" && refDate != nil {
		dateStr := strings.TrimSpace(fact.ObservedDate)
		if len(dateStr) >= 10 {
			if parsed, err := time.Parse("2006-01-02", dateStr[:10]); err == nil {
				days := refDate.Sub(parsed).Hours() / 24.0
				return &days
			}
		}
	}
	return nil
}

func evaluateRule(crit CriterionSpec, effStatus string, val any) (string, string) {
	rule := crit.Rule
	absentMeans := rule.AbsentMeans
	if absentMeans == "" {
		absentMeans = "fail"
	}

	if effStatus == "conflicting" {
		return "CONFLICT", "Conflicting documentation detected in chart; requires clinician review."
	}
	if effStatus == "not_documented" {
		return "MISSING", fmt.Sprintf("Required fact not documented in chart (%s).", crit.PolicyQuote)
	}

	switch rule.Operator {
	case "must_be_present":
		if effStatus == "present" {
			return "PASSED", "Explicitly documented as present."
		}
		if absentMeans == "missing" {
			return "MISSING", "Workup/documentation explicitly noted as not performed or unavailable."
		}
		return "FAILED", "Explicitly documented as absent/not met."
	case "must_be_absent":
		if effStatus == "absent_explicit" {
			return "PASSED", "Exclusion explicitly documented as absent."
		}
		return "FAILED", "Exclusion condition explicitly documented as present."
	case "gte", "lte", "gt", "lt":
		num, hasNum := coerceFloat(val)
		if effStatus == "absent_explicit" && !hasNum {
			if absentMeans == "missing" {
				return "MISSING", "Required measurement explicitly noted as unavailable/not obtained."
			}
			return "FAILED", "Explicitly documented as absent/not performed."
		}
		if !hasNum || rule.Threshold == nil {
			return "MISSING", "Numeric measurement missing or unparseable from extracted fact."
		}
		th := *rule.Threshold
		var passed bool
		var sym string
		switch rule.Operator {
		case "gte":
			passed, sym = num >= th, ">="
		case "lte":
			passed, sym = num <= th, "<="
		case "gt":
			passed, sym = num > th, ">"
		case "lt":
			passed, sym = num < th, "<"
		}
		unitSuffix := ""
		if rule.Unit != "" {
			unitSuffix = " " + rule.Unit
		}
		if passed {
			return "PASSED", fmt.Sprintf("Measured %g%s satisfies %s %g%s.", num, unitSuffix, sym, th, unitSuffix)
		}
		return "FAILED", fmt.Sprintf("Measured %g%s fails required %s %g%s.", num, unitSuffix, sym, th, unitSuffix)
	case "in":
		if effStatus == "absent_explicit" {
			return "FAILED", "Explicitly documented as absent/outside allowed categories."
		}
		valStr := ""
		if val != nil {
			valStr = strings.ToLower(strings.TrimSpace(fmt.Sprintf("%v", val)))
		}
		if valStr == "" {
			return "MISSING", "Categorical value not extracted."
		}
		for _, allowed := range rule.AllowedValues {
			if strings.ToLower(strings.TrimSpace(allowed)) == valStr {
				return "PASSED", fmt.Sprintf("Documented value '%v' is within allowed set.", val)
			}
		}
		return "FAILED", fmt.Sprintf("Documented value '%v' is outside allowed set.", val)
	default:
		return "MISSING", fmt.Sprintf("Unsupported rule operator: %s", rule.Operator)
	}
}

// EvaluateChecklist deterministically verifies spans, conflicts, recency windows, and rules.
func EvaluateChecklist(
	checklist ChecklistSpec,
	chartText string,
	facts []ExtractedFact,
	enforceSpanGate bool,
	refDate *time.Time,
) VerificationResult {
	factMap := make(map[string]ExtractedFact, len(facts))
	for _, f := range facts {
		factMap[f.CriterionID] = f
	}

	audits := make([]CriterionAudit, 0, len(checklist.Criteria))
	missingIDs := []string{}
	failedIDs := []string{}
	conflictIDs := []string{}
	ungroundedIDs := []string{}
	confSum := 0.0

	for _, crit := range checklist.Criteria {
		fact, ok := factMap[crit.CriterionID]
		if !ok {
			fact = ExtractedFact{
				CriterionID: crit.CriterionID,
				Status:      "not_documented",
				Confidence:  0.0,
				Notes:       "Omitted from extractor output; treated as not_documented.",
			}
		}

		groundedSup := groundedList(chartText, fact.SupportingSpans)
		groundedCon := groundedList(chartText, fact.ContradictingSpans)

		combined := append([]string{}, fact.EvidenceSpans...)
		if len(combined) == 0 {
			combined = append(combined, fact.SupportingSpans...)
			combined = append(combined, fact.ContradictingSpans...)
		}
		spanChk := VerifyEvidenceSpan(chartText, fact.EvidenceSpan, combined)

		effStatus := fact.Status
		downgraded := false
		promoted := false
		stale := false
		ageDays := resolveAgeDays(fact, refDate)

		// 1. Deterministic cross-section conflict promotion
		if len(groundedSup) > 0 && len(groundedCon) > 0 && !equalNormSets(groundedSup, groundedCon) {
			if effStatus != "conflicting" {
				promoted = true
			}
			effStatus = "conflicting"
			pair := append(append([]string{}, groundedSup...), groundedCon...)
			spanChk = VerifyEvidenceSpan(chartText, "", pair)
		}

		// 2. Deterministic verbatim-span gate
		if effStatus != "not_documented" && !spanChk.Grounded {
			ungroundedIDs = append(ungroundedIDs, crit.CriterionID)
			if enforceSpanGate && (effStatus == "present" || effStatus == "absent_explicit") {
				effStatus = "not_documented"
				downgraded = true
			}
		}

		// 3. Deterministic temporal / recency gate
		if crit.Rule.MaxAgeDays != nil && effStatus == "present" && ageDays != nil && *ageDays > float64(*crit.Rule.MaxAgeDays) {
			effStatus = "not_documented"
			stale = true
		}

		outcome, reason := evaluateRule(crit, effStatus, fact.Value)
		if promoted {
			reason = fmt.Sprintf(
				"Deterministic conflict detector promoted criterion to 'conflicting' (supporting=%d, contradicting=%d).",
				len(groundedSup), len(groundedCon),
			)
		} else if stale {
			reason = fmt.Sprintf(
				"Stale measurement rejected deterministically (%g days old > max allowed %d days).",
				*ageDays, *crit.Rule.MaxAgeDays,
			)
		} else if downgraded {
			reason = fmt.Sprintf(
				"Span gate downgraded raw '%s' to 'not_documented' (ungrounded span: %s).",
				fact.Status, spanChk.MatchType,
			)
		}

		if crit.Required {
			switch outcome {
			case "CONFLICT":
				conflictIDs = append(conflictIDs, crit.CriterionID)
			case "FAILED":
				failedIDs = append(failedIDs, crit.CriterionID)
			case "MISSING":
				missingIDs = append(missingIDs, crit.CriterionID)
			}
		}

		confSum += fact.Confidence
		audits = append(audits, CriterionAudit{
			CriterionID:                crit.CriterionID,
			Label:                      crit.Label,
			PolicyQuote:                crit.PolicyQuote,
			Required:                   crit.Required,
			RawStatus:                  fact.Status,
			EffectiveStatus:            effStatus,
			ExtractedValue:             fact.Value,
			ObservedDaysAgo:            ageDays,
			MaxAgeDays:                 crit.Rule.MaxAgeDays,
			Confidence:                 fact.Confidence,
			SpanCheck:                  spanChk,
			GroundedSupportingSpans:    groundedSup,
			GroundedContradictingSpans: groundedCon,
			DowngradedBySpanGate:       downgraded,
			PromotedToConflict:         promoted,
			StaleRejected:              stale,
			Outcome:                    outcome,
			Reason:                     reason,
		})
	}

	decision := "READY"
	switch {
	case len(conflictIDs) > 0:
		decision = "CLINICIAN_REVIEW"
	case len(failedIDs) > 0:
		decision = "CRITERIA_NOT_MET"
	case len(missingIDs) > 0:
		decision = "MISSING_REQUIRED_FACTS"
	}

	meanConf := 0.0
	if len(audits) > 0 {
		meanConf = confSum / float64(len(audits))
	}

	return VerificationResult{
		PackID:              checklist.PackID,
		Title:               checklist.Title,
		Domain:              checklist.Domain,
		Decision:            decision,
		SpanGateEnforced:    enforceSpanGate,
		MissingCriteria:     missingIDs,
		FailedCriteria:      failedIDs,
		ConflictingCriteria: conflictIDs,
		UngroundedSpans:     ungroundedIDs,
		CriterionAudits:     audits,
		MeanConfidence:      meanConf,
		HITLGate: NewHITLGate([]string{
			fmt.Sprintf("Policy pack: %s (%s)", checklist.PackID, checklist.PolicySource),
			fmt.Sprintf("Deterministic routing decision: %s (span_gate_enforced=%t)", decision, enforceSpanGate),
			fmt.Sprintf("Missing required facts (%d): %v", len(missingIDs), missingIDs),
			fmt.Sprintf("Failed criteria (%d): %v", len(failedIDs), failedIDs),
			fmt.Sprintf("Conflicting documentation (%d): %v", len(conflictIDs), conflictIDs),
			fmt.Sprintf("Ungrounded spans flagged (%d): %v", len(ungroundedIDs), ungroundedIDs),
			"Clinician/staff must verify cited chart spans against the source EHR before action.",
		}),
	}
}

func equalNormSets(a, b []string) bool {
	na := make([]string, 0, len(a))
	nb := make([]string, 0, len(b))
	for _, s := range a {
		na = append(na, normalizeWS(s))
	}
	for _, s := range b {
		nb = append(nb, normalizeWS(s))
	}
	sort.Strings(na)
	sort.Strings(nb)
	if len(na) != len(nb) {
		return false
	}
	for i := range na {
		if na[i] != nb[i] {
			return false
		}
	}
	return true
}

func BuildExtractionPrompt(checklist ChecklistSpec, chartText string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "Checklist: %s\n\n", checklist.Title)
	fmt.Fprintf(&b, "=== CLINICAL CHART (SYNTHETIC) ===\n%s\n=== END CHART ===\n\n", strings.TrimSpace(chartText))
	b.WriteString("Extract ONLY what is explicitly documented in the chart for each criterion below:\n")
	for _, c := range checklist.Criteria {
		fmt.Fprintf(&b, "- criterion_id: \"%s\"\n  expected_type: %s\n", c.CriterionID, c.ExpectedType)
		if c.Rule.MaxAgeDays != nil {
			fmt.Fprintf(&b, "  max_age_days: %d (extract observed_days_ago if age is stated)\n", *c.Rule.MaxAgeDays)
		}
		fmt.Fprintf(&b, "  question: %s\n", c.ExtractionQuestion)
	}
	b.WriteString("\nRespond with ONLY a single JSON object in this exact shape:\n")
	b.WriteString("{\n  \"facts\": [\n    {\n")
	b.WriteString("      \"criterion_id\": \"<id>\",\n")
	b.WriteString("      \"status\": \"present\" | \"absent_explicit\" | \"not_documented\" | \"conflicting\",\n")
	b.WriteString("      \"value\": <boolean | number | string | null>,\n")
	b.WriteString("      \"observed_days_ago\": <number | null>,\n")
	b.WriteString("      \"evidence_spans\": [\"<verbatim quote(s) from chart>\"],\n")
	b.WriteString("      \"supporting_spans\": [\"<verbatim quote(s) showing fact is present>\"],\n")
	b.WriteString("      \"contradicting_spans\": [\"<verbatim quote(s) denying or contradicting it>\"],\n")
	b.WriteString("      \"confidence\": <float 0.0 to 1.0>,\n")
	b.WriteString("      \"notes\": \"<brief note>\"\n    }\n  ]\n}\n")
	b.WriteString("Remember: scan BOTH earlier copied headers/ROS AND later addenda/reports. ")
	b.WriteString("If two sections disagree, include BOTH exact quotes in supporting_spans and contradicting_spans and set status='conflicting'.")
	return b.String()
}

// BuildExtractionJSONSchema returns a strict OpenAI-compatible JSON Schema for GBNF decoding.
func BuildExtractionJSONSchema(checklist ChecklistSpec) map[string]any {
	criterionIDs := make([]string, 0, len(checklist.Criteria))
	for _, c := range checklist.Criteria {
		criterionIDs = append(criterionIDs, c.CriterionID)
	}
	return map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []string{"facts"},
		"properties": map[string]any{
			"facts": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required": []string{
						"criterion_id",
						"status",
						"value",
						"observed_days_ago",
						"evidence_spans",
						"supporting_spans",
						"contradicting_spans",
						"confidence",
						"notes",
					},
					"properties": map[string]any{
						"criterion_id": map[string]any{"type": "string", "enum": criterionIDs},
						"status": map[string]any{
							"type": "string",
							"enum": []string{"present", "absent_explicit", "not_documented", "conflicting"},
						},
						"value": map[string]any{
							"anyOf": []map[string]any{
								{"type": "boolean"},
								{"type": "number"},
								{"type": "string"},
								{"type": "null"},
							},
						},
						"observed_days_ago": map[string]any{
							"anyOf": []map[string]any{{"type": "number"}, {"type": "null"}},
						},
						"evidence_spans":      map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
						"supporting_spans":    map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
						"contradicting_spans": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
						"confidence":          map[string]any{"type": "number"},
						"notes":               map[string]any{"type": "string"},
					},
				},
			},
		},
	}
}

func extractJSONObject(raw string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", fmt.Errorf("empty model response")
	}
	if m := fencedRe.FindStringSubmatch(trimmed); len(m) > 1 {
		return m[1], nil
	}
	start := strings.Index(trimmed, "{")
	end := strings.LastIndex(trimmed, "}")
	if start != -1 && end > start {
		return trimmed[start : end+1], nil
	}
	return "", fmt.Errorf("could not locate JSON object in response")
}

func ParseExtractedFacts(raw string, checklist ChecklistSpec) ([]ExtractedFact, error) {
	jsonText, err := extractJSONObject(raw)
	if err != nil {
		return nil, err
	}
	var wrapper struct {
		Facts []ExtractedFact `json:"facts"`
	}
	if err := json.Unmarshal([]byte(jsonText), &wrapper); err != nil {
		return nil, fmt.Errorf("parse extraction JSON: %w", err)
	}
	validIDs := make(map[string]struct{}, len(checklist.Criteria))
	for _, c := range checklist.Criteria {
		validIDs[c.CriterionID] = struct{}{}
	}
	validStatus := map[string]bool{
		"present": true, "absent_explicit": true, "not_documented": true, "conflicting": true,
	}

	out := make([]ExtractedFact, 0, len(wrapper.Facts))
	for _, f := range wrapper.Facts {
		if _, ok := validIDs[f.CriterionID]; !ok {
			continue
		}
		st := strings.ToLower(strings.TrimSpace(f.Status))
		if !validStatus[st] {
			st = "not_documented"
		}
		f.Status = st
		if len(f.EvidenceSpans) == 0 && (len(f.SupportingSpans) > 0 || len(f.ContradictingSpans) > 0) {
			f.EvidenceSpans = append(append([]string{}, f.SupportingSpans...), f.ContradictingSpans...)
		}
		if f.EvidenceSpan == "" && len(f.EvidenceSpans) > 0 {
			f.EvidenceSpan = strings.Join(f.EvidenceSpans, " ... ")
		}
		out = append(out, f)
	}
	return out, nil
}

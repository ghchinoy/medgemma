// Genkit Go local clinical AI agent backed by MedGemma 2 (SOC-2018 29-1000).
//
// Connects to any local OpenAI-compatible MedGemma 2 endpoint (llama-server :8091,
// litert-lm serve :9379, or LocalMgr :4891) using Genkit's compat_oai plugin with
// zero cloud API keys and an explicit clinician-in-the-loop (HITL) verification gate.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"strconv"
	"time"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
	"github.com/firebase/genkit/go/plugins/compat_oai"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/shared"
)

const clinicalSystemGuardrail = "You are MedGemma 2, a clinical AI research and development " +
	"assistant operating under clinician oversight (SOC-2018 29-1000). Your outputs are " +
	"preliminary, non-diagnostic, and must be independently verified by a qualified clinician " +
	"before any patient care action. Always invoke provided deterministic tools for clinical " +
	"scores, institutional guideline lookups (citing [Source: <source_id>]), and FHIR reads."

type TriageRequest struct {
	Prompt string `json:"prompt"`
}

type TriageResponse struct {
	Model    string   `json:"model"`
	Endpoint string   `json:"endpoint"`
	Answer   string   `json:"answer"`
	HITLGate HITLGate `json:"hitl_gate"`
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func envIntOr(key string, fallback int64) int64 {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil && n > 0 {
			return n
		}
	}
	return fallback
}

func main() {
	runPrompt := flag.String(
		"run",
		"",
		"If set, execute clinicalTriageFlow once with this prompt and exit (otherwise stay running for Genkit Dev UI).",
	)
	verifyPack := flag.String(
		"verify-pack",
		"",
		"If set, execute checklistVerifyFlow once against this declarative pack_id (e.g., preop_iv_contrast_v1).",
	)
	chartTextFlag := flag.String(
		"chart",
		"",
		"Optional synthetic clinical chart text for -verify-pack (uses built-in synthetic conflict fixture if omitted).",
	)
	useJSONSchemaFlag := flag.Bool(
		"json-schema",
		os.Getenv("MEDGEMMA_JSON_SCHEMA") == "1",
		"Send strict response_format json_schema on checklistVerifyFlow (recommended with -no-thinking on llama-server 26B).",
	)
	noThinkingFlag := flag.Bool(
		"no-thinking",
		os.Getenv("MEDGEMMA_NO_THINKING") == "1",
		"Set chat_template_kwargs.enable_thinking=false on OpenAI requests (recommended with -json-schema on llama-server 26B).",
	)
	flag.Parse()

	ctx := context.Background()
	baseURL := envOr("MEDGEMMA_BASE_URL", "http://127.0.0.1:8091/v1")
	modelID := envOr("MEDGEMMA_MODEL", "medgemma-2-26B-A4B-it-Q4_K_M.gguf")

	// Bypass shell HTTP_PROXY for local loopback inference servers.
	loopbackHTTP := &http.Client{
		Timeout: 180 * time.Second,
		Transport: &http.Transport{
			Proxy: nil,
		},
	}

	reqOpts := []option.RequestOption{
		option.WithHTTPClient(loopbackHTTP),
	}
	if *noThinkingFlag {
		reqOpts = append(reqOpts, option.WithJSONSet("chat_template_kwargs.enable_thinking", false))
	}

	oaiPlugin := &compat_oai.OpenAICompatible{
		Provider: "medgemma",
		APIKey:   envOr("MEDGEMMA_API_KEY", "not-needed"),
		BaseURL:  baseURL,
		Opts:     reqOpts,
	}

	g := genkit.Init(ctx, genkit.WithPlugins(oaiPlugin))

	model := oaiPlugin.DefineModel("medgemma", modelID, ai.ModelOptions{
		Label: "MedGemma 2 Local (" + modelID + ")",
		Supports: &ai.ModelSupports{
			Multiturn:  true,
			SystemRole: true,
			Tools:      true,
		},
	})

	curb65Tool := genkit.DefineTool(
		g,
		"calculate_curb65",
		"Deterministically calculate the CURB-65 community-acquired pneumonia severity score.",
		func(_ *ai.ToolContext, in CURB65Input) (CURB65Output, error) {
			return CalculateCURB65(in), nil
		},
	)

	cha2ds2Tool := genkit.DefineTool(
		g,
		"calculate_cha2ds2_vasc",
		"Deterministically calculate the CHA2DS2-VASc stroke risk score for non-valvular AFib.",
		func(_ *ai.ToolContext, in CHA2DS2VAScInput) (ScoreOutput, error) {
			return CalculateCHA2DS2VASc(in), nil
		},
	)

	egfrTool := genkit.DefineTool(
		g,
		"calculate_ckd_epi_egfr",
		"Deterministically compute 2021 race-free CKD-EPI eGFR (mL/min/1.73m2).",
		func(_ *ai.ToolContext, in EGFRInput) (EGFROutput, error) {
			return CalculateCKDEPIEGFR(in), nil
		},
	)

	guidelineTool := genkit.DefineTool(
		g,
		"search_clinical_guidelines",
		"Search local institutional clinical guidelines and return passages with source_id tags.",
		func(_ *ai.ToolContext, in GuidelineSearchInput) ([]GuidelineDoc, error) {
			return SearchClinicalGuidelines(in)
		},
	)

	fhirTool := genkit.DefineTool(
		g,
		"get_synthetic_fhir_bundle",
		"Read the 100% synthetic FHIR R4 patient bundle (demographics, conditions, meds, recent labs).",
		func(_ *ai.ToolContext, _ EmptyInput) (map[string]any, error) {
			return GetSyntheticFHIRSummary()
		},
	)

	clinicalTriageFlow := genkit.DefineFlow(
		g,
		"clinicalTriageFlow",
		func(ctx context.Context, req TriageRequest) (TriageResponse, error) {
			prompt := req.Prompt
			if prompt == "" {
				prompt = "Review the synthetic FHIR bundle, look up the metformin CKD guideline " +
					"(cite [Source: <source_id>]), and flag any renal dosing safety items for clinician review."
			}

			// Default to 2048 tokens (override via MEDGEMMA_MAX_TOKENS) so multi-tool
			// Gemma 4 <|channel>thought reasoning completes with headroom for the answer.
			maxTokens := envIntOr("MEDGEMMA_MAX_TOKENS", 2048)
			cfg := &openai.ChatCompletionNewParams{
				MaxCompletionTokens: openai.Int(maxTokens),
				Temperature:         openai.Float(0.0),
			}

			resp, err := genkit.Generate(
				ctx,
				g,
				ai.WithModel(model),
				ai.WithSystem(clinicalSystemGuardrail),
				ai.WithPrompt(prompt),
				ai.WithConfig(cfg),
				ai.WithTools(curb65Tool, cha2ds2Tool, egfrTool, guidelineTool, fhirTool),
			)
			if err != nil {
				return TriageResponse{}, fmt.Errorf("medgemma generate: %w", err)
			}

			return TriageResponse{
				Model:    modelID,
				Endpoint: baseURL,
				Answer:   resp.Text(),
				HITLGate: NewHITLGate([]string{
					"Confirm all extracted clinical inputs and deterministic tool outputs.",
					"Verify every cited [Source: ...] guideline against institutional policy.",
					"Clinician sign-off required before any patient care action (HAI-DEF).",
				}),
			}, nil
		},
	)

	checklistVerifyFlow := genkit.DefineFlow(
		g,
		"checklistVerifyFlow",
		func(ctx context.Context, req ChecklistVerifyRequest) (ChecklistVerifyResponse, error) {
			packs, err := LoadBuiltinChecklists()
			if err != nil {
				return ChecklistVerifyResponse{}, err
			}
			packID := req.PackID
			if packID == "" {
				packID = "preop_iv_contrast_v1"
			}
			pack, ok := packs[packID]
			if !ok {
				return ChecklistVerifyResponse{}, fmt.Errorf("unknown checklist pack_id: %q", packID)
			}
			chart := req.ChartText
			if chart == "" {
				chart = "PRE-IMAGING CLEARANCE NOTE (SYNTHETIC)\n" +
					"Header Summary (copy-forward): No known drug allergies and no prior iodinated contrast reactions.\n" +
					"Indication: CT abdomen/pelvis with IV contrast for surveillance of resected colon adenocarcinoma.\n" +
					"Labs (6 days ago): Creatinine 0.9 mg/dL, eGFR 81 mL/min/1.73m2.\n" +
					"Nurse Intake Allergy Reconciliation: Patient states she had a severe anaphylactoid reaction with bronchospasm and hypotension requiring epinephrine after IV iodinated contrast CT in 2023.\n" +
					"Medication Review: Patient is not taking metformin."
			}

			maxTokens := envIntOr("MEDGEMMA_MAX_TOKENS", 2048)
			cfg := &openai.ChatCompletionNewParams{
				MaxCompletionTokens: openai.Int(maxTokens),
				Temperature:         openai.Float(0.0),
			}
			if *useJSONSchemaFlag {
				cfg.ResponseFormat = openai.ChatCompletionNewParamsResponseFormatUnion{
					OfJSONSchema: &shared.ResponseFormatJSONSchemaParam{
						JSONSchema: shared.ResponseFormatJSONSchemaJSONSchemaParam{
							Name:   "extract_" + pack.PackID,
							Strict: openai.Bool(true),
							Schema: BuildExtractionJSONSchema(pack),
						},
					},
				}
			}

			resp, err := genkit.Generate(
				ctx,
				g,
				ai.WithModel(model),
				ai.WithSystem(extractorSystemPrompt),
				ai.WithPrompt(BuildExtractionPrompt(pack, chart)),
				ai.WithConfig(cfg),
			)
			if err != nil {
				return ChecklistVerifyResponse{}, fmt.Errorf("medgemma extract: %w", err)
			}

			facts, parseErr := ParseExtractedFacts(resp.Text(), pack)
			now := time.Now().UTC()
			audit := EvaluateChecklist(pack, chart, facts, true, &now)
			parseErrStr := ""
			if parseErr != nil {
				parseErrStr = parseErr.Error()
				audit.Decision = "PARSE_ERROR"
			}

			return ChecklistVerifyResponse{
				Model:          modelID,
				Endpoint:       baseURL,
				ParseError:     parseErrStr,
				SpanGatedAudit: audit,
			}, nil
		},
	)

	if *verifyPack != "" {
		res, err := checklistVerifyFlow.Run(ctx, ChecklistVerifyRequest{
			PackID:    *verifyPack,
			ChartText: *chartTextFlag,
		})
		if err != nil {
			log.Fatalf("checklistVerifyFlow failed: %v", err)
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(res); err != nil {
			log.Fatalf("encode response: %v", err)
		}
		return
	}

	if *runPrompt != "" {
		res, err := clinicalTriageFlow.Run(ctx, TriageRequest{Prompt: *runPrompt})
		if err != nil {
			log.Fatalf("clinicalTriageFlow failed: %v", err)
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(res); err != nil {
			log.Fatalf("encode response: %v", err)
		}
		return
	}

	log.Printf("Genkit Go MedGemma 2 clinical agent ready (endpoint=%s, model=%s). "+
		"Run with `npx genkit-cli start -- go run .` for Dev UI or `-run \"...\"` for CLI.", baseURL, modelID)
	select {}
}

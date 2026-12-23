package main

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/core/api"
	"github.com/firebase/genkit/go/genkit"
	"github.com/firebase/genkit/go/plugins/compat_oai"
	"github.com/firebase/genkit/go/plugins/googlegenai"
	"github.com/openai/openai-go/option"
)

// ParseModelRole parses a "<provider>/<model_id>" spec (e.g. "googleai/gemini-4-neon",
// "vertexai/gemini-helium", or "medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf").
func ParseModelRole(spec, localBaseURL string) (ModelRoleConfig, error) {
	trimmed := strings.TrimSpace(spec)
	parts := strings.SplitN(trimmed, "/", 2)
	if len(parts) != 2 || strings.TrimSpace(parts[0]) == "" || strings.TrimSpace(parts[1]) == "" {
		return ModelRoleConfig{}, fmt.Errorf("invalid model role %q: expected <provider>/<model_id>", spec)
	}
	provider := strings.ToLower(strings.TrimSpace(parts[0]))
	modelID := strings.TrimSpace(parts[1])
	switch provider {
	case "googleai", "vertexai", "medgemma":
	default:
		return ModelRoleConfig{}, fmt.Errorf("unsupported provider %q in %q (allowed: googleai, vertexai, medgemma)", provider, spec)
	}
	cfg := ModelRoleConfig{
		Provider: provider,
		ModelID:  modelID,
		FullName: provider + "/" + modelID,
	}
	if provider == "medgemma" {
		cfg.BaseURL = localBaseURL
	}
	return cfg, nil
}

// ResolveConfigFromEnv constructs a SpecializerConfig honoring environment overrides:
//   - SPECIALIZER_ORCHESTRATOR (default: "googleai/gemini-4-neon" if GEMINI_API_KEY set,
//     "vertexai/gemini-4-neon" if GOOGLE_CLOUD_PROJECT set, else local 26B "medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf")
//   - SPECIALIZER_WORKER (default: "googleai/gemini-helium" / "vertexai/gemini-helium" / local E4B)
//   - SPECIALIZER_TARGET (default: "medgemma/medgemma-2-e4b-it")
//   - MEDGEMMA_BASE_URL (default: "http://127.0.0.1:8091/v1")
func ResolveConfigFromEnv(repoRoot string) (SpecializerConfig, error) {
	localBaseURL := envOr("MEDGEMMA_BASE_URL", "http://127.0.0.1:8091/v1")

	defaultOrch := "medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf"
	defaultWorker := "medgemma/medgemma-2-e4b-it"
	switch {
	case os.Getenv("GEMINI_API_KEY") != "" || os.Getenv("GOOGLE_API_KEY") != "":
		defaultOrch = "googleai/gemini-4-neon"
		defaultWorker = "googleai/gemini-helium"
	case os.Getenv("GOOGLE_CLOUD_PROJECT") != "":
		defaultOrch = "vertexai/gemini-4-neon"
		defaultWorker = "vertexai/gemini-helium"
	}

	orch, err := ParseModelRole(envOr("SPECIALIZER_ORCHESTRATOR", defaultOrch), localBaseURL)
	if err != nil {
		return SpecializerConfig{}, fmt.Errorf("SPECIALIZER_ORCHESTRATOR: %w", err)
	}
	worker, err := ParseModelRole(envOr("SPECIALIZER_WORKER", defaultWorker), localBaseURL)
	if err != nil {
		return SpecializerConfig{}, fmt.Errorf("SPECIALIZER_WORKER: %w", err)
	}
	target, err := ParseModelRole(envOr("SPECIALIZER_TARGET", "medgemma/medgemma-2-e4b-it"), localBaseURL)
	if err != nil {
		return SpecializerConfig{}, fmt.Errorf("SPECIALIZER_TARGET: %w", err)
	}

	ledgerDir := envOr("SPECIALIZER_LEDGER_DIR", filepath.Join(repoRoot, ".run", "specializer"))
	pythonBin := envOr("SPECIALIZER_PYTHON_BIN", "uv")

	return SpecializerConfig{
		RepoRoot:     repoRoot,
		LedgerDir:    ledgerDir,
		PythonBin:    pythonBin,
		Orchestrator: orch,
		Worker:       worker,
		Target:       target,
	}, nil
}

// InitGenkitWithPlugins wires local compat_oai (always, with loopback proxy bypass) and
// conditionally registers GoogleAI and/or VertexAI plugins when configured or requested.
func InitGenkitWithPlugins(ctx context.Context, cfg SpecializerConfig) (*genkit.Genkit, error) {
	localBaseURL := cfg.Target.BaseURL
	if localBaseURL == "" {
		localBaseURL = envOr("MEDGEMMA_BASE_URL", "http://127.0.0.1:8091/v1")
	}

	localHTTPClient := &http.Client{
		Timeout: 180 * time.Second,
		Transport: &http.Transport{
			Proxy: nil, // Explicit loopback proxy bypass (NO_PROXY=127.0.0.1,localhost)
		},
	}

	oaiPlugin := &compat_oai.OpenAICompatible{
		Provider: "medgemma",
		APIKey:   envOr("MEDGEMMA_API_KEY", "local-medgemma"),
		BaseURL:  localBaseURL,
		Opts: []option.RequestOption{
			option.WithHTTPClient(localHTTPClient),
		},
	}

	plugins := []api.Plugin{oaiPlugin}

	wantsGoogleAI := cfg.Orchestrator.Provider == "googleai" || cfg.Worker.Provider == "googleai" || cfg.Target.Provider == "googleai"
	if wantsGoogleAI {
		if os.Getenv("GEMINI_API_KEY") == "" && os.Getenv("GOOGLE_API_KEY") == "" {
			return nil, fmt.Errorf("googleai provider requested (orchestrator=%s, worker=%s) but neither GEMINI_API_KEY nor GOOGLE_API_KEY is set",
				cfg.Orchestrator.FullName, cfg.Worker.FullName)
		}
		plugins = append(plugins, &googlegenai.GoogleAI{})
	}

	wantsVertexAI := cfg.Orchestrator.Provider == "vertexai" || cfg.Worker.Provider == "vertexai" || cfg.Target.Provider == "vertexai"
	if wantsVertexAI {
		if os.Getenv("GOOGLE_CLOUD_PROJECT") == "" {
			return nil, fmt.Errorf("vertexai provider requested (orchestrator=%s, worker=%s) but GOOGLE_CLOUD_PROJECT is not set",
				cfg.Orchestrator.FullName, cfg.Worker.FullName)
		}
		plugins = append(plugins, &googlegenai.VertexAI{
			ProjectID: os.Getenv("GOOGLE_CLOUD_PROJECT"),
			Location:  envOr("GOOGLE_CLOUD_LOCATION", "global"),
		})
	}

	g := genkit.Init(ctx, genkit.WithPlugins(plugins...))

	// Register local MedGemma models referenced by any role so compat_oai resolves them cleanly.
	registered := make(map[string]struct{})
	for _, role := range []ModelRoleConfig{cfg.Orchestrator, cfg.Worker, cfg.Target} {
		if role.Provider != "medgemma" {
			continue
		}
		if _, ok := registered[role.ModelID]; ok {
			continue
		}
		registered[role.ModelID] = struct{}{}
		oaiPlugin.DefineModel("medgemma", role.ModelID, ai.ModelOptions{
			Label: "MedGemma 2 Local (" + role.ModelID + ")",
			Supports: &ai.ModelSupports{
				Multiturn:  true,
				Tools:      true,
				ToolChoice: true,
				SystemRole: true,
			},
		})
	}

	return g, nil
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

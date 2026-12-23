package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

// RunLedger persists every Specializer stage transition to an append-only JSONL log
// so long-running experiments survive crashes and remain fully auditable.
type RunLedger struct {
	dir string
	mu  sync.Mutex
}

func NewRunLedger(dir string) (*RunLedger, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, fmt.Errorf("ledger dir must not be empty")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("create ledger dir %s: %w", dir, err)
	}
	return &RunLedger{dir: dir}, nil
}

func (l *RunLedger) LedgerPath(runID string) string {
	return filepath.Join(l.dir, sanitizeRunID(runID)+".jsonl")
}

func (l *RunLedger) SummaryPath(runID string) string {
	return filepath.Join(l.dir, sanitizeRunID(runID)+"_summary.json")
}

func sanitizeRunID(runID string) string {
	clean := strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			return r
		}
		return '_'
	}, strings.TrimSpace(runID))
	if clean == "" {
		return "run_default"
	}
	return clean
}

// Append writes a single StageRecord as a compact JSON line.
func (l *RunLedger) Append(rec StageRecord) error {
	l.mu.Lock()
	defer l.mu.Unlock()

	line, err := json.Marshal(rec)
	if err != nil {
		return fmt.Errorf("marshal stage record: %w", err)
	}

	path := l.LedgerPath(rec.RunID)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return fmt.Errorf("open ledger %s: %w", path, err)
	}
	defer f.Close()

	if _, err := f.Write(append(line, '\n')); err != nil {
		return fmt.Errorf("write ledger %s: %w", path, err)
	}
	return nil
}

// WriteSummary writes the final SpecializerResponse snapshot atomically via temp file + rename.
func (l *RunLedger) WriteSummary(resp SpecializerResponse) (string, error) {
	l.mu.Lock()
	defer l.mu.Unlock()

	data, err := json.MarshalIndent(resp, "", "  ")
	if err != nil {
		return "", fmt.Errorf("marshal summary: %w", err)
	}
	data = append(data, '\n')

	dst := l.SummaryPath(resp.RunID)
	tmp := dst + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return "", fmt.Errorf("write temp summary %s: %w", tmp, err)
	}
	if err := os.Rename(tmp, dst); err != nil {
		return "", fmt.Errorf("rename summary %s: %w", dst, err)
	}
	return dst, nil
}

// LoadEntries reads all persisted StageRecords for a given runID.
func (l *RunLedger) LoadEntries(runID string) ([]StageRecord, error) {
	l.mu.Lock()
	defer l.mu.Unlock()

	path := l.LedgerPath(runID)
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open ledger %s: %w", path, err)
	}
	defer f.Close()

	var entries []StageRecord
	scanner := bufio.NewScanner(f)
	// Allow large JSON receipts inside stage payloads (up to 4 MiB per line).
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var rec StageRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			return nil, fmt.Errorf("parse ledger line in %s: %w", path, err)
		}
		entries = append(entries, rec)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("scan ledger %s: %w", path, err)
	}
	return entries, nil
}

// CompletedStages returns distinct stage names with status PASS for resume checks.
func CompletedStages(entries []StageRecord) []string {
	seen := make(map[string]struct{})
	out := make([]string, 0, len(entries))
	for _, e := range entries {
		if e.Status != "PASS" {
			continue
		}
		if _, ok := seen[e.Stage]; ok {
			continue
		}
		seen[e.Stage] = struct{}{}
		out = append(out, e.Stage)
	}
	return out
}

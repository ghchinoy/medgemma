package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func seedSyntheticJSONLData(t *testing.T, dir string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", dir, err)
	}
	train := `{"messages":[{"role":"user","content":"Synthetic note 1"},{"role":"assistant","content":"{\"label\":\"not_applicable\"}"}]}` + "\n" +
		`{"messages":[{"role":"user","content":"Synthetic note 2"},{"role":"assistant","content":"{\"label\":\"not_applicable\"}"}]}` + "\n" +
		`{"messages":[{"role":"user","content":"Synthetic note 3"},{"role":"assistant","content":"{\"label\":\"not_applicable\"}"}]}` + "\n" +
		`{"messages":[{"role":"user","content":"Synthetic note 4"},{"role":"assistant","content":"{\"label\":\"not_applicable\"}"}]}` + "\n" +
		`{"messages":[{"role":"user","content":"Synthetic note 5"},{"role":"assistant","content":"{\"label\":\"included\"}"}]}` + "\n"
	valid := `{"messages":[{"role":"user","content":"Synthetic valid 1"},{"role":"assistant","content":"{\"label\":\"included\"}"}]}` + "\n"
	if err := os.WriteFile(filepath.Join(dir, "train.jsonl"), []byte(train), 0o644); err != nil {
		t.Fatalf("write train.jsonl: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "valid.jsonl"), []byte(valid), 0o644); err != nil {
		t.Fatalf("write valid.jsonl: %v", err)
	}
}

func TestAppleSiliconMutexExclusivityAndStaleLockRecovery(t *testing.T) {
	tmp := t.TempDir()
	mtx, err := NewAppleSiliconMutex(tmp)
	if err != nil {
		t.Fatalf("NewAppleSiliconMutex: %v", err)
	}

	// 1. First acquire succeeds; second concurrent acquire fails with ErrModelLockHeld.
	if _, err := mtx.Acquire("job_a", "mlx_lm.lora"); err != nil {
		t.Fatalf("first Acquire failed: %v", err)
	}
	if _, err := mtx.Acquire("job_b", "mlx_lm.lora"); !errors.Is(err, ErrModelLockHeld) {
		t.Fatalf("expected ErrModelLockHeld on second Acquire, got %v", err)
	}

	// 2. Release by wrong jobID is refused; release by owner succeeds.
	if err := mtx.Release("job_b"); err == nil {
		t.Fatalf("expected error releasing another job's lock")
	}
	if err := mtx.Release("job_a"); err != nil {
		t.Fatalf("Release job_a failed: %v", err)
	}

	// 3. Stale lock written by a dead PID auto-recovers cleanly.
	stale := ModelLockInfo{
		OwnerPID:   999999, // non-existent dead PID
		JobID:      "crashed_job",
		Purpose:    "mlx_lm.lora",
		AcquiredAt: time.Now().Add(-10 * time.Minute).UTC(),
	}
	raw, _ := json.Marshal(stale)
	if err := os.WriteFile(mtx.lockPath, raw, 0o644); err != nil {
		t.Fatalf("write stale lock: %v", err)
	}
	info, err := mtx.Acquire("job_recovered", "mlx_lm.lora")
	if err != nil || info.JobID != "job_recovered" {
		t.Fatalf("expected stale lock recovery, got info=%+v err=%v", info, err)
	}
	_ = mtx.Release("job_recovered")

	// 4. Parse macOS memory_pressure -Q output.
	pct, ok := ParseMemoryPressureFreePct("The system has 34359738368 (8388608 pages with a page size of 4096).\nSystem-wide memory free percentage: 63%\n")
	if !ok || pct != 63 {
		t.Fatalf("ParseMemoryPressureFreePct = (%d, %v), want (63, true)", pct, ok)
	}
}

func TestAsyncLoRAWorkerLifecycleAndFuse(t *testing.T) {
	root := testRepoRoot(t)
	workDir := t.TempDir()
	dataDir := filepath.Join(workDir, "data")
	seedSyntheticJSONLData(t, dataDir)

	worker, err := NewAsyncLoRAWorker(root, workDir, "uv")
	if err != nil {
		t.Fatalf("NewAsyncLoRAWorker: %v", err)
	}
	defer worker.Shutdown(2 * time.Second)

	handle, err := worker.StartTrainJob(context.Background(), TrainJobRequest{
		JobID:         "spike3_dry_job",
		Model:         "nativ-community/medgemma-2-E4B-it-8bit",
		DataDir:       dataDir,
		Iters:         4,
		NumLayers:     4,
		LossWeighting: "class_weighted",
		DryRun:        true,
	})
	if err != nil {
		t.Fatalf("StartTrainJob: %v", err)
	}
	if handle.PID <= 0 || handle.Status != "RUNNING" {
		t.Fatalf("unexpected handle: %+v", handle)
	}

	// Poll until background dry-run finishes and releases Single-Model-Owner lock.
	var finalStatus TrainJobStatus
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		st, perr := worker.PollTrainJob(handle.JobID)
		if perr == nil && st.Status == "COMPLETED" {
			finalStatus = st
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	if finalStatus.Status != "COMPLETED" {
		t.Fatalf("expected COMPLETED status, got %+v", finalStatus)
	}
	if finalStatus.LastCheckpointPath == "" || finalStatus.PeakMemGB == nil {
		t.Fatalf("expected checkpoint path & peak_mem_gb telemetry, got %+v", finalStatus)
	}

	// Wait briefly for reaper goroutine to release lock, then run FuseAdapter.
	var fuseRes FuseAdapterResult
	var ferr error
	fuseDir := filepath.Join(workDir, "fused_e4b")
	for attempt := 0; attempt < 20; attempt++ {
		fuseRes, ferr = worker.FuseAdapter(context.Background(), FuseAdapterRequest{
			JobID:      "spike3_dry_fuse",
			Model:      "nativ-community/medgemma-2-E4B-it-8bit",
			AdapterDir: handle.AdapterDir,
			SavePath:   fuseDir,
			DryRun:     true,
		})
		if !errors.Is(ferr, ErrModelLockHeld) {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if ferr != nil || fuseRes.Status != "FUSED" {
		t.Fatalf("FuseAdapter failed: res=%+v err=%v", fuseRes, ferr)
	}
	if _, err := os.Stat(filepath.Join(fuseDir, "config.json")); err != nil {
		t.Fatalf("expected fused config.json: %v", err)
	}
}

func TestAsyncLoRAWorkerCrashRecoveryResume(t *testing.T) {
	root := testRepoRoot(t)
	workDir := t.TempDir()
	dataDir := filepath.Join(workDir, "data")
	seedSyntheticJSONLData(t, dataDir)

	worker, err := NewAsyncLoRAWorker(root, workDir, "uv")
	if err != nil {
		t.Fatalf("NewAsyncLoRAWorker: %v", err)
	}
	defer worker.Shutdown(2 * time.Second)

	// Simulate an interrupted job whose worker process died after writing checkpoint 0000020.
	crashedID := "spike3_crashed_job"
	jobDir := worker.JobDir(crashedID)
	adapterDir := filepath.Join(jobDir, "adapters")
	if err := os.MkdirAll(adapterDir, 0o755); err != nil {
		t.Fatalf("mkdir adapters: %v", err)
	}
	ckptPath := filepath.Join(adapterDir, "0000020_adapters.safetensors")
	if err := os.WriteFile(ckptPath, []byte("CHECKPOINT_20\n"), 0o644); err != nil {
		t.Fatalf("write checkpoint: %v", err)
	}
	crashedStatus := map[string]any{
		"job_id":      crashedID,
		"status":      "RUNNING",
		"pid":         999998, // dead PID
		"model":       "nativ-community/medgemma-2-E4B-it-8bit",
		"adapter_dir": adapterDir,
	}
	raw, _ := json.MarshalIndent(crashedStatus, "", "  ")
	if err := os.WriteFile(filepath.Join(jobDir, "status.json"), raw, 0o644); err != nil {
		t.Fatalf("write crashed status.json: %v", err)
	}

	// PollTrainJob MUST detect dead PID -> INTERRUPTED_RESUMABLE and recover checkpoint path.
	polled, err := worker.PollTrainJob(crashedID)
	if err != nil {
		t.Fatalf("PollTrainJob crashed: %v", err)
	}
	if polled.Status != "INTERRUPTED_RESUMABLE" || polled.LastCheckpointPath != ckptPath {
		t.Fatalf("expected INTERRUPTED_RESUMABLE with ckpt %s, got %+v", ckptPath, polled)
	}

	// Resume cleanly from recovered checkpoint.
	resumed, err := worker.StartTrainJob(context.Background(), TrainJobRequest{
		JobID:             "spike3_resumed_job",
		Model:             "nativ-community/medgemma-2-E4B-it-8bit",
		DataDir:           dataDir,
		AdapterDir:        adapterDir,
		Iters:             4,
		ResumeAdapterFile: polled.LastCheckpointPath,
		DryRun:            true,
	})
	if err != nil {
		t.Fatalf("resumed StartTrainJob: %v", err)
	}
	if resumed.ResumedFrom != ckptPath {
		t.Fatalf("ResumedFrom = %q, want %q", resumed.ResumedFrom, ckptPath)
	}
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		st, perr := worker.PollTrainJob(resumed.JobID)
		if perr == nil && st.Status == "COMPLETED" {
			return
		}
		time.Sleep(100 * time.Millisecond)
	}
	t.Fatalf("resumed job did not reach COMPLETED within timeout")
}

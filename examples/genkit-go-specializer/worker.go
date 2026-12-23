package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// ---- Async LoRA Training & Fusion Schemas ----

type TrainJobRequest struct {
	JobID              string  `json:"job_id,omitempty"`
	Model              string  `json:"model"`
	DataDir            string  `json:"data_dir"`
	AdapterDir         string  `json:"adapter_dir,omitempty"`
	Iters              int     `json:"iters,omitempty"`
	NumLayers          int     `json:"num_layers,omitempty"`
	LearningRate       float64 `json:"learning_rate,omitempty"`
	MaxSeqLength       int     `json:"max_seq_length,omitempty"`
	SaveEvery          int     `json:"save_every,omitempty"`
	ValBatches         int     `json:"val_batches,omitempty"`
	Seed               int     `json:"seed,omitempty"`
	LossWeighting      string  `json:"loss_weighting,omitempty"` // unweighted, class_weighted, span_weighted
	LabelKey           string  `json:"label_key,omitempty"`
	ResumeAdapterFile  string  `json:"resume_adapter_file,omitempty"`
	MinMemoryFreePct   int     `json:"min_memory_free_pct,omitempty"`
	ManagedServerPID   string  `json:"managed_server_pid_file,omitempty"`
	DryRun             bool    `json:"dry_run,omitempty"`
}

type TrainJobHandle struct {
	JobID                 string           `json:"job_id"`
	PID                   int              `json:"pid"`
	Status                string           `json:"status"` // RUNNING
	JobDir                string           `json:"job_dir"`
	StatusPath            string           `json:"status_path"`
	LogPath               string           `json:"log_path"`
	AdapterDir            string           `json:"adapter_dir"`
	ResumedFrom           string           `json:"resumed_from,omitempty"`
	StoppedManagedPID     int              `json:"stopped_managed_pid,omitempty"`
	HostHealthPreLaunch   HostHealthReport `json:"host_health_pre_launch"`
	StartedAt             time.Time        `json:"started_at"`
}

type PollJobInput struct {
	JobID string `json:"job_id"`
}

type TrainJobStatus struct {
	JobID                 string          `json:"job_id"`
	Status                string          `json:"status"` // RUNNING, COMPLETED, FAILED, INTERRUPTED_RESUMABLE
	PID                   int             `json:"pid"`
	ProcessRunning        bool            `json:"process_running"`
	Model                 string          `json:"model"`
	AdapterDir            string          `json:"adapter_dir"`
	LossWeighting         string          `json:"loss_weighting"`
	LastCheckpointPath    string          `json:"last_checkpoint_path,omitempty"`
	ResumedFrom           string          `json:"resumed_from,omitempty"`
	PeakMemGB             *float64        `json:"peak_mem_gb,omitempty"`
	InitialTrainLoss      *float64        `json:"initial_train_loss,omitempty"`
	FinalTrainLoss        *float64        `json:"final_train_loss,omitempty"`
	InitialValLoss        *float64        `json:"initial_val_loss,omitempty"`
	FinalValLoss          *float64        `json:"final_val_loss,omitempty"`
	MemoryPressureMinPct  *int            `json:"memory_pressure_min_pct,omitempty"`
	WallS                 float64         `json:"wall_s,omitempty"`
	ReturnCode            *int            `json:"returncode,omitempty"`
	DryRun                bool            `json:"dry_run,omitempty"`
	RawStatusJSON         json.RawMessage `json:"raw_status_json,omitempty"`
}

type FuseAdapterRequest struct {
	JobID      string `json:"job_id"`
	Model      string `json:"model"`
	AdapterDir string `json:"adapter_dir"`
	SavePath   string `json:"save_path"`
	DryRun     bool   `json:"dry_run,omitempty"`
}

type FuseAdapterResult struct {
	JobID      string  `json:"job_id"`
	Status     string  `json:"status"` // FUSED or FAILED
	Model      string  `json:"model"`
	AdapterDir string  `json:"adapter_dir"`
	SavePath   string  `json:"save_path"`
	ReturnCode int     `json:"returncode"`
	WallS      float64 `json:"wall_s"`
	DryRun     bool    `json:"dry_run,omitempty"`
	LogTail    string  `json:"log_tail,omitempty"`
}

// AsyncLoRAWorker manages durable background mlx_lm.lora training and mlx_lm.fuse jobs
// under the Apple Silicon Single-Model-Owner mutex, preventing Dev UI / HTTP timeouts
// and guaranteeing clean child-PID teardown on exit.
type AsyncLoRAWorker struct {
	repoRoot  string
	workDir   string
	pythonBin string
	mutex     *AppleSiliconMutex

	mu          sync.Mutex
	activeProcs map[string]*exec.Cmd
}

func NewAsyncLoRAWorker(repoRoot, workDir, pythonBin string) (*AsyncLoRAWorker, error) {
	if strings.TrimSpace(pythonBin) == "" {
		pythonBin = "uv"
	}
	mtx, err := NewAppleSiliconMutex(workDir)
	if err != nil {
		return nil, err
	}
	return &AsyncLoRAWorker{
		repoRoot:    repoRoot,
		workDir:     workDir,
		pythonBin:   pythonBin,
		mutex:       mtx,
		activeProcs: make(map[string]*exec.Cmd),
	}, nil
}

func (w *AsyncLoRAWorker) JobDir(jobID string) string {
	return filepath.Join(w.workDir, "jobs", sanitizeRunID(jobID))
}

func (w *AsyncLoRAWorker) workerCommand(ctx context.Context, subArgs []string) *exec.Cmd {
	scriptPath := filepath.Join(w.repoRoot, "scripts", "mlx_lora_worker.py")
	var cmd *exec.Cmd
	if w.pythonBin == "uv" {
		args := append([]string{"run", "python", scriptPath}, subArgs...)
		cmd = exec.CommandContext(ctx, "uv", args...)
	} else {
		args := append([]string{scriptPath}, subArgs...)
		cmd = exec.CommandContext(ctx, w.pythonBin, args...)
	}
	cmd.Dir = w.repoRoot
	cmd.Env = append(os.Environ(), "HF_HUB_DISABLE_XET=1", "NO_PROXY=127.0.0.1,localhost")
	return cmd
}

// StartTrainJob acquires the Single-Model-Owner mutex, checks host memory pressure,
// stops any repo-managed eval server PID, launches scripts/mlx_lora_worker.py train
// asynchronously, and returns a durable job handle immediately.
func (w *AsyncLoRAWorker) StartTrainJob(ctx context.Context, req TrainJobRequest) (TrainJobHandle, error) {
	if strings.TrimSpace(req.Model) == "" || strings.TrimSpace(req.DataDir) == "" {
		return TrainJobHandle{}, fmt.Errorf("startTrainJob requires model and data_dir")
	}
	jobID := strings.TrimSpace(req.JobID)
	if jobID == "" {
		jobID = "lora_" + time.Now().UTC().Format("20060102T150405Z")
	}

	if _, err := w.mutex.Acquire(jobID, "mlx_lm.lora"); err != nil {
		return TrainJobHandle{}, err
	}

	releaseOnErr := true
	defer func() {
		if releaseOnErr {
			_ = w.mutex.Release(jobID)
		}
	}()

	stoppedPID := 0
	if strings.TrimSpace(req.ManagedServerPID) != "" {
		pid, err := StopManagedServerPID(req.ManagedServerPID, 5*time.Second)
		if err != nil {
			return TrainJobHandle{}, fmt.Errorf("stop managed eval server: %w", err)
		}
		stoppedPID = pid
	}

	minFreePct := req.MinMemoryFreePct
	if minFreePct <= 0 {
		minFreePct = 20
	}
	health := ProbeAppleSiliconHost(ctx, minFreePct)
	if !req.DryRun && !health.CleanHost {
		return TrainJobHandle{}, fmt.Errorf(
			"apple silicon clean-host check failed before training (free_pct=%d%%, competing=%v)",
			health.MemoryPressureFreePct, health.CompetingProcesses,
		)
	}

	jobDir := w.JobDir(jobID)
	if err := os.MkdirAll(jobDir, 0o755); err != nil {
		return TrainJobHandle{}, fmt.Errorf("create job dir %s: %w", jobDir, err)
	}
	adapterDir := strings.TrimSpace(req.AdapterDir)
	if adapterDir == "" {
		adapterDir = filepath.Join(jobDir, "adapters")
	}
	if err := os.MkdirAll(adapterDir, 0o755); err != nil {
		return TrainJobHandle{}, fmt.Errorf("create adapter dir %s: %w", adapterDir, err)
	}

	iters := req.Iters
	if iters <= 0 {
		iters = 60
	}
	numLayers := req.NumLayers
	if numLayers <= 0 {
		numLayers = 8
	}
	lr := req.LearningRate
	if lr <= 0 {
		lr = 3e-5
	}
	maxSeq := req.MaxSeqLength
	if maxSeq <= 0 {
		maxSeq = 1536
	}
	saveEvery := req.SaveEvery
	if saveEvery <= 0 {
		saveEvery = 20
	}
	valBatches := req.ValBatches
	if valBatches <= 0 {
		valBatches = 4
	}
	seed := req.Seed
	if seed == 0 {
		seed = 42
	}
	lossWeighting := strings.TrimSpace(req.LossWeighting)
	if lossWeighting == "" {
		lossWeighting = "unweighted"
	}
	labelKey := strings.TrimSpace(req.LabelKey)
	if labelKey == "" {
		labelKey = "label"
	}

	args := []string{
		"train",
		"--job-id", jobID,
		"--job-dir", jobDir,
		"--model", req.Model,
		"--data-dir", req.DataDir,
		"--adapter-dir", adapterDir,
		"--iters", strconv.Itoa(iters),
		"--num-layers", strconv.Itoa(numLayers),
		"--lr", strconv.FormatFloat(lr, 'g', -1, 64),
		"--max-seq-length", strconv.Itoa(maxSeq),
		"--save-every", strconv.Itoa(saveEvery),
		"--val-batches", strconv.Itoa(valBatches),
		"--seed", strconv.Itoa(seed),
		"--loss-weighting", lossWeighting,
		"--label-key", labelKey,
	}
	if strings.TrimSpace(req.ResumeAdapterFile) != "" {
		args = append(args, "--resume-adapter-file", req.ResumeAdapterFile)
	}
	if req.DryRun {
		args = append(args, "--dry-run")
	}

	// Background worker uses context.Background() so it outlives a single RPC/Dev-UI tool call.
	cmd := w.workerCommand(context.Background(), args)
	stderrLog, err := os.OpenFile(filepath.Join(jobDir, "worker_stdio.log"), os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return TrainJobHandle{}, fmt.Errorf("open worker log: %w", err)
	}
	cmd.Stdout = stderrLog
	cmd.Stderr = stderrLog

	if err := cmd.Start(); err != nil {
		_ = stderrLog.Close()
		return TrainJobHandle{}, fmt.Errorf("start mlx_lora_worker: %w", err)
	}

	// Persist initial spec + PID immediately so polling works even before Python flushes status.json.
	handle := TrainJobHandle{
		JobID:               jobID,
		PID:                 cmd.Process.Pid,
		Status:              "RUNNING",
		JobDir:              jobDir,
		StatusPath:          filepath.Join(jobDir, "status.json"),
		LogPath:             filepath.Join(jobDir, "train.log"),
		AdapterDir:          adapterDir,
		ResumedFrom:         req.ResumeAdapterFile,
		StoppedManagedPID:   stoppedPID,
		HostHealthPreLaunch: health,
		StartedAt:           time.Now().UTC(),
	}
	if raw, merr := json.MarshalIndent(handle, "", "  "); merr == nil {
		_ = os.WriteFile(filepath.Join(jobDir, "handle.json"), append(raw, '\n'), 0o644)
	}

	w.mu.Lock()
	w.activeProcs[jobID] = cmd
	w.mu.Unlock()
	releaseOnErr = false

	// Reap child process in background and guarantee Single-Model-Owner lock release on exit.
	go func() {
		_ = cmd.Wait()
		_ = stderrLog.Close()
		w.mu.Lock()
		delete(w.activeProcs, jobID)
		w.mu.Unlock()
		_ = w.mutex.Release(jobID)
	}()

	return handle, nil
}

// PollTrainJob inspects durable status.json + live OS PID state and detects interrupted/crashed
// runs so callers can resume directly from LastCheckpointPath.
func (w *AsyncLoRAWorker) PollTrainJob(jobID string) (TrainJobStatus, error) {
	if strings.TrimSpace(jobID) == "" {
		return TrainJobStatus{}, fmt.Errorf("job_id is required")
	}
	jobDir := w.JobDir(jobID)
	statusPath := filepath.Join(jobDir, "status.json")
	handlePath := filepath.Join(jobDir, "handle.json")

	raw, err := os.ReadFile(statusPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			// Worker may still be initializing; check handle.json.
			hraw, herr := os.ReadFile(handlePath)
			if herr != nil {
				return TrainJobStatus{}, fmt.Errorf("job %q not found under %s", jobID, jobDir)
			}
			var h TrainJobHandle
			if uerr := json.Unmarshal(hraw, &h); uerr != nil {
				return TrainJobStatus{}, uerr
			}
			alive := ProcessAlive(h.PID)
			st := "RUNNING"
			if !alive {
				st = "INTERRUPTED_RESUMABLE"
			}
			return TrainJobStatus{
				JobID:          h.JobID,
				Status:         st,
				PID:            h.PID,
				ProcessRunning: alive,
				AdapterDir:     h.AdapterDir,
				ResumedFrom:    h.ResumedFrom,
			}, nil
		}
		return TrainJobStatus{}, fmt.Errorf("read status %s: %w", statusPath, err)
	}

	var parsed TrainJobStatus
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return TrainJobStatus{}, fmt.Errorf("decode status %s: %w", statusPath, err)
	}
	parsed.RawStatusJSON = raw
	parsed.ProcessRunning = ProcessAlive(parsed.PID)

	// Crash-recovery detection: if status.json still says RUNNING but OS process is gone,
	// mark INTERRUPTED_RESUMABLE and recover the latest safetensors checkpoint on disk.
	if parsed.Status == "RUNNING" && !parsed.ProcessRunning {
		parsed.Status = "INTERRUPTED_RESUMABLE"
		if parsed.LastCheckpointPath == "" && parsed.AdapterDir != "" {
			if matches, gerr := filepath.Glob(filepath.Join(parsed.AdapterDir, "*_adapters.safetensors")); gerr == nil && len(matches) > 0 {
				parsed.LastCheckpointPath = matches[len(matches)-1]
			}
		}
	}

	return parsed, nil
}

// FuseAdapter runs `scripts/mlx_lora_worker.py fuse` under the Single-Model-Owner mutex
// so real LoRA adapters are always fused via `mlx_lm.fuse` before serving.
func (w *AsyncLoRAWorker) FuseAdapter(ctx context.Context, req FuseAdapterRequest) (FuseAdapterResult, error) {
	if strings.TrimSpace(req.Model) == "" || strings.TrimSpace(req.AdapterDir) == "" || strings.TrimSpace(req.SavePath) == "" {
		return FuseAdapterResult{}, fmt.Errorf("fuseAdapter requires model, adapter_dir, and save_path")
	}
	jobID := strings.TrimSpace(req.JobID)
	if jobID == "" {
		jobID = "fuse_" + time.Now().UTC().Format("20060102T150405Z")
	}
	if _, err := w.mutex.Acquire(jobID, "mlx_lm.fuse"); err != nil {
		return FuseAdapterResult{}, err
	}
	defer func() { _ = w.mutex.Release(jobID) }()

	jobDir := w.JobDir(jobID)
	if err := os.MkdirAll(jobDir, 0o755); err != nil {
		return FuseAdapterResult{}, err
	}

	args := []string{
		"fuse",
		"--job-id", jobID,
		"--job-dir", jobDir,
		"--model", req.Model,
		"--adapter-dir", req.AdapterDir,
		"--save-path", req.SavePath,
	}
	if req.DryRun {
		args = append(args, "--dry-run")
	}

	cmd := w.workerCommand(ctx, args)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()

	out := bytes.TrimSpace(stdout.Bytes())
	if len(out) == 0 {
		return FuseAdapterResult{}, fmt.Errorf("mlx_lora_worker fuse failed: %w (stderr=%s)", err, strings.TrimSpace(stderr.String()))
	}
	var res FuseAdapterResult
	if uerr := json.Unmarshal(out, &res); uerr != nil {
		return FuseAdapterResult{}, fmt.Errorf("decode fuse output: %w", uerr)
	}
	if err != nil && res.ReturnCode == 0 {
		res.ReturnCode = 1
		res.Status = "FAILED"
	}
	return res, nil
}

// Shutdown cleanly terminates any running child training workers so zero orphaned PIDs remain.
func (w *AsyncLoRAWorker) Shutdown(grace time.Duration) {
	w.mu.Lock()
	procs := make(map[string]*exec.Cmd, len(w.activeProcs))
	for id, cmd := range w.activeProcs {
		procs[id] = cmd
	}
	w.mu.Unlock()

	for jobID, cmd := range procs {
		if cmd.Process == nil {
			continue
		}
		_ = cmd.Process.Signal(syscall.SIGTERM)
		deadline := time.Now().Add(grace)
		for time.Now().Before(deadline) && ProcessAlive(cmd.Process.Pid) {
			time.Sleep(50 * time.Millisecond)
		}
		if ProcessAlive(cmd.Process.Pid) {
			_ = cmd.Process.Kill()
		}
		_ = w.mutex.Release(jobID)
	}
}

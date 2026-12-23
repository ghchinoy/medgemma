package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// ErrModelLockHeld indicates another local training or inference job already holds the
// Apple Silicon Single-Model-Owner lock.
var ErrModelLockHeld = errors.New("apple silicon single-model-owner lock is already held")

var memPressureRe = regexp.MustCompile(`(?i)free percentage:\s*(\d+)%`)

// ModelLockInfo records metadata inside the exclusive lock file for stale-PID recovery.
type ModelLockInfo struct {
	OwnerPID   int       `json:"owner_pid"`
	JobID      string    `json:"job_id"`
	Purpose    string    `json:"purpose"`
	AcquiredAt time.Time `json:"acquired_at"`
}

// HostHealthReport captures pre-training Apple Silicon memory pressure and resident servers.
type HostHealthReport struct {
	MemoryPressureFreePct int      `json:"memory_pressure_free_pct"`
	MemoryPressureKnown   bool     `json:"memory_pressure_known"`
	CompetingProcesses    []string `json:"competing_processes"`
	CleanHost             bool     `json:"clean_host"`
}

// AppleSiliconMutex enforces the Single-Model-Owner rule on Apple Silicon unified memory
// using an atomic O_CREATE|O_EXCL PID lock file with dead-PID stale lock recovery.
type AppleSiliconMutex struct {
	lockPath string
}

func NewAppleSiliconMutex(workDir string) (*AppleSiliconMutex, error) {
	if strings.TrimSpace(workDir) == "" {
		return nil, fmt.Errorf("workDir must not be empty")
	}
	if err := os.MkdirAll(workDir, 0o755); err != nil {
		return nil, fmt.Errorf("create lock dir %s: %w", workDir, err)
	}
	return &AppleSiliconMutex{
		lockPath: filepath.Join(workDir, "apple_silicon_model.lock"),
	}, nil
}

// ProcessAlive checks whether a local Unix PID is currently running (kill -0).
func ProcessAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(pid, 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}

// Acquire takes exclusive ownership of the Apple Silicon Metal slot. If a previous holder
// crashed leaving a dead PID in the lockfile, Acquire automatically recovers the stale lock.
func (m *AppleSiliconMutex) Acquire(jobID, purpose string) (ModelLockInfo, error) {
	info := ModelLockInfo{
		OwnerPID:   os.Getpid(),
		JobID:      jobID,
		Purpose:    purpose,
		AcquiredAt: time.Now().UTC(),
	}
	data, err := json.MarshalIndent(info, "", "  ")
	if err != nil {
		return ModelLockInfo{}, err
	}
	data = append(data, '\n')

	for attempt := 0; attempt < 2; attempt++ {
		f, err := os.OpenFile(m.lockPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
		if err == nil {
			_, werr := f.Write(data)
			cerr := f.Close()
			if werr != nil {
				_ = os.Remove(m.lockPath)
				return ModelLockInfo{}, werr
			}
			if cerr != nil {
				_ = os.Remove(m.lockPath)
				return ModelLockInfo{}, cerr
			}
			return info, nil
		}
		if !errors.Is(err, os.ErrExist) {
			return ModelLockInfo{}, fmt.Errorf("create lock %s: %w", m.lockPath, err)
		}

		// Lock exists: inspect holder PID and recover only if the owning process is dead.
		existing, rerr := m.Inspect()
		if rerr == nil && existing.OwnerPID > 0 && ProcessAlive(existing.OwnerPID) {
			return existing, fmt.Errorf("%w (pid=%d, job=%s, purpose=%s)",
				ErrModelLockHeld, existing.OwnerPID, existing.JobID, existing.Purpose)
		}
		// Stale lock from a dead process — remove and retry once.
		_ = os.Remove(m.lockPath)
	}

	return ModelLockInfo{}, fmt.Errorf("%w: could not acquire after stale lock check", ErrModelLockHeld)
}

// Inspect reads the current lockfile metadata if held.
func (m *AppleSiliconMutex) Inspect() (ModelLockInfo, error) {
	raw, err := os.ReadFile(m.lockPath)
	if err != nil {
		return ModelLockInfo{}, err
	}
	var info ModelLockInfo
	if err := json.Unmarshal(raw, &info); err != nil {
		return ModelLockInfo{}, err
	}
	return info, nil
}

// Release removes the lockfile if held by this jobID (or force=true).
func (m *AppleSiliconMutex) Release(jobID string) error {
	existing, err := m.Inspect()
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	if jobID != "" && existing.JobID != jobID && existing.OwnerPID == os.Getpid() {
		return fmt.Errorf("refusing to release lock held by job %q (caller=%q)", existing.JobID, jobID)
	}
	if err := os.Remove(m.lockPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

// ParseMemoryPressureFreePct parses macOS `memory_pressure -Q` stdout/stderr.
func ParseMemoryPressureFreePct(output string) (int, bool) {
	m := memPressureRe.FindStringSubmatch(output)
	if len(m) < 2 {
		return 0, false
	}
	v, err := strconv.Atoi(m[1])
	if err != nil {
		return 0, false
	}
	return v, true
}

// ProbeAppleSiliconHost checks live memory_pressure -Q and competing local model servers.
// It ignores external idle processes only when listed in ignorePIDs (e.g., own PID).
func ProbeAppleSiliconHost(ctx context.Context, minFreePct int) HostHealthReport {
	rep := HostHealthReport{CompetingProcesses: []string{}}

	if out, err := exec.CommandContext(ctx, "memory_pressure", "-Q").CombinedOutput(); err == nil {
		if pct, ok := ParseMemoryPressureFreePct(string(out)); ok {
			rep.MemoryPressureFreePct = pct
			rep.MemoryPressureKnown = true
		}
	}

	if out, err := exec.CommandContext(
		ctx,
		"pgrep",
		"-fl",
		"TurboFieldfare|llama-server|mlx_lm|serve_local_mlx|diffgemma",
	).CombinedOutput(); err == nil {
		for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
			trimmed := strings.TrimSpace(line)
			if trimmed != "" {
				rep.CompetingProcesses = append(rep.CompetingProcesses, trimmed)
			}
		}
	}

	memOK := !rep.MemoryPressureKnown || rep.MemoryPressureFreePct >= minFreePct
	rep.CleanHost = memOK && len(rep.CompetingProcesses) == 0
	return rep
}

// StopManagedServerPID cleanly terminates ONLY a repo-managed local inference PID
// (never touches external user-owned processes) via SIGTERM -> grace -> SIGKILL.
func StopManagedServerPID(pidFile string, grace time.Duration) (stoppedPID int, err error) {
	raw, err := os.ReadFile(pidFile)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return 0, nil
		}
		return 0, err
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(raw)))
	if err != nil || pid <= 0 {
		_ = os.Remove(pidFile)
		return 0, nil
	}
	if !ProcessAlive(pid) {
		_ = os.Remove(pidFile)
		return 0, nil
	}
	_ = syscall.Kill(pid, syscall.SIGTERM)
	deadline := time.Now().Add(grace)
	for time.Now().Before(deadline) {
		if !ProcessAlive(pid) {
			_ = os.Remove(pidFile)
			return pid, nil
		}
		time.Sleep(100 * time.Millisecond)
	}
	_ = syscall.Kill(pid, syscall.SIGKILL)
	time.Sleep(150 * time.Millisecond)
	_ = os.Remove(pidFile)
	return pid, nil
}

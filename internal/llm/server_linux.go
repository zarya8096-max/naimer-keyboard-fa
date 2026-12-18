//go:build linux

package llm

import (
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/naimer-fa/naimer-fa/internal/config"
)

// ServerManager optionally manages a local llama-server child process on Linux.
type ServerManager struct {
	mu  sync.Mutex
	cmd *exec.Cmd
}

// NewServerManager returns a new ServerManager.
func NewServerManager() *ServerManager {
	return &ServerManager{}
}

// FindAssets locates llama-server and a .gguf model file if installed locally.
func FindAssets(cfg config.LLMConf) (serverExe, modelFile string) {
	exePath, _ := os.Executable()
	exeDir := filepath.Dir(exePath)

	serverCandidates := []string{
		cfg.ServerPath,
		filepath.Join(exeDir, "llama-server"),
		filepath.Join(exeDir, "llama", "llama-server"),
		filepath.Join(config.Dir(), "llama", "llama-server"),
		filepath.Join(config.ModelsDir(), "llama-server"),
	}
	for _, p := range serverCandidates {
		if p == "" {
			continue
		}
		if fi, err := os.Stat(p); err == nil && !fi.IsDir() {
			serverExe = p
			break
		}
	}
	if serverExe == "" {
		if p, err := exec.LookPath("llama-server"); err == nil {
			serverExe = p
		}
	}

	if cfg.ModelPath != "" {
		if fi, err := os.Stat(cfg.ModelPath); err == nil && !fi.IsDir() {
			modelFile = cfg.ModelPath
		}
	}
	if modelFile == "" {
		dirs := []string{
			config.ModelsDir(),
			filepath.Join(exeDir, "models"),
			exeDir,
		}
		for _, d := range dirs {
			entries, err := os.ReadDir(d)
			if err != nil {
				continue
			}
			for _, e := range entries {
				if !e.IsDir() && strings.HasSuffix(strings.ToLower(e.Name()), ".gguf") {
					modelFile = filepath.Join(d, e.Name())
					break
				}
			}
			if modelFile != "" {
				break
			}
		}
	}
	return serverExe, modelFile
}

// StartIfNeeded spawns llama-server silently if configured and not already running.
func (m *ServerManager) StartIfNeeded(cfg config.LLMConf, rr *Reranker) bool {
	if !cfg.Enabled || !cfg.AutoStart {
		return false
	}
	prov := strings.ToLower(cfg.Provider)
	if prov != "llamacpp" && prov != "llama.cpp" && prov != "llama-server" {
		return false
	}
	if rr.HealthCheck(cfg) {
		return true
	}

	serverExe, modelFile := FindAssets(cfg)
	if serverExe == "" || modelFile == "" {
		return false
	}

	port := "8080"
	host := "127.0.0.1"
	if u, err := url.Parse(cfg.BaseURL); err == nil {
		if h := u.Hostname(); h != "" {
			host = h
		}
		if p := u.Port(); p != "" {
			port = p
		}
	}

	args := []string{
		"-m", modelFile,
		"--host", host,
		"--port", port,
		"-c", "1024",
		"-np", "1",
		"--no-webui",
	}
	if cfg.Threads > 0 {
		args = append(args, "-t", strconv.Itoa(cfg.Threads))
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cmd != nil && m.cmd.Process != nil {
		return true
	}
	cmd := exec.Command(serverExe, args...)
	cmd.Dir = filepath.Dir(serverExe)
	if err := cmd.Start(); err != nil {
		return false
	}
	m.cmd = cmd
	return true
}

// Stop terminates the managed llama-server child process if running.
func (m *ServerManager) Stop() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cmd != nil && m.cmd.Process != nil {
		_ = m.cmd.Process.Kill()
		_, _ = m.cmd.Process.Wait()
	}
	m.cmd = nil
}

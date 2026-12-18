//go:build !windows && !linux

package llm

import "github.com/naimer-fa/naimer-fa/internal/config"

// ServerManager is a no-op on non-Windows platforms.
type ServerManager struct{}

func NewServerManager() *ServerManager                               { return &ServerManager{} }
func FindAssets(_ config.LLMConf) (string, string)                   { return "", "" }
func (m *ServerManager) StartIfNeeded(_ config.LLMConf, _ *Reranker) bool { return false }
func (m *ServerManager) Stop()                                       {}

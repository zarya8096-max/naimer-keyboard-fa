package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/naimer-fa/naimer-fa/internal/config"
)

// Reranker optionally asks a local LLM (Ollama or OpenAI-compatible server like llama.cpp)
// to pick the most natural Persian sentence from a small shortlist of beam candidates.
type Reranker struct {
	client *http.Client
}

// NewReranker creates a new reranker with a shared HTTP client.
func NewReranker() *Reranker {
	return &Reranker{
		client: &http.Client{
			Transport: &http.Transport{
				MaxIdleConns:    4,
				IdleConnTimeout: 60 * time.Second,
			},
		},
	}
}

// PickBest returns the 0-based index of the most natural Persian candidate in cands,
// or 0 if disabled, only 1 candidate, or the local server fails/times out.
func (r *Reranker) PickBest(ctx context.Context, cfg config.LLMConf, cands []string) int {
	if !cfg.Enabled || len(cands) <= 1 || cfg.BaseURL == "" || cfg.Model == "" {
		return 0
	}
	if len(cands) > 6 {
		cands = cands[:6]
	}

	var sb strings.Builder
	sb.WriteString("از بین جمله‌های فارسی زیر، فقط شماره طبیعی‌ترین و درست‌ترین جمله را بنویس (فقط یک عدد از 1 تا ")
	sb.WriteString(strconv.Itoa(len(cands)))
	sb.WriteString("، بدون توضیح):\n")
	for i, c := range cands {
		fmt.Fprintf(&sb, "%d. %s\n", i+1, c)
	}
	sb.WriteString("پاسخ:")
	prompt := sb.String()

	tctx, cancel := context.WithTimeout(ctx, time.Duration(cfg.TimeoutMs)*time.Millisecond)
	defer cancel()

	var (
		reply string
		err   error
	)
	if strings.EqualFold(cfg.Provider, "openai") {
		reply, err = r.callOpenAI(tctx, cfg, prompt)
	} else {
		reply, err = r.callOllama(tctx, cfg, prompt)
	}
	if err != nil {
		return 0
	}
	return parseChoice(reply, len(cands))
}

func (r *Reranker) callOllama(ctx context.Context, cfg config.LLMConf, prompt string) (string, error) {
	url := strings.TrimRight(cfg.BaseURL, "/") + "/api/generate"
	payload := map[string]any{
		"model":  cfg.Model,
		"prompt": prompt,
		"stream": false,
		"options": map[string]any{
			"temperature": 0,
			"num_predict": 4,
		},
	}
	body, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := r.client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("ollama status %d", resp.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4096))
	if err != nil {
		return "", err
	}
	var out struct {
		Response string `json:"response"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return "", err
	}
	return out.Response, nil
}

func (r *Reranker) callOpenAI(ctx context.Context, cfg config.LLMConf, prompt string) (string, error) {
	url := strings.TrimRight(cfg.BaseURL, "/") + "/v1/chat/completions"
	payload := map[string]any{
		"model": cfg.Model,
		"messages": []map[string]string{
			{"role": "user", "content": prompt},
		},
		"temperature": 0,
		"max_tokens":  4,
	}
	body, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := r.client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("openai status %d", resp.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 8192))
	if err != nil {
		return "", err
	}
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &out); err != nil || len(out.Choices) == 0 {
		return "", err
	}
	return out.Choices[0].Message.Content, nil
}

func parseChoice(reply string, n int) int {
	for _, ch := range reply {
		d := -1
		if ch >= '1' && ch <= '9' {
			d = int(ch - '0')
		} else if ch >= '۱' && ch <= '۹' {
			d = int(ch - '۰')
		}
		if d >= 1 && d <= n {
			return d - 1
		}
	}
	return 0
}

package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/naimer-fa/naimer-fa/internal/config"
)

// CandidateScore carries the statistical decomposition of a beam hypothesis.
type CandidateScore struct {
	Text    string
	LMScore float64 // trigram log P(text)
	ChScore float64 // channel log P(keys|text) + orthography bonuses
	Score   float64 // LMWeight*LMScore + ChScore
}

// Reranker scores beam hypotheses using a local neural language model.
// For provider="llamacpp", it computes exact token log-probabilities ln P_LLM(text|context)
// using /tokenize + /completion with KV-cache reuse and trie branching (mirroring macOS naimer-keyboard).
// For provider="ollama" / "openai", it falls back to prompt-based selection.
type Reranker struct {
	client *http.Client
}

// NewReranker creates a new reranker with a shared keep-alive HTTP client.
func NewReranker() *Reranker {
	return &Reranker{
		client: &http.Client{
			Transport: &http.Transport{
				MaxIdleConns:        8,
				MaxIdleConnsPerHost: 8,
				IdleConnTimeout:     90 * time.Second,
			},
		},
	}
}

// HealthCheck reports whether the configured local LLM endpoint is currently responding.
func (r *Reranker) HealthCheck(cfg config.LLMConf) bool {
	if cfg.BaseURL == "" {
		return false
	}
	ctx, cancel := context.WithTimeout(context.Background(), 800*time.Millisecond)
	defer cancel()
	base := strings.TrimRight(cfg.BaseURL, "/")
	url := base + "/health"
	if strings.EqualFold(cfg.Provider, "ollama") {
		url = base + "/api/tags"
	} else if strings.EqualFold(cfg.Provider, "openai") {
		url = base + "/v1/models"
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return false
	}
	resp, err := r.client.Do(req)
	if err != nil {
		return false
	}
	_ = resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

// PickBest returns the 0-based index of the best hypothesis according to the neural LM.
func (r *Reranker) PickBest(ctx context.Context, cfg config.LLMConf, cands []string) int {
	cs := make([]CandidateScore, len(cands))
	for i, s := range cands {
		cs[i] = CandidateScore{Text: s}
	}
	return r.ScoreAndPick(ctx, cfg, 0.93, "", cs)
}

// ScoreAndPick evaluates top beam hypotheses with the neural LM and returns the winning index.
// When provider="llamacpp", it computes exact Bayesian posterior:
//
//	lambda * (w * ln P_LLM(text|context) + (1-w) * LMScore) + ChScore
func (r *Reranker) ScoreAndPick(ctx context.Context, cfg config.LLMConf, lmLambda float64, prevContext string, cands []CandidateScore) int {
	if !cfg.Enabled || len(cands) <= 1 || cfg.BaseURL == "" {
		return 0
	}
	limit := cfg.Shortlist
	if limit < 2 {
		limit = 6
	}
	if len(cands) > limit {
		cands = cands[:limit]
	}

	// Fast path: if the statistical winner is overwhelmingly ahead, don't stall typing.
	if cands[0].Score-cands[1].Score > 9.0 {
		return 0
	}

	tctx, cancel := context.WithTimeout(ctx, time.Duration(cfg.TimeoutMs)*time.Millisecond)
	defer cancel()

	switch strings.ToLower(cfg.Provider) {
	case "llamacpp", "llama.cpp", "llama-server":
		idx, err := r.scoreLlamaCpp(tctx, cfg, lmLambda, prevContext, cands)
		if err == nil {
			return idx
		}
		return 0
	case "ollama":
		if cfg.Model == "" {
			return 0
		}
		texts := make([]string, len(cands))
		for i, c := range cands {
			texts[i] = c.Text
		}
		prompt := buildPickPrompt(prevContext, texts)
		reply, err := r.callOllama(tctx, cfg, prompt)
		if err != nil {
			return 0
		}
		return parseChoice(reply, len(cands))
	case "openai":
		if cfg.Model == "" {
			return 0
		}
		texts := make([]string, len(cands))
		for i, c := range cands {
			texts[i] = c.Text
		}
		prompt := buildPickPrompt(prevContext, texts)
		reply, err := r.callOpenAI(tctx, cfg, prompt)
		if err != nil {
			return 0
		}
		return parseChoice(reply, len(cands))
	default:
		return 0
	}
}

// ScoreLogProbs exposes raw per-candidate natural log probabilities from llama-server (for benchmarking).
func (r *Reranker) ScoreLogProbs(ctx context.Context, cfg config.LLMConf, prevContext string, texts []string) ([]float64, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	tctx, cancel := context.WithTimeout(ctx, time.Duration(cfg.TimeoutMs)*time.Millisecond)
	defer cancel()
	return r.computeSeqLogProbs(tctx, strings.TrimRight(cfg.BaseURL, "/"), prevContext, texts)
}

func (r *Reranker) scoreLlamaCpp(ctx context.Context, cfg config.LLMConf, lmLambda float64, prevContext string, cands []CandidateScore) (int, error) {
	base := strings.TrimRight(cfg.BaseURL, "/")
	texts := make([]string, len(cands))
	for i, c := range cands {
		texts[i] = c.Text
	}
	lps, err := r.computeSeqLogProbs(ctx, base, prevContext, texts)
	if err != nil {
		return 0, err
	}

	w := cfg.Weight
	if w <= 0 || w > 1 {
		w = 0.88
	}
	if lmLambda <= 0 {
		lmLambda = 0.93
	}

	bestIdx := 0
	bestScore := math.Inf(-1)
	for i, c := range cands {
		combinedLM := w*lps[i] + (1.0-w)*c.LMScore
		sc := lmLambda*combinedLM + c.ChScore
		if sc > bestScore {
			bestScore = sc
			bestIdx = i
		}
	}
	return bestIdx, nil
}

type tokTrieNode struct {
	children map[int]*tokTrieNode
	order    []int
	candIdxs []int // candidate indices terminating at this node
}

func (r *Reranker) computeSeqLogProbs(ctx context.Context, base, prevContext string, texts []string) ([]float64, error) {
	// Tokenize optional shared context prefix.
	prefixStr := ""
	if s := strings.TrimSpace(prevContext); s != "" {
		prefixStr = s + "\n"
	}

	var prefixToks []int
	var err error
	if prefixStr != "" {
		prefixToks, err = r.llamaTokenize(ctx, base, prefixStr, true)
		if err != nil {
			return nil, err
		}
	}

	seqs := make([][]int, len(texts))
	for i, txt := range texts {
		full := prefixStr + txt
		toks, err := r.llamaTokenize(ctx, base, full, true)
		if err != nil {
			return nil, err
		}
		if len(toks) == 0 {
			return nil, fmt.Errorf("empty token sequence")
		}
		seqs[i] = toks
	}

	// Find common prefix across all sequences (must at least be >= len(prefixToks)).
	common := len(seqs[0])
	for _, s := range seqs[1:] {
		if len(s) < common {
			common = len(s)
		}
		for j := 0; j < common; j++ {
			if s[j] != seqs[0][j] {
				common = j
				break
			}
		}
	}
	if common < 1 {
		common = 1 // need at least 1 context token (e.g. BOS) to predict next token
	}
	// Never score tokens inside prevContext itself.
	if len(prefixToks) > common {
		common = len(prefixToks)
	}

	// Build a token trie over the diverging suffixes so identical sub-paths share forward passes.
	root := &tokTrieNode{}
	for i, s := range seqs {
		node := root
		for j := common; j < len(s); j++ {
			tok := s[j]
			if node.children == nil {
				node.children = make(map[int]*tokTrieNode, 2)
			}
			nxt := node.children[tok]
			if nxt == nil {
				nxt = &tokTrieNode{}
				node.children[tok] = nxt
				node.order = append(node.order, tok)
			}
			node = nxt
		}
		node.candIdxs = append(node.candIdxs, i)
	}

	scores := make([]float64, len(texts))
	// Copy base prefix (reuse backing buffer safely).
	curPrompt := make([]int, common, common+64)
	copy(curPrompt, seqs[0][:common])

	var dfs func(node *tokTrieNode, prompt []int, acc float64) error
	dfs = func(node *tokTrieNode, prompt []int, acc float64) error {
		for _, ci := range node.candIdxs {
			scores[ci] = acc
		}
		if len(node.order) == 0 {
			return nil
		}

		// One call with n_probs=512 forced to first child fetches exact full-vocab softmax
		// logprobs for all siblings that land inside the top 512 tokens.
		firstTok := node.order[0]
		nProbs := 1
		if len(node.order) > 1 {
			nProbs = 512
		}
		lpMap, err := r.llamaStepLogProbs(ctx, base, prompt, firstTok, nProbs)
		if err != nil {
			return err
		}

		for _, tok := range node.order {
			lp, ok := lpMap[tok]
			if !ok {
				// Token outside top-512: single forced logit_bias lookup with cached prefix KV.
				lp2, err := r.llamaStepLogProbs(ctx, base, prompt, tok, 1)
				if err != nil {
					return err
				}
				var ok2 bool
				lp, ok2 = lp2[tok]
				if !ok2 {
					lp = -18.0
				}
			}
			if lp < -30.0 {
				lp = -30.0
			}
			child := node.children[tok]
			if err := dfs(child, append(prompt, tok), acc+lp); err != nil {
				return err
			}
		}
		return nil
	}

	if err := dfs(root, curPrompt, 0.0); err != nil {
		return nil, err
	}
	return scores, nil
}

func (r *Reranker) llamaTokenize(ctx context.Context, base, content string, addSpecial bool) ([]int, error) {
	body, _ := json.Marshal(map[string]any{
		"content":     content,
		"add_special": addSpecial,
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/tokenize", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := r.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("tokenize status %d", resp.StatusCode)
	}
	var out struct {
		Tokens []int `json:"tokens"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<18)).Decode(&out); err != nil {
		return nil, err
	}
	return out.Tokens, nil
}

// llamaStepLogProbs evaluates raw pre-sampling softmax log-probabilities for the next token after prompt.
// It uses logit_bias to force targetTok as the sampled token so completion_probabilities[0].logprob
// always contains targetTok's exact full-vocab raw log-probability (even outside top nProbs).
func (r *Reranker) llamaStepLogProbs(ctx context.Context, base string, prompt []int, targetTok, nProbs int) (map[int]float64, error) {
	payload := map[string]any{
		"prompt":              prompt,
		"n_predict":           1,
		"n_probs":             nProbs,
		"post_sampling_probs": false,
		"temperature":         0.0,
		"cache_prompt":        true,
		"ignore_eos":          true,
		"logit_bias":          [][]any{{targetTok, 100.0}},
	}
	body, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/completion", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := r.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("completion status %d", resp.StatusCode)
	}
	var out struct {
		CompletionProbabilities []struct {
			ID          int     `json:"id"`
			LogProb     float64 `json:"logprob"`
			TopLogProbs []struct {
				ID      int     `json:"id"`
				LogProb float64 `json:"logprob"`
			} `json:"top_logprobs"`
		} `json:"completion_probabilities"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&out); err != nil {
		return nil, err
	}
	res := make(map[int]float64, nProbs+1)
	if len(out.CompletionProbabilities) > 0 {
		p0 := out.CompletionProbabilities[0]
		res[p0.ID] = p0.LogProb
		for _, t := range p0.TopLogProbs {
			res[t.ID] = t.LogProb
		}
	}
	return res, nil
}

func buildPickPrompt(prevContext string, cands []string) string {
	var sb strings.Builder
	if ctx := strings.TrimSpace(prevContext); ctx != "" {
		sb.WriteString("متن قبلی: ")
		sb.WriteString(ctx)
		sb.WriteString("\n")
	}
	sb.WriteString("از بین جمله‌های فارسی زیر، فقط شماره طبیعی‌ترین و درست‌ترین جمله را بنویس (فقط یک عدد از 1 تا ")
	sb.WriteString(strconv.Itoa(len(cands)))
	sb.WriteString("، بدون توضیح):\n")
	for i, c := range cands {
		fmt.Fprintf(&sb, "%d. %s\n", i+1, c)
	}
	sb.WriteString("پاسخ:")
	return sb.String()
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

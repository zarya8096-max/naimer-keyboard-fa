package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/naimer-fa/naimer-fa/internal/config"
)

func TestLlamaCppExactLogProbTrie(t *testing.T) {
	// Toy tokenizer: BOS=1, each space-separated word gets a deterministic token ID.
	vocab := map[string]int{
		"سلام": 10, "خوبی": 11, "چطوری": 12,
		"به": 20, "رو": 21, "نظرم": 22, "خوبه": 23,
	}
	// Make "به نظرم خوبه" strongly higher logprob than "رو نظرم خوبه"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/tokenize":
			var req struct {
				Content string `json:"content"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			toks := []int{1}
			for _, f := range strings.Fields(req.Content) {
				if id, ok := vocab[f]; ok {
					toks = append(toks, id)
				} else {
					toks = append(toks, 99)
				}
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"tokens": toks})
		case "/completion":
			var req struct {
				Prompt    []int       `json:"prompt"`
				LogitBias [][]float64 `json:"logit_bias"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			forced := int(req.LogitBias[0][0])
			// Return raw pre-sampling probs where token 20 ("به") dominates 21 ("رو").
			top := []map[string]any{
				{"id": 20, "logprob": -0.2},
				{"id": 21, "logprob": -3.5},
				{"id": 22, "logprob": -0.1},
				{"id": 23, "logprob": -0.3},
			}
			forcedLP := -8.0
			for _, x := range top {
				if x["id"].(int) == forced {
					forcedLP = x["logprob"].(float64)
				}
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"completion_probabilities": []map[string]any{
					{
						"id":           forced,
						"logprob":      forcedLP,
						"top_logprobs": top,
					},
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	rr := NewReranker()
	cfg := config.LLMConf{
		Enabled:   true,
		Provider:  "llamacpp",
		BaseURL:   srv.URL,
		TimeoutMs: 2000,
		Shortlist: 4,
		Weight:    0.9,
	}
	cands := []CandidateScore{
		{Text: "رو نظرم خوبه", LMScore: -5.0, ChScore: 0, Score: -4.65},
		{Text: "به نظرم خوبه", LMScore: -5.5, ChScore: 0, Score: -5.115},
	}
	got := rr.ScoreAndPick(context.Background(), cfg, 0.93, "", cands)
	if got != 1 {
		t.Fatalf("expected neural LM to pick index 1 ('به نظرم خوبه'), got %d", got)
	}
}

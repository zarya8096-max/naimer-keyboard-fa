package decoder

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode"

	"github.com/naimer-fa/naimer-fa/internal/config"
)

// LearnedData stores the user's personal word, bigram, and trigram counts locally.
type LearnedData struct {
	Version  int                       `json:"version"`
	Words    map[string]int64          `json:"words"`
	Bigrams  map[string]map[string]int `json:"bigrams"`
	Trigrams map[string]map[string]int `json:"trigrams"` // key: "w1\tw2" -> w3 -> count
}

func newLearnedData() *LearnedData {
	return &LearnedData{
		Version:  2,
		Words:    make(map[string]int64),
		Bigrams:  make(map[string]map[string]int),
		Trigrams: make(map[string]map[string]int),
	}
}

func learnedPath() string {
	return filepath.Join(config.Dir(), "learned.json")
}

func typedLogPath() string {
	return filepath.Join(config.Dir(), "typed.jsonl")
}

func loadLearned() *LearnedData {
	ld := newLearnedData()
	b, err := os.ReadFile(learnedPath())
	if err != nil {
		return ld
	}
	if err := json.Unmarshal(b, ld); err != nil {
		return newLearnedData()
	}
	if ld.Words == nil {
		ld.Words = make(map[string]int64)
	}
	if ld.Bigrams == nil {
		ld.Bigrams = make(map[string]map[string]int)
	}
	if ld.Trigrams == nil {
		ld.Trigrams = make(map[string]map[string]int)
	}
	return ld
}

func (ld *LearnedData) save() error {
	if err := os.MkdirAll(config.Dir(), 0o700); err != nil {
		return err
	}
	b, err := json.Marshal(ld)
	if err != nil {
		return err
	}
	return os.WriteFile(learnedPath(), b, 0o600)
}

func shouldRecordLine(line string) bool {
	digits := 0
	for _, r := range line {
		if unicode.IsDigit(r) {
			digits++
			if digits >= 6 {
				return false // avoid recording phone numbers, OTPs, cards
			}
		}
	}
	return strings.TrimSpace(line) != ""
}

func appendTypedLog(line string) {
	if !shouldRecordLine(line) {
		return
	}
	_ = os.MkdirAll(config.Dir(), 0o700)
	f, err := os.OpenFile(typedLogPath(), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return
	}
	defer f.Close()
	rec := struct {
		TS   string `json:"ts"`
		Text string `json:"text"`
	}{
		TS:   time.Now().UTC().Format(time.RFC3339),
		Text: line,
	}
	if b, err := json.Marshal(rec); err == nil {
		_, _ = f.Write(append(b, '\n'))
	}
}

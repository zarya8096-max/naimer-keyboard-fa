package composer

import (
	"context"
	"strings"
	"sync"

	"github.com/naimer-fa/naimer-fa/internal/decoder"
	"github.com/naimer-fa/naimer-fa/internal/keymap"
	"github.com/naimer-fa/naimer-fa/internal/llm"
)

// Edit describes the minimal incremental change to apply to the focused text field.
type Edit struct {
	Backspaces  int
	Insert      string
	Candidates  []string // current top word candidates for overlay display
	Shown       string   // full currently composed line
	PassThrough bool     // if true, let Windows process the key normally
}

// Composer maintains the state of the active line being typed with Naimer FA.
type Composer struct {
	mu       sync.Mutex
	dec      *decoder.Decoder
	reranker *llm.Reranker

	words    []decoder.WordInput
	shown    []rune // UTF-32 runes currently emitted to the screen for this line
	prevLine string // last committed line, fed as context to neural LM scorer

	// Alternative cycling state (Both-Shift)
	wordAlts    []string
	wordAltIdx  int
	lineAlts    []decoder.LineCandidate
	lineAltIdx  int
	lastCands   []string
	lastDecided []string
	pendingCorr bool
	pendingIdx  int
}

// New creates a new Composer backed by dec.
func New(dec *decoder.Decoder, rr *llm.Reranker) *Composer {
	return &Composer{
		dec:      dec,
		reranker: rr,
	}
}

// Reset clears the current composing line without sending any keystrokes.
func (c *Composer) Reset() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.words = nil
	c.shown = nil
	c.wordAlts = nil
	c.wordAltIdx = 0
	c.lineAlts = nil
	c.lineAltIdx = 0
	c.lastCands = nil
	c.lastDecided = nil
}

// IsEmpty reports whether there is no active composing line.
func (c *Composer) IsEmpty() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.words) == 0
}

// CurrentShown returns the text currently composed.
func (c *Composer) CurrentShown() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return string(c.shown)
}

// OnKey processes a physical QWERTY printable key (lowercase ASCII byte) and shift flag.
func (c *Composer) OnKey(key byte, shifted bool) Edit {
	c.mu.Lock()
	defer c.mu.Unlock()

	lay := c.dec.Layout()
	c.clearCyclesLocked()

	if shifted {
		if r, ok := lay.ExactShft[key]; ok {
			if hk, isLetter := lay.RuneToKey[keymap.NormalizeRune(r)]; isLetter {
				return c.appendLetterLocked(hk, r, true)
			}
			return c.appendSeparatorLocked(string(r))
		}
		return Edit{PassThrough: true}
	}

	if lay.IsHomeKey(key) {
		return c.appendLetterLocked(key, 0, false)
	}

	// Off-row exact Persian key (e.g. 'q' -> 'ض', 'p' -> 'ح', '[' -> 'ج')
	if r, ok := lay.Exact[key]; ok {
		if hk, isLetter := lay.RuneToKey[keymap.NormalizeRune(r)]; isLetter {
			return c.appendLetterLocked(hk, r, true)
		}
		return c.appendSeparatorLocked(string(r))
	}

	return Edit{PassThrough: true}
}

// OnSpace commits the current word, optionally reranks with local neural LM, and emits a space.
func (c *Composer) OnSpace() Edit {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.clearCyclesLocked()

	if len(c.words) == 0 {
		return Edit{PassThrough: true}
	}
	return c.appendSeparatorLocked(" ")
}

// OnZWNJ inserts a zero-width non-joiner inside the current word as a literal separator.
func (c *Composer) OnZWNJ() Edit {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.clearCyclesLocked()
	if len(c.words) == 0 {
		return Edit{Insert: string(keymap.ZWNJ)}
	}
	return c.appendSeparatorLocked(string(keymap.ZWNJ))
}

// OnEnter finishes the line with EOS scoring, records it for learning, and passes Enter through.
func (c *Composer) OnEnter() Edit {
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.words) == 0 {
		return Edit{PassThrough: true}
	}
	c.flushPendingCorrectionLocked()
	last := &c.words[len(c.words)-1]
	last.Finished = true
	edit := c.redecodeLocked(true, true)
	line := strings.TrimSpace(string(c.shown))
	if line != "" {
		c.prevLine = line
		go c.dec.LearnLine(line)
	}

	c.words = nil
	c.shown = nil
	c.clearCyclesLocked()
	c.lastCands = nil
	c.lastDecided = nil
	edit.PassThrough = true
	return edit
}

// OnBackspace deletes the last character from the composing buffer, or passes through if empty.
func (c *Composer) OnBackspace() Edit {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.clearCyclesLocked()

	if len(c.words) == 0 {
		return Edit{PassThrough: true}
	}

	last := &c.words[len(c.words)-1]
	if last.Suffix != "" {
		rs := []rune(last.Suffix)
		last.Suffix = string(rs[:len(rs)-1])
		if last.Suffix == "" {
			last.Finished = false
		}
		if len(c.shown) > 0 {
			c.shown = c.shown[:len(c.shown)-1]
		}
		return Edit{Backspaces: 1, Shown: string(c.shown), Candidates: c.lastCands}
	}

	if last.ExactText != "" && last.Sig == "" {
		c.words = c.words[:len(c.words)-1]
		return c.redecodeLocked(false, false)
	}

	if len(last.Sig) > 0 {
		newLen := len(last.Sig) - 1
		last.Sig = last.Sig[:newLen]
		delete(last.Pinned, newLen)
		last.ExactText = ""
		if newLen == 0 {
			c.words = c.words[:len(c.words)-1]
		}
		return c.redecodeLocked(false, false)
	}

	c.words = c.words[:len(c.words)-1]
	return c.redecodeLocked(false, false)
}

// CycleLastWord cycles the alternative reading of the last typed word (Left Shift -> Right Shift).
func (c *Composer) CycleLastWord() Edit {
	c.mu.Lock()
	defer c.mu.Unlock()

	if len(c.words) == 0 {
		return Edit{}
	}
	idx := len(c.words) - 1
	for idx >= 0 && c.words[idx].Sig == "" {
		idx--
	}
	if idx < 0 {
		return Edit{}
	}

	if len(c.wordAlts) == 0 {
		ctxWords := make([]decoder.WordInput, len(c.words))
		copy(ctxWords, c.words)
		for i := range ctxWords {
			if i < len(c.lastDecided) {
				ctxWords[i].ExactText = c.lastDecided[i]
			}
		}
		c.wordAlts = c.dec.WordAlternatives(ctxWords, idx, 10)
		c.wordAltIdx = 0
		if idx < len(c.lastDecided) {
			cur := c.lastDecided[idx]
			for i, a := range c.wordAlts {
				if a == cur {
					c.wordAltIdx = i
					break
				}
			}
		}
	}
	if len(c.wordAlts) <= 1 {
		return Edit{Candidates: c.wordAlts, Shown: string(c.shown)}
	}
	c.wordAltIdx = (c.wordAltIdx + 1) % len(c.wordAlts)
	c.words[idx].ExactText = c.wordAlts[c.wordAltIdx]
	c.pendingCorr = true
	c.pendingIdx = idx
	c.lineAlts = nil
	c.lineAltIdx = 0

	edit := c.redecodeLocked(false, false)
	edit.Candidates = append([]string(nil), c.wordAlts...)
	return edit
}

// CycleLine cycles the alternative reading of the entire line (Right Shift -> Left Shift).
func (c *Composer) CycleLine() Edit {
	c.mu.Lock()
	defer c.mu.Unlock()

	if len(c.words) == 0 {
		return Edit{}
	}
	if len(c.lineAlts) == 0 {
		unlocked := make([]decoder.WordInput, len(c.words))
		copy(unlocked, c.words)
		for i := range unlocked {
			if unlocked[i].Sig != "" {
				unlocked[i].ExactText = ""
			}
			unlocked[i].Finished = true
		}
		c.lineAlts = c.dec.DecodeLineFinal(unlocked, 8, false)
		c.lineAltIdx = 0
	}
	if len(c.lineAlts) <= 1 {
		return Edit{Shown: string(c.shown)}
	}
	c.lineAltIdx = (c.lineAltIdx + 1) % len(c.lineAlts)
	hyp := c.lineAlts[c.lineAltIdx]
	for i := range c.words {
		if i < len(hyp.Words) && c.words[i].Sig != "" {
			c.words[i].ExactText = hyp.Words[i]
		}
	}
	c.wordAlts = nil
	c.wordAltIdx = 0
	return c.redecodeLocked(false, false)
}

func (c *Composer) appendLetterLocked(homeKey byte, exactRune rune, pin bool) Edit {
	if len(c.words) == 0 || c.words[len(c.words)-1].Finished {
		c.words = append(c.words, decoder.WordInput{
			Pinned: make(map[int]rune),
		})
	}
	last := &c.words[len(c.words)-1]
	if last.Pinned == nil {
		last.Pinned = make(map[int]rune)
	}
	pos := len(last.Sig)
	last.Sig += string(homeKey)
	if pin {
		last.Pinned[pos] = exactRune
	}
	last.ExactText = ""
	return c.redecodeLocked(false, false)
}

func (c *Composer) appendSeparatorLocked(sep string) Edit {
	if len(c.words) == 0 {
		return Edit{Insert: sep}
	}
	last := &c.words[len(c.words)-1]
	last.Finished = true
	last.Suffix += sep
	isEOS := strings.ContainsAny(sep, ".؟!؛\n")
	return c.redecodeLocked(true, isEOS)
}

func (c *Composer) flushPendingCorrectionLocked() {
	if !c.pendingCorr {
		return
	}
	idx := c.pendingIdx
	c.pendingCorr = false
	if idx < 0 || idx >= len(c.words) {
		return
	}
	right := c.words[idx].ExactText
	if right == "" {
		return
	}
	p2, p1, nxt := "", "", ""
	if idx >= 1 && idx-1 < len(c.lastDecided) {
		p1 = c.lastDecided[idx-1]
	}
	if idx >= 2 && idx-2 < len(c.lastDecided) {
		p2 = c.lastDecided[idx-2]
	}
	if idx+1 < len(c.lastDecided) {
		nxt = c.lastDecided[idx+1]
	}
	go c.dec.LearnCorrection(p2, p1, right, nxt)
}

func (c *Composer) clearCyclesLocked() {
	c.flushPendingCorrectionLocked()
	c.wordAlts = nil
	c.wordAltIdx = 0
	c.lineAlts = nil
	c.lineAltIdx = 0
}

func (c *Composer) redecodeLocked(allowLLM bool, isEnd bool) Edit {
	if len(c.words) == 0 {
		bs := len(c.shown)
		c.shown = nil
		c.lastCands = nil
		c.lastDecided = nil
		return Edit{Backspaces: bs}
	}

	cfg := c.dec.Config()
	shortlist := cfg.LLM.Shortlist
	if shortlist < 8 {
		shortlist = 8
	}
	hyps := c.dec.DecodeLineFinal(c.words, shortlist, isEnd)
	if len(hyps) == 0 {
		return Edit{}
	}

	bestIdx := 0
	if allowLLM && c.reranker != nil && len(hyps) > 1 && cfg.LLM.Enabled {
		cs := make([]llm.CandidateScore, len(hyps))
		for i, h := range hyps {
			cs[i] = llm.CandidateScore{
				Text:    strings.Join(h.Words, " "),
				LMScore: h.LMScore,
				ChScore: h.ChScore,
				Score:   h.Score,
			}
		}
		bestIdx = c.reranker.ScoreAndPick(context.Background(), cfg.LLM, cfg.LMWeight, c.prevLine, cs)
		if bestIdx < 0 || bestIdx >= len(hyps) {
			bestIdx = 0
		}
	}

	best := hyps[bestIdx]
	c.lastDecided = append([]string(nil), best.Words...)

	var sb strings.Builder
	for i, w := range c.words {
		if i < len(best.Words) {
			sb.WriteString(best.Words[i])
		}
		sb.WriteString(w.Suffix)
	}
	target := []rune(sb.String())

	common := 0
	for common < len(c.shown) && common < len(target) && c.shown[common] == target[common] {
		common++
	}
	bs := len(c.shown) - common
	ins := string(target[common:])
	c.shown = target

	lastIdx := len(c.words) - 1
	rawCands := c.dec.CandidatesForWord(c.words[lastIdx], 5)
	cands := make([]string, 0, len(rawCands))
	for _, rc := range rawCands {
		cands = append(cands, rc.Word)
	}
	c.lastCands = cands

	return Edit{
		Backspaces: bs,
		Insert:     ins,
		Candidates: cands,
		Shown:      string(target),
	}
}

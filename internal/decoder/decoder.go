package decoder

import (
	"math"
	"os"
	"sort"
	"strings"
	"sync"

	"github.com/naimer-fa/naimer-fa/internal/config"
	"github.com/naimer-fa/naimer-fa/internal/data"
	"github.com/naimer-fa/naimer-fa/internal/keymap"
)

// Candidate is a single decoded Persian word (or multi-word split) with its score.
type Candidate struct {
	Word      string
	WordID    uint32   // ID in LangModel, or data.UnknownID for learned/morph/split
	LMScore   float64  // unigram/prior score component
	ChScore   float64  // channel log P(keys|word) + orthography bonuses
	Score     float64  // combined local score for ranking
	Slip      bool
	Split     bool
	SplitWords []string
	SplitIDs   []uint32
}

// WordInput describes one typed word in the current composing line.
type WordInput struct {
	Sig       string       // sequence of home-row keys (e.g. "sghl" for سلام)
	Pinned    map[int]rune // character indices (excluding ZWNJ) locked to exact runes
	ExactText string       // if non-empty, word is already locked
	Finished  bool         // true once followed by space/Enter/punctuation
	Suffix    string       // trailing punctuation/separator (e.g. " ", "،", ".")
}

// LineCandidate is a decoded sequence of words for the whole line.
type LineCandidate struct {
	Words   []string
	LMScore float64 // bidirectional statistical log P(text)
	ChScore float64 // sum of channel log P(keys|text) + orthography bonuses
	Score   float64 // LMWeight*LMScore + style + ChScore
}

type dictWord struct {
	word    string
	runes   []rune // runes excluding ZWNJ for fast pinned-char checks
	id      uint32 // LangModel vocab ID (or data.UnknownID)
	uniLP   float32
	hasZWNJ bool
}

type trieNode struct {
	children map[byte]*trieNode
	top      []int // indices into Decoder.words, sorted by descending uniLP
}

// Decoder implements NMLM v2:
//   - 110k Persian vocab + MKN Forward Trigram
//   - Backward Bigram P(w_t | w_{t+1}) rescoring (ideal for verb-final Persian)
//   - Skip-Bigram P(w_t | w_{t-2}, *) long-range scoring
//   - Colloquial vs Formal register/style consistency
//   - Calibrated slip model, multi-word space splitting, morphology & personal learning
type Decoder struct {
	mu      sync.RWMutex
	cfg     config.Config
	layout  *keymap.Layout
	lm      *data.LangModel
	words   []dictWord
	wordIdx map[string]int
	exact   map[string][]int // key signature -> sorted indices into words
	root    *trieNode
	learned *LearnedData
}

const (
	// Slip penalties when an exact vocab word ALREADY exists (conservative so valid words stay intact)
	penAdjExact   = -8.4
	penTransExact = -8.0
	penDblExact   = -9.2
	penExtExact   = -11.4

	// Slip penalties when NO exact match exists (permissive so real typos get fixed immediately)
	penAdjOOV   = -4.8
	penTransOOV = -4.6
	penDblOOV   = -4.2
	penExtOOV   = -5.8
	penMisOOV   = -6.4

	penSplit    = -4.8
	penSplitOOV = -2.2
	penMorph    = -3.8
	penPrefix   = -0.45
	zwnjBonus   = 0.85
	oovPenalty  = -19.5
	maxTrieTop  = 10
)

var morphPrefixes = []string{"می\u200c", "نمی\u200c", "بی\u200c"}
var morphSuffixes = []string{
	"هایی", "هایم", "هایت", "هایش", "های", "ها",
	"ترین", "تر",
	"مان", "تان", "شان",
	"ام", "ات", "اش", "یم", "ید", "ند",
}

// New creates and indexes a new Persian NMLM v2 decoder.
func New(cfg config.Config) (*Decoder, error) {
	lm, err := data.LoadLM()
	if err != nil {
		return nil, err
	}
	d := &Decoder{
		cfg:     cfg,
		layout:  keymap.Get(cfg.Layout),
		lm:      lm,
		words:   make([]dictWord, 0, len(lm.Vocab)+256),
		wordIdx: make(map[string]int, len(lm.Vocab)+256),
		learned: loadLearned(),
	}

	for i := 2; i < len(lm.Vocab); i++ {
		d.addWordLocked(lm.Vocab[i], uint32(i), lm.UniLP[i])
	}
	for w, c := range d.learned.Words {
		if c <= 0 {
			continue
		}
		lp := float32(math.Min(-5.2, -10.8+math.Log1p(float64(c))*1.15))
		if idx, ok := d.wordIdx[w]; ok {
			if lp > d.words[idx].uniLP {
				d.words[idx].uniLP = lp
			} else {
				d.words[idx].uniLP += float32(math.Min(1.6, math.Log1p(float64(c))*0.45))
			}
		} else {
			d.addWordLocked(w, data.UnknownID, lp)
		}
	}

	d.rebuildIndexLocked()
	return d, nil
}

// Stats returns (vocab, fwdBi, fwdTri, fwd4g, bwdBi, bwdTri, skipBi).
func (d *Decoder) Stats() (int, int, int, int, int, int, int) {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return len(d.lm.Vocab), len(d.lm.BiW2), len(d.lm.TriW3), len(d.lm.FG4W4), len(d.lm.BBiW), len(d.lm.BTriW), len(d.lm.SkipW)
}

func (d *Decoder) addWordLocked(w string, id uint32, uniLP float32) int {
	nw := keymap.NormalizeWord(w)
	if nw == "" {
		return -1
	}
	if idx, ok := d.wordIdx[nw]; ok {
		if uniLP > d.words[idx].uniLP {
			d.words[idx].uniLP = uniLP
		}
		return idx
	}
	rs := make([]rune, 0, len(nw)/2)
	hasZWNJ := false
	for _, r := range nw {
		if r == keymap.ZWNJ {
			hasZWNJ = true
			continue
		}
		rs = append(rs, r)
	}
	if len(rs) == 0 {
		return -1
	}
	idx := len(d.words)
	d.words = append(d.words, dictWord{
		word:    nw,
		runes:   rs,
		id:      id,
		uniLP:   uniLP,
		hasZWNJ: hasZWNJ,
	})
	d.wordIdx[nw] = idx
	return idx
}

func (d *Decoder) rebuildIndexLocked() {
	d.exact = make(map[string][]int, len(d.words)/2)
	d.root = &trieNode{}

	order := make([]int, len(d.words))
	for i := range d.words {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		return d.words[order[i]].uniLP > d.words[order[j]].uniLP
	})

	for _, idx := range order {
		sig, ok := d.layout.Encode(d.words[idx].word)
		if !ok {
			continue
		}
		d.exact[sig] = append(d.exact[sig], idx)

		node := d.root
		for i := 0; i < len(sig); i++ {
			k := sig[i]
			if node.children == nil {
				node.children = make(map[byte]*trieNode, 4)
			}
			nxt := node.children[k]
			if nxt == nil {
				nxt = &trieNode{}
				node.children[k] = nxt
			}
			if len(nxt.top) < maxTrieTop {
				nxt.top = append(nxt.top, idx)
			}
			node = nxt
		}
	}
}

// Layout returns the active Persian keymap layout.
func (d *Decoder) Layout() *keymap.Layout {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.layout
}

// Config returns the active configuration snapshot.
func (d *Decoder) Config() config.Config {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.cfg
}

// UpdateConfig applies new settings, rebuilding the index if the layout changed.
func (d *Decoder) UpdateConfig(cfg config.Config) {
	d.mu.Lock()
	defer d.mu.Unlock()
	layoutChanged := cfg.Layout != d.cfg.Layout
	d.cfg = cfg
	if layoutChanged {
		d.layout = keymap.Get(cfg.Layout)
		d.rebuildIndexLocked()
	}
}

func (d *Decoder) wordIDLocked(w string) uint32 {
	if id, ok := d.lm.WordID[w]; ok {
		return id
	}
	return data.UnknownID
}

func (d *Decoder) learnedBonusLocked(w1, w2, w3 string) float64 {
	var b float64
	if lc := d.learned.Words[w3]; lc > 0 {
		b += math.Min(1.5, math.Log1p(float64(lc))*0.42)
	}
	if w2 != "" {
		if m := d.learned.Bigrams[w2]; m != nil {
			if c := m[w3]; c > 0 {
				b += math.Min(2.4, math.Log1p(float64(c))*0.85)
			}
		}
	}
	if w1 != "" && w2 != "" {
		key := w1 + "\t" + w2
		if m := d.learned.Trigrams[key]; m != nil {
			if c := m[w3]; c > 0 {
				b += math.Min(3.2, math.Log1p(float64(c))*1.1)
			}
		}
	}
	return b
}

func (d *Decoder) lmStepLocked(prev2ID, prev1ID uint32, prev2Str, prev1Str string, cand Candidate) float64 {
	if cand.WordID == data.UnknownID {
		return cand.LMScore + d.learnedBonusLocked(prev2Str, prev1Str, cand.Word)
	}
	lp := d.lm.ScoreTrigram(prev2ID, prev1ID, cand.WordID)
	return lp + d.learnedBonusLocked(prev2Str, prev1Str, cand.Word)
}

func logSumExp(a, b float64) float64 {
	if a < b {
		a, b = b, a
	}
	return a + math.Log1p(math.Exp(b-a))
}

func (d *Decoder) zwnjBonusLocked(dw dictWord) float64 {
	if d.cfg.AutoZWNJ && dw.hasZWNJ && dw.uniLP > -12.8 {
		return zwnjBonus * 0.25
	}
	return 0
}

func matchesPinned(runes []rune, pinned map[int]rune) bool {
	if len(pinned) == 0 {
		return true
	}
	for i, want := range pinned {
		if i < 0 || i >= len(runes) {
			return false
		}
		if keymap.NormalizeRune(runes[i]) != keymap.NormalizeRune(want) {
			return false
		}
	}
	return true
}

// CandidatesForWord returns ranked Persian word candidates for a single WordInput.
func (d *Decoder) CandidatesForWord(wi WordInput, limit int) []Candidate {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.candidatesLocked(wi, limit)
}

func (d *Decoder) candidatesLocked(wi WordInput, limit int) []Candidate {
	if limit <= 0 {
		limit = d.cfg.MaxCandidates
	}
	if wi.ExactText != "" {
		id := d.wordIDLocked(wi.ExactText)
		lp := 0.0
		if id != data.UnknownID {
			lp = float64(d.lm.UniLP[id])
		}
		return []Candidate{{Word: wi.ExactText, WordID: id, LMScore: lp, ChScore: 0, Score: lp}}
	}
	sig := wi.Sig
	if sig == "" {
		return nil
	}

	seen := make(map[string]int, limit*2)
	cands := make([]Candidate, 0, limit*2)
	add := func(c Candidate) {
		if pos, ok := seen[c.Word]; ok {
			if c.Score > cands[pos].Score {
				cands[pos] = c
			}
			return
		}
		seen[c.Word] = len(cands)
		cands = append(cands, c)
	}

	// 1. Exact key-for-key matches.
	// Merge ZWNJ/non-ZWNJ variants while ALWAYS preserving the highest-frequency WordID for n-gram lookup.
	exactBest := make(map[string]int, limit*2)
	bestExactLP := -99.0
	for _, idx := range d.exact[sig] {
		dw := d.words[idx]
		if !matchesPinned(dw.runes, wi.Pinned) {
			continue
		}
		lp := float64(dw.uniLP)
		if lp > bestExactLP {
			bestExactLP = lp
		}
		if d.cfg.AutoZWNJ {
			nz := string(dw.runes)
			if pos, dup := exactBest[nz]; dup {
				prev := &cands[pos]
				if dw.hasZWNJ && lp >= prev.LMScore-3.2 && dw.uniLP > -12.8 {
					prev.Word = dw.word
					prev.ChScore = zwnjBonus * 0.25
				}
				prev.LMScore = logSumExp(prev.LMScore, lp)
				prev.Score = d.cfg.LMWeight*prev.LMScore + prev.ChScore
				continue
			}
			exactBest[nz] = len(cands)
		}
		ch := d.zwnjBonusLocked(dw)
		add(Candidate{
			Word:    dw.word,
			WordID:  dw.id,
			LMScore: lp,
			ChScore: ch,
			Score:   d.cfg.LMWeight*lp + ch,
		})
		if len(cands) >= limit*2 {
			break
		}
	}
	hasExact := len(cands) > 0

	// 2. Prefix completion while still typing so live input reads smoothly.
	if !wi.Finished && len(cands) < 4 {
		node := d.root
		for i := 0; i < len(sig) && node != nil; i++ {
			node = node.children[sig[i]]
		}
		if node != nil {
			for _, idx := range node.top {
				dw := d.words[idx]
				if len(dw.runes) < len(sig) || !matchesPinned(dw.runes[:len(sig)], wi.Pinned) {
					continue
				}
				prefixStr := string(dw.runes[:len(sig)])
				lp := float64(dw.uniLP)
				ch := penPrefix - 0.08*float64(len(dw.runes)-len(sig))
				add(Candidate{
					Word:    prefixStr,
					WordID:  data.UnknownID,
					LMScore: lp,
					ChScore: ch,
					Score:   d.cfg.LMWeight*lp + ch,
				})
			}
		}
	}

	// 3. Morphological affix recovery ONLY when no exact dictionary word exists
	// (prevents inventing nonsense like "می‌آکمز" or "نمیخوا‌ها" over real attested words).
	if len(wi.Pinned) == 0 && len(sig) >= 4 && !hasExact {
		d.addMorphCandidatesLocked(sig, add)
	}

	// 4. Missing-space word splitting (2-way, and greedy multi-way for long OOV compounds).
	if d.cfg.EnableSplit && wi.Finished && len(wi.Pinned) == 0 && len(sig) >= 3 {
		if !hasExact || bestExactLP < -9.8 {
			d.addSplitCandidatesLocked(sig, !hasExact, add)
		}
	}

	// 5. Calibrated typing-slip tolerance.
	if d.cfg.EnableSlips && len(sig) >= 2 && len(sig) <= 24 && len(wi.Pinned) == 0 {
		if wi.Finished || !hasExact {
			d.addSlipCandidatesLocked(sig, hasExact, bestExactLP, add)
		}
	}

	// 6. Fallback to primary home-row letters if nothing matched.
	if len(cands) == 0 {
		fb := d.layout.FallbackText(sig, wi.Pinned)
		add(Candidate{
			Word:    fb,
			WordID:  data.UnknownID,
			LMScore: -20.0,
			ChScore: -10.0,
			Score:   -30.0,
		})
	}

	sort.Slice(cands, func(i, j int) bool {
		if cands[i].Score == cands[j].Score {
			return cands[i].Word < cands[j].Word
		}
		return cands[i].Score > cands[j].Score
	})
	if len(cands) > limit {
		cands = cands[:limit]
	}
	return cands
}

func (d *Decoder) addMorphCandidatesLocked(sig string, add func(Candidate)) {
	for _, pref := range morphPrefixes {
		psig, ok := d.layout.Encode(pref)
		if !ok || !strings.HasPrefix(sig, psig) || len(sig)-len(psig) < 2 {
			continue
		}
		rest := sig[len(psig):]
		for i, idx := range d.exact[rest] {
			if i >= 2 {
				break
			}
			dw := d.words[idx]
			word := pref + dw.word
			lp := float64(dw.uniLP) - 1.2
			ch := penMorph + zwnjBonus*0.25
			add(Candidate{Word: word, WordID: data.UnknownID, LMScore: lp, ChScore: ch, Score: d.cfg.LMWeight*lp + ch})
		}
	}
	for _, suf := range morphSuffixes {
		ssig, ok := d.layout.Encode(suf)
		if !ok || !strings.HasSuffix(sig, ssig) || len(sig)-len(ssig) < 2 {
			continue
		}
		stem := sig[:len(sig)-len(ssig)]
		for i, idx := range d.exact[stem] {
			if i >= 2 {
				break
			}
			dw := d.words[idx]
			sep := ""
			if (suf == "ها" || suf == "های" || suf == "هایی" || suf == "هایم" || suf == "هایت" || suf == "هایش" || suf == "تر" || suf == "ترین") && d.cfg.AutoZWNJ {
				sep = string(keymap.ZWNJ)
			}
			word := dw.word + sep + suf
			lp := float64(dw.uniLP) - 1.0
			ch := penMorph
			if sep != "" {
				ch += zwnjBonus * 0.25
			}
			add(Candidate{Word: word, WordID: data.UnknownID, LMScore: lp, ChScore: ch, Score: d.cfg.LMWeight*lp + ch})
		}
	}
}

func (d *Decoder) addSplitCandidatesLocked(sig string, isOOV bool, add func(Candidate)) {
	n := len(sig)
	spen := penSplit
	if isOOV {
		spen = penSplitOOV
	}
	// 2-way splits for normal-length strings
	if n <= 18 {
		for k := 1; k < n; k++ {
			left, right := sig[:k], sig[k:]
			ls, rs := d.exact[left], d.exact[right]
			if len(ls) == 0 || len(rs) == 0 {
				continue
			}
			maxL := min(2, len(ls))
			maxR := min(2, len(rs))
			for i := 0; i < maxL; i++ {
				dw1 := d.words[ls[i]]
				if dw1.uniLP < -10.8 {
					continue
				}
				for j := 0; j < maxR; j++ {
					dw2 := d.words[rs[j]]
					if dw2.uniLP < -10.8 {
						continue
					}
					lp := float64(dw1.uniLP)
					if dw1.id != data.UnknownID && dw2.id != data.UnknownID {
						lp += d.lm.ScoreBigram(dw1.id, dw2.id)
					} else {
						lp += float64(dw2.uniLP)
					}
					ch := spen + d.zwnjBonusLocked(dw1) + d.zwnjBonusLocked(dw2)
					add(Candidate{
						Word:       dw1.word + " " + dw2.word,
						WordID:     data.UnknownID,
						LMScore:    lp,
						ChScore:    ch,
						Score:      d.cfg.LMWeight*lp + ch,
						Split:      true,
						SplitWords: []string{dw1.word, dw2.word},
						SplitIDs:   []uint32{dw1.id, dw2.id},
					})
				}
			}
		}
	}

	// DP multi-word segmentation for long OOV run-together strings (e.g. استفادهکنیداونوقت)
	if isOOV && n >= 6 && n <= 36 {
		dp := make([]float64, n+1)
		prev := make([]int, n+1)
		pick := make([]dictWord, n+1)
		for i := 1; i <= n; i++ {
			dp[i] = math.Inf(-1)
			prev[i] = -1
		}
		for i := 0; i < n; i++ {
			if math.IsInf(dp[i], -1) {
				continue
			}
			maxJ := min(n, i+12)
			for j := i + 2; j <= maxJ; j++ {
				if i == 0 && j == n {
					continue
				}
				list := d.exact[sig[i:j]]
				if len(list) == 0 {
					continue
				}
				dw := d.words[list[0]]
				if dw.uniLP < -11.5 {
					continue
				}
				sc := dp[i] + float64(dw.uniLP) - 1.2
				if i > 0 && prev[i] >= 0 && pick[i].id != data.UnknownID && dw.id != data.UnknownID {
					sc = dp[i] + d.lm.ScoreBigram(pick[i].id, dw.id) - 1.2
				}
				if sc > dp[j] {
					dp[j] = sc
					prev[j] = i
					pick[j] = dw
				}
			}
		}
		if prev[n] >= 0 && prev[n] > 0 {
			var revW []string
			var revID []uint32
			for p := n; p > 0; p = prev[p] {
				revW = append(revW, pick[p].word)
				revID = append(revID, pick[p].id)
			}
			if len(revW) >= 2 && len(revW) <= 6 {
				ws := make([]string, len(revW))
				ids := make([]uint32, len(revID))
				for i := range revW {
					ws[i] = revW[len(revW)-1-i]
					ids[i] = revID[len(revID)-1-i]
				}
				add(Candidate{
					Word:       strings.Join(ws, " "),
					WordID:     data.UnknownID,
					LMScore:    dp[n],
					ChScore:    penSplitOOV,
					Score:      d.cfg.LMWeight*dp[n] + penSplitOOV,
					Split:      true,
					SplitWords: ws,
					SplitIDs:   ids,
				})
			}
		}
	}
}

func (d *Decoder) addSlipCandidatesLocked(sig string, hasExact bool, bestExactLP float64, add func(Candidate)) {
	n := len(sig)
	buf := []byte(sig)

	adjPen, trPen, dblPen, extPen, misPen := penAdjOOV, penTransOOV, penDblOOV, penExtOOV, penMisOOV
	allowLenChange := true
	if hasExact {
		adjPen, trPen, dblPen, extPen = penAdjExact, penTransExact, penDblExact, penExtExact
		// Only allow deletions/insertions over an existing word if the existing word is itself very rare.
		allowLenChange = bestExactLP < -11.6
	}

	trySig := func(s string, pen float64) {
		list := d.exact[s]
		if len(list) == 0 {
			return
		}
		lim := min(3, len(list))
		for i := 0; i < lim; i++ {
			dw := d.words[list[i]]
			lp := float64(dw.uniLP)
			ch := pen + d.zwnjBonusLocked(dw)
			add(Candidate{
				Word:    dw.word,
				WordID:  dw.id,
				LMScore: lp,
				ChScore: ch,
				Score:   d.cfg.LMWeight*lp + ch,
				Slip:    true,
			})
		}
	}

	// Adjacent-key substitution
	for i := 0; i < n; i++ {
		orig := buf[i]
		for _, nb := range d.layout.Neighbors[orig] {
			buf[i] = nb
			trySig(string(buf), adjPen)
		}
		buf[i] = orig
	}

	// Adjacent transposition
	for i := 0; i+1 < n; i++ {
		if buf[i] == buf[i+1] {
			continue
		}
		buf[i], buf[i+1] = buf[i+1], buf[i]
		trySig(string(buf), trPen)
		buf[i], buf[i+1] = buf[i+1], buf[i]
	}

	if allowLenChange {
		// Extra key (deletion from typed)
		if n >= 3 {
			for i := 0; i < n; i++ {
				pen := extPen
				if (i > 0 && sig[i] == sig[i-1]) || (i+1 < n && sig[i] == sig[i+1]) {
					pen = dblPen
				}
				trySig(sig[:i]+sig[i+1:], pen)
			}
		}

		// Missing key (insertion into typed) - only when no exact match exists
		if !hasExact && n >= 3 && n <= 12 {
			home := d.layout.HomeKeys
			for i := 0; i <= n; i++ {
				for j := 0; j < len(home); j++ {
					trySig(sig[:i]+string(home[j])+sig[i:], misPen)
				}
			}
		}
	}
}

// DecodeLine runs forward trigram beam search followed by bidirectional + skip + style rescoring.
func (d *Decoder) DecodeLine(words []WordInput, limit int) []LineCandidate {
	return d.DecodeLineFinal(words, limit, false)
}

// DecodeLineFinal runs two-phase NMLM v2 decoding:
//   Phase 1: Forward MKN trigram + light skip-bigram beam search (with (p2,p1) recombination).
//   Phase 2: Bidirectional rescoring adding Backward Bigram P(w_t|w_{t+1}), Skip-Bigram P(w_t|w_{t-2}),
//            EOS probability, and colloquial/formal style consistency.
func (d *Decoder) DecodeLineFinal(words []WordInput, limit int, isEnd bool) []LineCandidate {
	d.mu.RLock()
	defer d.mu.RUnlock()

	if len(words) == 0 {
		return nil
	}
	beamW := d.cfg.BeamWidth
	if limit > beamW {
		beamW = limit
	}
	if limit <= 0 {
		limit = 8
	}
	lam := d.cfg.LMWeight
	wFwd := d.cfg.FwdWeight
	wBwd := d.cfg.BwdWeight
	wSkip := d.cfg.SkipWeight
	wEOS := d.cfg.EOSWeight

	type histKey struct {
		p2, p1 uint32
	}
	type state struct {
		seq     []string
		ids     []uint32 // flat token IDs for Phase 2 bidirectional rescoring
		p2, p1  uint32
		s2, s1  string
		fwdLM   float64
		skipLM  float64
		chScore float64
		total   float64
	}

	beam := []state{{
		seq: make([]string, 0, len(words)),
		ids: make([]uint32, 0, len(words)+2),
		p2:  data.BOSID,
		p1:  data.BOSID,
	}}

	for wiIdx, wi := range words {
		cands := d.candidatesLocked(wi, d.cfg.MaxCandidates)
		if len(cands) == 0 {
			cands = []Candidate{{Word: "", WordID: data.UnknownID}}
		}
		lastStep := wiIdx == len(words)-1
		next := make([]state, 0, len(beam)*len(cands))
		for _, st := range beam {
			for _, c := range cands {
				ns := make([]string, len(st.seq)+1)
				copy(ns, st.seq)
				ns[len(st.seq)] = c.Word

				var stepFwd, stepSkip float64
				p2, p1 := st.p2, st.p1
				s2, s1 := st.s2, st.s1
				var nids []uint32

				if c.Split && len(c.SplitWords) > 0 {
					nids = make([]uint32, len(st.ids)+len(c.SplitIDs))
					copy(nids, st.ids)
					for si, w := range c.SplitWords {
						id := c.SplitIDs[si]
						nids[len(st.ids)+si] = id
						if id != data.UnknownID {
							stepFwd += d.lm.ScoreTrigram(p2, p1, id)
							if p2 != data.BOSID && p2 != data.UnknownID {
								stepSkip += d.lm.ScoreSkipBigram(p2, id)
							}
						} else {
							stepFwd += oovPenalty
						}
						stepFwd += d.learnedBonusLocked(s2, s1, w)
						p2, p1 = p1, id
						s2, s1 = s1, w
					}
				} else {
					nids = make([]uint32, len(st.ids)+1)
					copy(nids, st.ids)
					nids[len(st.ids)] = c.WordID
					stepFwd = d.lmStepLocked(p2, p1, s2, s1, c)
					if c.WordID != data.UnknownID && p2 != data.BOSID && p2 != data.UnknownID {
						stepSkip = d.lm.ScoreSkipBigram(p2, c.WordID)
					}
					p2, p1 = p1, c.WordID
					s2, s1 = s1, c.Word
				}

				if lastStep && isEnd && p1 != data.UnknownID {
					stepFwd += wEOS * d.lm.ScoreTrigram(p2, p1, data.EOSID)
				}

				nfwd := st.fwdLM + stepFwd
				nskip := st.skipLM + stepSkip
				nch := st.chScore + c.ChScore
				beamScore := lam*(nfwd+wSkip*nskip) + nch
				next = append(next, state{
					seq:     ns,
					ids:     nids,
					p2:      p2,
					p1:      p1,
					s2:      s2,
					s1:      s1,
					fwdLM:   nfwd,
					skipLM:  nskip,
					chScore: nch,
					total:   beamScore,
				})
			}
		}

		sort.Slice(next, func(i, j int) bool {
			return next[i].total > next[j].total
		})

		if !lastStep {
			kept := make([]state, 0, beamW)
			seen := make(map[histKey]struct{}, beamW)
			for _, st := range next {
				if st.p2 != data.UnknownID && st.p1 != data.UnknownID {
					hk := histKey{st.p2, st.p1}
					if _, dup := seen[hk]; dup {
						continue
					}
					seen[hk] = struct{}{}
				}
				kept = append(kept, st)
				if len(kept) >= beamW {
					break
				}
			}
			beam = kept
		} else {
			if len(next) > beamW {
				next = next[:beamW]
			}
			beam = next
		}
	}

	// Phase 2: Exact Bidirectional 4-gram Rescoring:
	//   - Forward MKN 4-gram P(w_t | w_{t-3}, w_{t-2}, w_{t-1}) (falls back to 3-gram -> 2-gram -> 1-gram)
	//   - Backward MKN Trigram P(w_t | w_{t+2}, w_{t+1}) (falls back to 2-gram -> 1-gram)
	//   - Skip-Bigram P(w_t | w_{t-2}, *)
	out := make([]LineCandidate, len(beam))
	for i, st := range beam {
		fwd4LM := st.fwdLM
		if len(st.ids) >= 2 {
			fwd4LM = 0.0
			p3, p2, p1 := data.BOSID, data.BOSID, data.BOSID
			for j := 0; j < len(st.ids); j++ {
				curID := st.ids[j]
				if curID == data.UnknownID {
					fwd4LM += oovPenalty
				} else {
					fwd4LM += d.lm.Score4Gram(p3, p2, p1, curID)
				}
				if j < len(st.seq) {
					s2, s1 := "", ""
					if j >= 2 {
						s2 = st.seq[j-2]
					}
					if j >= 1 {
						s1 = st.seq[j-1]
					}
					fwd4LM += d.learnedBonusLocked(s2, s1, st.seq[j])
				}
				p3, p2, p1 = p2, p1, curID
			}
			if isEnd && p1 != data.UnknownID {
				fwd4LM += wEOS * d.lm.Score4Gram(p3, p2, p1, data.EOSID)
			}
		}

		bwdLM := 0.0
		if wBwd > 0 && len(st.ids) > 0 {
			n := len(st.ids)
			for j := 0; j < n; j++ {
				curID := st.ids[j]
				if curID == data.UnknownID {
					bwdLM += oovPenalty
					continue
				}
				n1, n2 := data.UnknownID, data.UnknownID
				if j+1 < n {
					n1 = st.ids[j+1]
				} else if isEnd {
					n1 = data.EOSID
				}
				if j+2 < n {
					n2 = st.ids[j+2]
				} else if j+1 < n && isEnd {
					n2 = data.EOSID
				}
				bwdLM += d.lm.ScoreBackwardTrigram(n2, n1, curID)
			}
		}

		combinedLM := wFwd*fwd4LM + wBwd*bwdLM + wSkip*st.skipLM
		wSum := wFwd + wBwd + wSkip
		if wSum > 0 {
			combinedLM /= wSum
		}
		total := lam*combinedLM + st.chScore
		out[i] = LineCandidate{
			Words:   st.seq,
			LMScore: combinedLM,
			ChScore: st.chScore,
			Score:   total,
		}
	}

	sort.Slice(out, func(i, j int) bool {
		return out[i].Score > out[j].Score
	})
	if len(out) > limit {
		out = out[:limit]
	}
	return out
}

// LearnCorrection immediately boosts a user-corrected word in its exact context (Both-Shift pick)
// so Naimer FA never repeats the same mistake twice.
func (d *Decoder) LearnCorrection(prev2, prev1, right, next string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if !d.cfg.EnableLearn {
		return
	}
	w := keymap.NormalizeWord(strings.TrimSpace(right))
	if len([]rune(w)) < 2 {
		return
	}
	d.learned.Words[w] += 3
	if prev1 != "" {
		if d.learned.Bigrams[prev1] == nil {
			d.learned.Bigrams[prev1] = make(map[string]int)
		}
		d.learned.Bigrams[prev1][w] += 4
	}
	if prev2 != "" && prev1 != "" {
		tk := prev2 + "\t" + prev1
		if d.learned.Trigrams[tk] == nil {
			d.learned.Trigrams[tk] = make(map[string]int)
		}
		d.learned.Trigrams[tk][w] += 5
	}
	if next != "" {
		if d.learned.Bigrams[w] == nil {
			d.learned.Bigrams[w] = make(map[string]int)
		}
		d.learned.Bigrams[w][next] += 3
	}
	_ = d.learned.save()
}

// DecodeKeysSpaceSeparated is a convenience helper for CLI & benchmarks.
func (d *Decoder) DecodeKeysSpaceSeparated(line string) (string, []LineCandidate) {
	fields := strings.Fields(line)
	if len(fields) == 0 {
		return "", nil
	}
	wis := make([]WordInput, len(fields))
	for i, f := range fields {
		wis[i] = WordInput{Sig: f, Finished: true}
	}
	hyps := d.DecodeLineFinal(wis, 8, true)
	if len(hyps) == 0 {
		return "", nil
	}
	return strings.Join(hyps[0].Words, " "), hyps
}

// WordAlternatives returns ranked alternatives for words[idx] given surrounding bidirectional context.
func (d *Decoder) WordAlternatives(words []WordInput, idx int, limit int) []string {
	d.mu.RLock()
	defer d.mu.RUnlock()
	if idx < 0 || idx >= len(words) {
		return nil
	}
	if limit <= 0 {
		limit = 8
	}
	wi := words[idx]
	wi.ExactText = ""
	wi.Finished = true
	cands := d.candidatesLocked(wi, limit*2)

	prev2Str, prev1Str := "", ""
	prev2ID, prev1ID := data.BOSID, data.BOSID
	if idx >= 1 {
		prev1Str = words[idx-1].ExactText
		prev1ID = d.wordIDLocked(prev1Str)
	}
	if idx >= 2 {
		prev2Str = words[idx-2].ExactText
		prev2ID = d.wordIDLocked(prev2Str)
	}
	nextID := data.UnknownID
	nextStr := ""
	if idx+1 < len(words) && words[idx+1].ExactText != "" {
		nextStr = words[idx+1].ExactText
		nextID = d.wordIDLocked(nextStr)
	}

	lam := d.cfg.LMWeight
	for i := range cands {
		lmSc := d.lmStepLocked(prev2ID, prev1ID, prev2Str, prev1Str, cands[i])
		if nextID != data.UnknownID && cands[i].WordID != data.UnknownID {
			lmSc += d.lm.ScoreTrigram(prev1ID, cands[i].WordID, nextID)
			lmSc += 0.35 * d.lm.ScoreBackwardBigram(nextID, cands[i].WordID)
		} else if nextStr != "" {
			lmSc += d.learnedBonusLocked(prev1Str, cands[i].Word, nextStr)
		}
		cands[i].Score = lam*lmSc + cands[i].ChScore
	}
	sort.Slice(cands, func(i, j int) bool {
		return cands[i].Score > cands[j].Score
	})

	out := make([]string, 0, limit)
	for _, c := range cands {
		out = append(out, c.Word)
		if len(out) >= limit {
			break
		}
	}
	return out
}

// LearnLine records a finished Persian line into the local personal unigram/bigram/trigram model.
func (d *Decoder) LearnLine(line string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if !d.cfg.EnableLearn || !shouldRecordLine(line) {
		return
	}
	fields := strings.Fields(line)
	if len(fields) == 0 {
		return
	}
	prev2, prev1 := "", ""
	dirty := false
	for _, raw := range fields {
		w := strings.Trim(keymap.NormalizeWord(raw), ".,،؛:؟!()[]{}«»\"'/-")
		if len([]rune(w)) < 2 {
			prev2, prev1 = prev1, ""
			continue
		}
		if _, ok := d.layout.Encode(w); !ok {
			prev2, prev1 = prev1, ""
			continue
		}
		d.learned.Words[w]++
		lc := d.learned.Words[w]
		lp := float32(math.Min(-5.2, -10.8+math.Log1p(float64(lc))*1.15))
		if idx, exists := d.wordIdx[w]; exists {
			if lp > d.words[idx].uniLP {
				d.words[idx].uniLP = lp
			} else {
				d.words[idx].uniLP += 0.08
			}
		} else {
			newIdx := d.addWordLocked(w, d.wordIDLocked(w), lp)
			if newIdx >= 0 {
				if sig, ok := d.layout.Encode(w); ok {
					d.exact[sig] = append(d.exact[sig], newIdx)
				}
			}
		}
		if prev1 != "" {
			if d.learned.Bigrams[prev1] == nil {
				d.learned.Bigrams[prev1] = make(map[string]int)
			}
			d.learned.Bigrams[prev1][w]++
		}
		if prev2 != "" && prev1 != "" {
			tk := prev2 + "\t" + prev1
			if d.learned.Trigrams[tk] == nil {
				d.learned.Trigrams[tk] = make(map[string]int)
			}
			d.learned.Trigrams[tk][w]++
		}
		prev2, prev1 = prev1, w
		dirty = true
	}
	if dirty {
		_ = d.learned.save()
		appendTypedLog(line)
	}
}

// ClearLearned deletes all locally learned words, n-grams, and typed logs.
func (d *Decoder) ClearLearned() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.learned = newLearnedData()
	_ = os.Remove(learnedPath())
	_ = os.Remove(typedLogPath())
}

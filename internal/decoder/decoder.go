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

// Candidate is a single decoded Persian word (or split pair) with its score.
type Candidate struct {
	Word      string
	WordID    uint32  // ID in LangModel, or data.UnknownID for learned/morph/split words
	LMScore   float64 // unigram/prior score component
	ChScore   float64 // channel/slip/bonus score component (log P(keys|word))
	Score     float64 // combined local score for ranking
	Slip      bool
	Split     bool
	SplitPair [2]string
	SplitIDs  [2]uint32
}

// WordInput describes one typed word in the current composing line.
type WordInput struct {
	Sig       string       // sequence of home-row keys (e.g. "sghl" for سلام)
	Pinned    map[int]rune // character indices (excluding ZWNJ) locked to exact runes
	ExactText string       // if non-empty, word is already locked (e.g. user picked alt or exact)
	Finished  bool         // true once followed by space/Enter/punctuation
	Suffix    string       // trailing punctuation/separator (e.g. " ", "،", ".")
}

// LineCandidate is a decoded sequence of words for the whole line.
type LineCandidate struct {
	Words   []string
	LMScore float64 // sum of trigram log P(text)
	ChScore float64 // sum of channel log P(keys|text) + orthography bonuses
	Score   float64 // LMWeight*LMScore + ChScore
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
	top      []int // indices into Decoder.words, sorted by descending uniLP (max 8)
}

// Decoder converts Persian home-row key sequences into Persian text using an embedded
// 85k-vocab Kneser-Ney trigram language model, optional local neural LM, and personal learning.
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
	penAdjacent  = -7.2
	penTranspose = -7.0
	penDouble    = -6.2
	penExtra     = -8.8
	penMissing   = -9.2
	penSplit     = -5.4
	penMorph     = -2.4
	penPrefix    = -0.45
	zwnjBonus    = 0.85
	oovPenalty   = -13.5
	maxTrieTop   = 10
)

var morphPrefixes = []string{"می\u200c", "نمی\u200c", "بی\u200c"}
var morphSuffixes = []string{
	"هایی", "هایم", "هایت", "هایش", "های", "ها",
	"ترین", "تر",
	"مان", "تان", "شان",
	"ام", "ات", "اش", "یم", "ید", "ند",
}

// New creates and indexes a new Persian decoder using the embedded trigram language model.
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

	// Skip 0 (<s>) and 1 (</s>).
	for i := 2; i < len(lm.Vocab); i++ {
		d.addWordLocked(lm.Vocab[i], uint32(i), lm.UniLP[i])
	}
	// Overlay user's personal words.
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

// Stats returns (vocabSize, bigramCount, trigramCount) of the embedded language model.
func (d *Decoder) Stats() (int, int, int) {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return len(d.lm.Vocab), len(d.lm.BiW2), len(d.lm.TriW3)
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
	if d.cfg.AutoZWNJ && dw.hasZWNJ {
		return zwnjBonus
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
	// When AutoZWNJ is enabled, merge duplicate ZWNJ/non-ZWNJ spellings of the exact same word
	// so they don't waste beam slots, ALWAYS keeping the highest-frequency variant's WordID
	// for trigram scoring, and only preferring the ZWNJ display form when it is genuinely
	// attested (within 3.2 log-prob of the non-ZWNJ form — filtering glitches like "ک‌م"/"ام‌روز").
	exactBest := make(map[string]int, limit*2)
	for _, idx := range d.exact[sig] {
		dw := d.words[idx]
		if !matchesPinned(dw.runes, wi.Pinned) {
			continue
		}
		lp := float64(dw.uniLP)
		if d.cfg.AutoZWNJ {
			nz := string(dw.runes)
			if pos, dup := exactBest[nz]; dup {
				prev := &cands[pos]
				// Remember: d.exact[sig] is sorted descending by uniLP, so prev.LMScore >= lp.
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
		ch := 0.0
		if d.cfg.AutoZWNJ && dw.hasZWNJ && dw.uniLP > -12.8 {
			ch = zwnjBonus * 0.25
		}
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

	// 3. Morphological affix recovery when exact matches are missing or weak.
	if len(wi.Pinned) == 0 && len(sig) >= 4 && (len(cands) == 0 || cands[0].LMScore < -11.5) {
		d.addMorphCandidatesLocked(sig, add)
	}

	// 4. Missing-space word splitting (e.g. "اینکار" -> "این کار").
	if d.cfg.EnableSplit && wi.Finished && len(wi.Pinned) == 0 && len(sig) >= 3 && len(sig) <= 18 {
		if len(cands) == 0 || cands[0].LMScore < -9.2 {
			d.addSplitCandidatesLocked(sig, add)
		}
	}

	// 5. Typing-slip tolerance (1 edit distance).
	// Length-changing slips are expensive when exact matches already exist so valid words
	// (e.g. نظرم / نیستی / حمامم) are not overwritten by shorter frequent words.
	if d.cfg.EnableSlips && len(sig) >= 2 && len(sig) <= 24 && len(wi.Pinned) == 0 {
		hasExact := len(cands) > 0
		if wi.Finished || !hasExact {
			d.addSlipCandidatesLocked(sig, hasExact, add)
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
			ch := penMorph + zwnjBonus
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
				ch += zwnjBonus * 0.5
			}
			add(Candidate{Word: word, WordID: data.UnknownID, LMScore: lp, ChScore: ch, Score: d.cfg.LMWeight*lp + ch})
		}
	}
}

func (d *Decoder) addSplitCandidatesLocked(sig string, add func(Candidate)) {
	n := len(sig)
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
			if dw1.uniLP < -10.5 {
				continue
			}
			for j := 0; j < maxR; j++ {
				dw2 := d.words[rs[j]]
				if dw2.uniLP < -10.5 {
					continue
				}
				lp := float64(dw1.uniLP)
				if dw1.id != data.UnknownID && dw2.id != data.UnknownID {
					lp += d.lm.ScoreBigram(dw1.id, dw2.id)
				} else {
					lp += float64(dw2.uniLP)
				}
				ch := penSplit + d.zwnjBonusLocked(dw1) + d.zwnjBonusLocked(dw2)
				add(Candidate{
					Word:      dw1.word + " " + dw2.word,
					WordID:    data.UnknownID,
					LMScore:   lp,
					ChScore:   ch,
					Score:     d.cfg.LMWeight*lp + ch,
					Split:     true,
					SplitPair: [2]string{dw1.word, dw2.word},
					SplitIDs:  [2]uint32{dw1.id, dw2.id},
				})
			}
		}
	}
}

func (d *Decoder) addSlipCandidatesLocked(sig string, hasExact bool, add func(Candidate)) {
	n := len(sig)
	buf := []byte(sig)
	// Slightly gentler penalties when there is no exact match at all.
	adjPen, trPen, dblPen, extPen, misPen := penAdjacent, penTranspose, penDouble, penExtra, penMissing
	if !hasExact {
		adjPen += 2.2
		trPen += 2.2
		dblPen += 2.0
		extPen += 2.5
		misPen += 2.5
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
			ch := pen + d.zwnjBonusLocked(dw)*0.25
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

	// Missing key (insertion into typed)
	if n >= 3 && n <= 12 && !hasExact {
		home := d.layout.HomeKeys
		for i := 0; i <= n; i++ {
			for j := 0; j < len(home); j++ {
				trySig(sig[:i]+string(home[j])+sig[i:], misPen)
			}
		}
	}
}

// DecodeLine runs trigram beam search over the given words and returns top line hypotheses.
func (d *Decoder) DecodeLine(words []WordInput, limit int) []LineCandidate {
	return d.DecodeLineFinal(words, limit, false)
}

// DecodeLineFinal runs trigram beam search, optionally adding EOS probability at the line end.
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

	type histKey struct {
		p2, p1 uint32
	}
	type state struct {
		seq      []string
		p2, p1   uint32
		s2, s1   string
		lmScore  float64
		chScore  float64
		total    float64
	}

	beam := []state{{
		seq: make([]string, 0, len(words)),
		p2:  data.BOSID,
		p1:  data.BOSID,
		s2:  "",
		s1:  "",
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

				var stepLM float64
				var np2, np1 uint32
				var ns2, ns1 string

				if c.Split {
					idA, idB := c.SplitIDs[0], c.SplitIDs[1]
					wA, wB := c.SplitPair[0], c.SplitPair[1]
					if idA != data.UnknownID {
						stepLM += d.lm.ScoreTrigram(st.p2, st.p1, idA)
					} else {
						stepLM += oovPenalty
					}
					stepLM += d.learnedBonusLocked(st.s2, st.s1, wA)
					if idB != data.UnknownID {
						stepLM += d.lm.ScoreTrigram(st.p1, idA, idB)
					} else {
						stepLM += oovPenalty
					}
					stepLM += d.learnedBonusLocked(st.s1, wA, wB)
					np2, np1 = idA, idB
					ns2, ns1 = wA, wB
				} else {
					stepLM = d.lmStepLocked(st.p2, st.p1, st.s2, st.s1, c)
					np2, np1 = st.p1, c.WordID
					ns2, ns1 = st.s1, c.Word
				}

				if lastStep && isEnd && np1 != data.UnknownID {
					stepLM += d.lm.ScoreTrigram(np2, np1, data.EOSID) * 0.45
				}

				nlm := st.lmScore + stepLM
				nch := st.chScore + c.ChScore
				next = append(next, state{
					seq:     ns,
					p2:      np2,
					p1:      np1,
					s2:      ns2,
					s1:      ns1,
					lmScore: nlm,
					chScore: nch,
					total:   lam*nlm + nch,
				})
			}
		}

		sort.Slice(next, func(i, j int) bool {
			return next[i].total > next[j].total
		})

		if !lastStep {
			// Recombine identical (p2, p1) trigram histories for stronger beam diversity.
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

	if len(beam) > limit {
		beam = beam[:limit]
	}
	out := make([]LineCandidate, len(beam))
	for i, st := range beam {
		out[i] = LineCandidate{
			Words:   st.seq,
			LMScore: st.lmScore,
			ChScore: st.chScore,
			Score:   st.total,
		}
	}
	return out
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

// WordAlternatives returns ranked alternatives for words[idx] given surrounding trigram context.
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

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

// Candidate is a single decoded Persian word with its score.
type Candidate struct {
	Word  string
	Score float64
	Slip  bool
}

// WordInput describes one typed word in the current composing line.
type WordInput struct {
	Sig       string       // sequence of home-row keys (e.g. "sghl" for سلام)
	Pinned    map[int]rune // character indices (excluding ZWNJ) locked to exact runes
	ExactText string       // if non-empty, word is already locked (e.g. user picked alt or non-Persian)
	Finished  bool         // true once followed by space/Enter/punctuation
	Suffix    string       // trailing punctuation/separator (e.g. " ", "،", ".")
}

// LineCandidate is a decoded sequence of words for the whole line.
type LineCandidate struct {
	Words []string
	Score float64
}

type dictWord struct {
	word    string
	runes   []rune // runes excluding ZWNJ for fast pinned-char checks
	count   int64
	hasZWNJ bool
}

type trieNode struct {
	children map[byte]*trieNode
	top      []int // indices into Decoder.words, sorted by descending count (max 6)
}

// Decoder converts Persian home-row key sequences into Persian text.
type Decoder struct {
	mu      sync.RWMutex
	cfg     config.Config
	layout  *keymap.Layout
	words   []dictWord
	wordIdx map[string]int
	total   float64
	exact   map[string][]int // key signature -> sorted indices into words
	root    *trieNode
	bigrams map[string]map[string]float64 // prev -> next -> log bonus
	learned *LearnedData
}

const (
	penAdjacent  = -4.6
	penTranspose = -4.6
	penDouble    = -4.3
	penExtra     = -5.6
	penMissing   = -6.0
	penPrefix    = -0.55
	zwnjBonus    = 0.35
	maxTrieTop   = 6
)

// New creates and indexes a new Persian decoder using the embedded wordlist.
func New(cfg config.Config) (*Decoder, error) {
	entries, total, err := data.LoadWords()
	if err != nil {
		return nil, err
	}
	d := &Decoder{
		cfg:     cfg,
		layout:  keymap.Get(cfg.Layout),
		words:   make([]dictWord, 0, len(entries)),
		wordIdx: make(map[string]int, len(entries)),
		total:   float64(total) + 1.0,
		bigrams: starterBigrams(),
		learned: loadLearned(),
	}
	for _, e := range entries {
		d.addWordLocked(e.Word, e.Count)
	}
	for w, c := range d.learned.Words {
		d.addWordLocked(w, c*2500) // personal words carry strong weight
	}
	d.rebuildIndexLocked()
	return d, nil
}

func (d *Decoder) addWordLocked(w string, count int64) int {
	nw := keymap.NormalizeWord(w)
	if nw == "" || count <= 0 {
		return -1
	}
	if idx, ok := d.wordIdx[nw]; ok {
		d.words[idx].count += count
		d.total += float64(count)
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
		count:   count,
		hasZWNJ: hasZWNJ,
	})
	d.wordIdx[nw] = idx
	d.total += float64(count)
	return idx
}

func (d *Decoder) rebuildIndexLocked() {
	d.exact = make(map[string][]int, len(d.words)/2)
	d.root = &trieNode{}

	// Sort all word indices by descending count once so inserts stay ordered.
	order := make([]int, len(d.words))
	for i := range d.words {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		return d.words[order[i]].count > d.words[order[j]].count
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

func (d *Decoder) unigramScoreLocked(idx int) float64 {
	dw := d.words[idx]
	s := math.Log(float64(dw.count)+0.5) - math.Log(d.total)
	if d.cfg.AutoZWNJ && dw.hasZWNJ {
		s += zwnjBonus
	}
	if lc := d.learned.Words[dw.word]; lc > 0 {
		s += math.Log1p(float64(lc)) * 0.65
	}
	return s
}

func (d *Decoder) bigramBonusLocked(prev, cur string) float64 {
	if prev == "" || cur == "" {
		return 0
	}
	var bonus float64
	if m := d.bigrams[prev]; m != nil {
		bonus += m[cur]
	}
	if m := d.learned.Bigrams[prev]; m != nil {
		if c := m[cur]; c > 0 {
			bonus += math.Min(3.2, math.Log1p(float64(c))*1.1)
		}
	}
	return bonus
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
		return []Candidate{{Word: wi.ExactText, Score: 0}}
	}
	sig := wi.Sig
	if sig == "" {
		return nil
	}

	seen := make(map[string]int, limit*2)
	cands := make([]Candidate, 0, limit*2)
	add := func(w string, score float64, slip bool) {
		if pos, ok := seen[w]; ok {
			if score > cands[pos].Score {
				cands[pos].Score = score
				cands[pos].Slip = slip
			}
			return
		}
		seen[w] = len(cands)
		cands = append(cands, Candidate{Word: w, Score: score, Slip: slip})
	}

	// 1. Exact key-for-key matches.
	for _, idx := range d.exact[sig] {
		dw := d.words[idx]
		if !matchesPinned(dw.runes, wi.Pinned) {
			continue
		}
		add(dw.word, d.unigramScoreLocked(idx), false)
		if len(cands) >= limit*2 {
			break
		}
	}

	// 2. If still typing (not finished) and exact matches are scarce, peek prefix matches
	// and truncate them to the typed length so live typing looks natural instead of gibberish.
	if !wi.Finished && len(cands) < 3 {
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
				add(prefixStr, d.unigramScoreLocked(idx)+penPrefix-0.1*float64(len(dw.runes)-len(sig)), false)
			}
		}
	}

	// 3. Typing-slip tolerance (1 edit distance) on finished words or when no exact match exists.
	if d.cfg.EnableSlips && len(sig) >= 2 && len(sig) <= 24 && (wi.Finished || len(cands) == 0) && len(wi.Pinned) == 0 {
		d.addSlipCandidatesLocked(sig, add)
	}

	// 4. Fallback to raw home-row letters if nothing matched.
	if len(cands) == 0 {
		fb := d.layout.FallbackText(sig, wi.Pinned)
		add(fb, -25.0, false)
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

func (d *Decoder) addSlipCandidatesLocked(sig string, add func(string, float64, bool)) {
	n := len(sig)
	buf := []byte(sig)
	trySig := func(s string, pen float64) {
		list := d.exact[s]
		if len(list) == 0 {
			return
		}
		for i, idx := range list {
			if i >= 3 {
				break
			}
			add(d.words[idx].word, d.unigramScoreLocked(idx)+pen, true)
		}
	}

	// Adjacent-key substitution
	for i := 0; i < n; i++ {
		orig := buf[i]
		for _, nb := range d.layout.Neighbors[orig] {
			buf[i] = nb
			trySig(string(buf), penAdjacent)
		}
		buf[i] = orig
	}

	// Adjacent transposition
	for i := 0; i+1 < n; i++ {
		if buf[i] == buf[i+1] {
			continue
		}
		buf[i], buf[i+1] = buf[i+1], buf[i]
		trySig(string(buf), penTranspose)
		buf[i], buf[i+1] = buf[i+1], buf[i]
	}

	// Extra key (deletion from typed)
	if n >= 3 {
		for i := 0; i < n; i++ {
			pen := penExtra
			if (i > 0 && sig[i] == sig[i-1]) || (i+1 < n && sig[i] == sig[i+1]) {
				pen = penDouble
			}
			trySig(sig[:i]+sig[i+1:], pen)
		}
	}

	// Missing key (insertion into typed) - only if we still want recovery on >=3 chars
	if n >= 3 && n <= 12 {
		home := d.layout.HomeKeys
		for i := 0; i <= n; i++ {
			for j := 0; j < len(home); j++ {
				trySig(sig[:i]+string(home[j])+sig[i:], penMissing)
			}
		}
	}
}

// DecodeLine runs beam search over the given words and returns the top line hypotheses.
func (d *Decoder) DecodeLine(words []WordInput, limit int) []LineCandidate {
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
		limit = 6
	}

	type state struct {
		seq   []string
		score float64
	}
	beam := []state{{seq: make([]string, 0, len(words)), score: 0}}

	for _, wi := range words {
		cands := d.candidatesLocked(wi, d.cfg.MaxCandidates)
		if len(cands) == 0 {
			cands = []Candidate{{Word: "", Score: 0}}
		}
		next := make([]state, 0, len(beam)*len(cands))
		for _, st := range beam {
			prev := ""
			if len(st.seq) > 0 {
				prev = st.seq[len(st.seq)-1]
			}
			for _, c := range cands {
				ns := make([]string, len(st.seq)+1)
				copy(ns, st.seq)
				ns[len(st.seq)] = c.Word
				sc := st.score + c.Score + d.bigramBonusLocked(prev, c.Word)
				next = append(next, state{seq: ns, score: sc})
			}
		}
		sort.Slice(next, func(i, j int) bool {
			return next[i].score > next[j].score
		})
		if len(next) > beamW {
			next = next[:beamW]
		}
		beam = next
	}

	if len(beam) > limit {
		beam = beam[:limit]
	}
	out := make([]LineCandidate, len(beam))
	for i, st := range beam {
		out[i] = LineCandidate{Words: st.seq, Score: st.score}
	}
	return out
}

// DecodeKeysSpaceSeparated is a convenience helper for CLI & tests.
func (d *Decoder) DecodeKeysSpaceSeparated(line string) (string, []LineCandidate) {
	fields := strings.Fields(line)
	if len(fields) == 0 {
		return "", nil
	}
	wis := make([]WordInput, len(fields))
	for i, f := range fields {
		wis[i] = WordInput{Sig: f, Finished: true}
	}
	hyps := d.DecodeLine(wis, 6)
	if len(hyps) == 0 {
		return "", nil
	}
	return strings.Join(hyps[0].Words, " "), hyps
}

// WordAlternatives returns ranked alternatives for words[idx] given surrounding context.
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

	prev := ""
	if idx > 0 {
		prev = words[idx-1].ExactText
	}
	for i := range cands {
		cands[i].Score += d.bigramBonusLocked(prev, cands[i].Word)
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

// LearnLine records a finished Persian line into the local personal model.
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
	prev := ""
	dirty := false
	for _, raw := range fields {
		w := strings.Trim(keymap.NormalizeWord(raw), ".,،؛:؟!()[]{}«»\"'/-")
		if len([]rune(w)) < 2 {
			prev = ""
			continue
		}
		if _, ok := d.layout.Encode(w); !ok {
			prev = ""
			continue
		}
		d.learned.Words[w]++
		if idx, exists := d.wordIdx[w]; exists {
			d.words[idx].count += 2500
			d.total += 2500
		} else {
			newIdx := d.addWordLocked(w, 2500)
			if newIdx >= 0 {
				if sig, ok := d.layout.Encode(w); ok {
					d.exact[sig] = append(d.exact[sig], newIdx)
				}
			}
		}
		if prev != "" {
			if d.learned.Bigrams[prev] == nil {
				d.learned.Bigrams[prev] = make(map[string]int)
			}
			d.learned.Bigrams[prev][w]++
		}
		prev = w
		dirty = true
	}
	if dirty {
		_ = d.learned.save()
		appendTypedLog(line)
	}
}

// ClearLearned deletes all locally learned words and typed logs.
func (d *Decoder) ClearLearned() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.learned = newLearnedData()
	_ = os.Remove(learnedPath())
	_ = os.Remove(typedLogPath())
}

// starterBigrams provides high-signal Persian bigram bonuses before the user builds personal history.
func starterBigrams() map[string]map[string]float64 {
	return map[string]map[string]float64{
		"سلام":   {"خوبی": 2.2, "چطوری": 2.2, "عزیزم": 1.8, "دوستان": 1.8, "بچه‌ها": 1.8, "صبح": 1.5, "شب": 1.5},
		"من":     {"می‌خوام": 1.8, "می‌خواهم": 1.6, "می‌دونم": 1.8, "نمی‌دونم": 1.8, "می‌تونم": 1.7, "نمی‌تونم": 1.7, "هستم": 1.6, "بودم": 1.6, "دارم": 1.6, "فکر": 1.5, "الان": 1.3, "هم": 1.4, "که": 1.2, "به": 1.2, "از": 1.2},
		"تو":     {"چطوری": 1.7, "خوبی": 1.7, "هستی": 1.6, "داری": 1.6, "می‌تونی": 1.6, "می‌خوای": 1.6, "می‌دونی": 1.6, "هم": 1.3, "رو": 1.4},
		"خیلی":   {"خوب": 2.2, "خوبه": 2.2, "زیاد": 2.0, "ممنون": 2.4, "ممنونم": 2.3, "عالی": 2.0, "عالیه": 2.0, "سخت": 1.6, "سخته": 1.6, "راحت": 1.5, "مهمه": 1.6, "مهم": 1.6, "جالبه": 1.6, "جالب": 1.6, "خوشحالم": 1.8, "دوستت": 1.6},
		"فکر":    {"می‌کنم": 2.5, "کنم": 2.3, "می‌کنی": 2.0, "کنی": 1.8, "می‌کردم": 2.0, "نمی‌کنم": 2.0, "نکنم": 1.8},
		"دوست":   {"دارم": 2.4, "داری": 2.2, "داره": 2.0, "داریم": 1.8, "ندارم": 2.0},
		"دوستت":  {"دارم": 2.8},
		"خواهش":  {"می‌کنم": 2.8},
		"دستت":   {"درد": 2.8},
		"درد":    {"نکنه": 2.6, "می‌کنه": 2.2},
		"خسته":   {"نباشی": 2.8, "نباشید": 2.6, "شدم": 2.2},
		"موفق":   {"باشی": 2.8, "باشید": 2.6},
		"صبح":    {"بخیر": 2.8, "به": 1.6},
		"شب":     {"بخیر": 2.8, "به": 1.6},
		"به":     {"نظر": 2.0, "نظرم": 2.2, "خاطر": 2.2, "هر": 1.6, "طور": 1.6, "زودی": 1.8, "خوبی": 1.8, "راحتی": 1.8, "سادگی": 1.6, "جای": 1.8, "معنی": 1.6, "عنوان": 1.8},
		"در":     {"حال": 2.0, "مورد": 2.2, "واقع": 2.2, "نهایت": 2.0, "باره": 1.8, "حقیقت": 2.0, "کل": 1.8, "ضمن": 1.8, "نتیجه": 2.0},
		"از":     {"این": 1.6, "اون": 1.6, "نظر": 1.6, "شما": 1.5, "تو": 1.4, "من": 1.4, "طرف": 1.6, "اول": 1.6, "قبل": 1.6},
		"با":     {"هم": 2.0, "این": 1.5, "من": 1.4, "تو": 1.4, "شما": 1.4, "کیفیت": 1.6, "سرعت": 1.6},
		"این":    {"کار": 2.0, "موضوع": 1.8, "برنامه": 1.8, "پروژه": 1.8, "کیبورد": 2.0, "روش": 1.8, "طوری": 1.6, "قدر": 1.8, "همه": 1.6, "جوری": 1.6},
		"برای":   {"اینکه": 2.4, "همین": 2.2, "من": 1.5, "تو": 1.5, "شما": 1.5, "ویندوز": 1.8, "فارسی": 1.8, "همه": 1.6},
		"هوش":    {"مصنوعی": 2.8},
		"زبان":   {"فارسی": 2.8, "انگلیسی": 2.4},
		"کیبورد": {"فارسی": 2.5},
		"چیز":    {"دیگه‌ای": 2.0, "خوبی": 1.8, "جدیدی": 1.8},
		"هیچ":    {"کس": 2.4, "وقت": 2.4, "چیز": 2.4, "چیزی": 2.4, "کدوم": 2.0, "مشکلی": 2.2},
		"همه":    {"چیز": 2.5, "چی": 2.5, "کس": 2.0, "جا": 2.0},
		"یه":     {"کم": 2.2, "ذره": 2.2, "لحظه": 2.2, "دقیقه": 2.2, "سوال": 2.0, "چیز": 2.2, "چیزی": 2.2, "نفر": 2.0, "بار": 2.0, "روز": 1.8, "کمی": 1.8},
		"چه":     {"خبر": 2.8, "خبری": 2.4, "طور": 2.2, "طوری": 2.2, "کار": 2.0, "کاری": 2.0, "جالب": 2.0, "خوب": 1.8, "خوبه": 1.8, "شد": 2.0, "شده": 2.0, "می‌شه": 1.8, "قدر": 2.2},
		"می":     {"کنم": 2.2, "کنی": 2.0, "شه": 2.2, "شود": 2.2, "خوام": 2.2, "خواهم": 2.0, "دونم": 2.2, "دانم": 2.0, "تونم": 2.2, "رم": 2.0, "گم": 2.0},
		"نمی":    {"کنم": 2.2, "شه": 2.2, "شود": 2.2, "خوام": 2.2, "دونم": 2.4, "دانم": 2.2, "تونم": 2.2},
	}
}

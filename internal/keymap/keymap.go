package keymap

import "strings"

const ZWNJ = '\u200c'

// Layout represents a home-row key mapping for Persian keyboards.
type Layout struct {
	Name      string
	HomeKeys  string              // physical QWERTY key labels representing home row
	Columns   map[byte][]rune     // home key -> Persian letters in that column
	HomeLabel map[byte]rune       // primary home-row Persian letter for display/fallback
	RuneToKey map[rune]byte       // Persian letter -> home key
	Exact     map[byte]rune       // physical QWERTY key (unshifted) -> exact Persian letter
	ExactShft map[byte]rune       // physical QWERTY key (shifted) -> exact Persian letter
	Neighbors map[byte][]byte     // adjacent home keys for typing-slip tolerance
}

// NormalizeRune standardizes Arabic variants to Persian characters.
func NormalizeRune(r rune) rune {
	switch r {
	case 'ي', 'ى', 'ې':
		return 'ی'
	case 'ك':
		return 'ک'
	case 'ة', 'ھ':
		return 'ه'
	default:
		return r
	}
}

// NormalizeWord standardizes a Persian word and strips tatweel/diacritics.
func NormalizeWord(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		if r == 'ـ' || (r >= 0x064B && r <= 0x0655) || r == 0x0670 {
			continue
		}
		b.WriteRune(NormalizeRune(r))
	}
	return b.String()
}

// Get returns the requested Persian home-row layout.
// Supported: "isiri10" (default), "isiri11", "legacy10".
func Get(name string) *Layout {
	switch name {
	case "isiri11":
		return buildISIRI11()
	case "legacy10":
		return buildLegacy10()
	default:
		return buildISIRI10()
	}
}

func baseISIRIExact() (map[byte]rune, map[byte]rune) {
	exact := map[byte]rune{
		// Top row
		'q': 'ض', 'w': 'ص', 'e': 'ث', 'r': 'ق', 't': 'ف',
		'y': 'غ', 'u': 'ع', 'i': 'ه', 'o': 'خ', 'p': 'ح',
		'[': 'ج', ']': 'چ',
		// Home row
		'a': 'ش', 's': 'س', 'd': 'ی', 'f': 'ب', 'g': 'ل',
		'h': 'ا', 'j': 'ت', 'k': 'ن', 'l': 'م', ';': 'ک',
		'\'': 'گ',
		// Bottom row
		'z': 'ظ', 'x': 'ط', 'c': 'ز', 'v': 'ر', 'b': 'ذ',
		'n': 'د', 'm': 'پ', ',': 'و', '.': '.', '/': '/',
		'\\': 'ژ',
	}
	shifted := map[byte]rune{
		'a': 'ؤ', 's': 'ئ', 'd': 'ی', 'f': 'إ', 'g': 'ۀ',
		'h': 'آ', 'j': 'ة', 'k': '«', 'l': '»', ';': ':',
		'\'': '؛', 't': '،', 'c': 'ژ', 'm': 'ء', '/': '؟',
		'q': 'ْ', 'w': 'ٌ', 'e': 'ٍ', 'r': 'ً',
		'b': 'أ', 'v': 'ؤ',
	}
	return exact, shifted
}

func buildISIRI10() *Layout {
	exact, shifted := baseISIRIExact()
	cols := map[byte][]rune{
		'a': {'ش', 'ض', 'ظ', 'ؤ'},
		's': {'س', 'ص', 'ط', 'ئ'},
		'd': {'ی', 'ث', 'ز', 'ژ'},
		'f': {'ب', 'ق', 'ر', 'إ'},
		'g': {'ل', 'ف', 'ذ', 'أ', 'ۀ'},
		'h': {'ا', 'غ', 'د', 'آ'},
		'j': {'ت', 'ع', 'پ', 'ء', 'ة'},
		'k': {'ن', 'ه', 'و'},
		'l': {'م', 'خ'},
		';': {'ک', 'ح', 'گ', 'ج', 'چ'},
	}
	labels := map[byte]rune{
		'a': 'ش', 's': 'س', 'd': 'ی', 'f': 'ب', 'g': 'ل',
		'h': 'ا', 'j': 'ت', 'k': 'ن', 'l': 'م', ';': 'ک',
	}
	return finalize("isiri10", "asdfghjkl;", cols, labels, exact, shifted)
}

func buildISIRI11() *Layout {
	exact, shifted := baseISIRIExact()
	cols := map[byte][]rune{
		'a':  {'ش', 'ض', 'ظ', 'ؤ'},
		's':  {'س', 'ص', 'ط', 'ئ'},
		'd':  {'ی', 'ث', 'ز', 'ژ'},
		'f':  {'ب', 'ق', 'ر', 'إ'},
		'g':  {'ل', 'ف', 'ذ', 'أ', 'ۀ'},
		'h':  {'ا', 'غ', 'د', 'آ'},
		'j':  {'ت', 'ع', 'پ', 'ء', 'ة'},
		'k':  {'ن', 'ه', 'و'},
		'l':  {'م', 'خ'},
		';':  {'ک', 'ح'},
		'\'': {'گ', 'ج', 'چ'},
	}
	labels := map[byte]rune{
		'a': 'ش', 's': 'س', 'd': 'ی', 'f': 'ب', 'g': 'ل',
		'h': 'ا', 'j': 'ت', 'k': 'ن', 'l': 'م', ';': 'ک',
		'\'': 'گ',
	}
	return finalize("isiri11", "asdfghjkl;'", cols, labels, exact, shifted)
}

func buildLegacy10() *Layout {
	exact, shifted := baseISIRIExact()
	exact['m'] = 'ئ'
	exact['\\'] = 'پ'
	shifted['c'] = 'ژ'
	shifted['s'] = 'ئ'

	cols := map[byte][]rune{
		'a': {'ش', 'ض', 'ظ', 'ؤ'},
		's': {'س', 'ص', 'ط'},
		'd': {'ی', 'ث', 'ز', 'ژ'},
		'f': {'ب', 'ق', 'ر', 'إ'},
		'g': {'ل', 'ف', 'ذ', 'أ', 'ۀ'},
		'h': {'ا', 'غ', 'د', 'آ'},
		'j': {'ت', 'ع', 'ئ', 'ء', 'ة'},
		'k': {'ن', 'ه', 'و'},
		'l': {'م', 'خ'},
		';': {'ک', 'ح', 'گ', 'ج', 'چ', 'پ'},
	}
	labels := map[byte]rune{
		'a': 'ش', 's': 'س', 'd': 'ی', 'f': 'ب', 'g': 'ل',
		'h': 'ا', 'j': 'ت', 'k': 'ن', 'l': 'م', ';': 'ک',
	}
	return finalize("legacy10", "asdfghjkl;", cols, labels, exact, shifted)
}

func finalize(name, home string, cols map[byte][]rune, labels map[byte]rune, exact, shifted map[byte]rune) *Layout {
	r2k := make(map[rune]byte, 64)
	for k, rs := range cols {
		for _, r := range rs {
			if _, exists := r2k[r]; !exists {
				r2k[r] = k
			}
		}
	}
	neighbors := make(map[byte][]byte, len(home))
	for i := 0; i < len(home); i++ {
		var nb []byte
		if i > 0 {
			nb = append(nb, home[i-1])
		}
		if i+1 < len(home) {
			nb = append(nb, home[i+1])
		}
		neighbors[home[i]] = nb
	}
	return &Layout{
		Name:      name,
		HomeKeys:  home,
		Columns:   cols,
		HomeLabel: labels,
		RuneToKey: r2k,
		Exact:     exact,
		ExactShft: shifted,
		Neighbors: neighbors,
	}
}

// IsHomeKey reports whether k is one of the active home-row keys.
func (l *Layout) IsHomeKey(k byte) bool {
	_, ok := l.Columns[k]
	return ok
}

// Encode converts a Persian word to its sequence of home-row keys.
// ZWNJ is skipped so typing "میروم" matches "می‌روم".
// Returns (signature, ok) where ok is false if any non-ZWNJ rune is unmapped.
func (l *Layout) Encode(word string) (string, bool) {
	var b strings.Builder
	b.Grow(len(word) / 2)
	for _, r := range word {
		if r == ZWNJ {
			continue
		}
		nr := NormalizeRune(r)
		k, ok := l.RuneToKey[nr]
		if !ok {
			return "", false
		}
		b.WriteByte(k)
	}
	if b.Len() == 0 {
		return "", false
	}
	return b.String(), true
}

// FallbackText converts a raw home-row key sequence into primary Persian home-row letters.
func (l *Layout) FallbackText(sig string, pinned map[int]rune) string {
	var b strings.Builder
	for i := 0; i < len(sig); i++ {
		if r, ok := pinned[i]; ok {
			b.WriteRune(r)
			continue
		}
		if r, ok := l.HomeLabel[sig[i]]; ok {
			b.WriteRune(r)
		} else {
			b.WriteByte(sig[i])
		}
	}
	return b.String()
}

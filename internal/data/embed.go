package data

import (
	"bufio"
	"bytes"
	"compress/gzip"
	_ "embed"
	"strconv"
	"strings"
)

//go:embed words_fa.tsv.gz
var wordsGZ []byte

// WordEntry holds a normalized Persian word and its corpus frequency count.
type WordEntry struct {
	Word  string
	Count int64
}

// LoadWords decompresses and parses the embedded Persian frequency wordlist.
func LoadWords() ([]WordEntry, int64, error) {
	gr, err := gzip.NewReader(bytes.NewReader(wordsGZ))
	if err != nil {
		return nil, 0, err
	}
	defer gr.Close()

	entries := make([]WordEntry, 0, 38000)
	var total int64
	sc := bufio.NewScanner(gr)
	for sc.Scan() {
		line := sc.Text()
		w, cStr, ok := strings.Cut(line, "\t")
		if !ok || w == "" {
			continue
		}
		c, err := strconv.ParseInt(cStr, 10, 64)
		if err != nil || c <= 0 {
			continue
		}
		entries = append(entries, WordEntry{Word: w, Count: c})
		total += c
	}
	return entries, total, sc.Err()
}

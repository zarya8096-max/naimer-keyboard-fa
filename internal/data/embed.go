package data

import (
	"bufio"
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/binary"
	"fmt"
	"io"
)

//go:embed lm_fa.bin.gz
var lmGZ []byte

const (
	BOSID     uint32 = 0
	EOSID     uint32 = 1
	UnknownID uint32 = 0xFFFFFFFF
)

// LangModel holds the compact CSR NMLM v2 Persian language model:
//   - 110k vocab with unigram LP, backoff weights, and colloquial/formal style score
//   - Modified Kneser-Ney Forward Bigrams & Trigrams
//   - Backward Bigrams P(w_t | w_{t+1}) for verb-final / Ezafe disambiguation
//   - Skip-Bigrams P(w_t | w_{t-2}, *) for long-range context
type LangModel struct {
	Version uint32
	Vocab   []string
	WordID  map[string]uint32
	UniLP   []float32
	UniBOW  []float32
	BwdBOW  []float32
	SkipBOW []float32
	Style   []float32 // normalized roughly in [-1, +1]: neg=colloquial, pos=formal

	BiOff []uint32
	BiW2  []uint32
	BiLP  []float32
	BiBOW []float32

	TriOff []uint32
	TriW3  []uint32
	TriLP  []float32

	BwdOff []uint32
	BwdW   []uint32
	BwdLP  []float32

	SkipOff []uint32
	SkipW   []uint32
	SkipLP  []float32
}

// LoadLM decompresses and parses the embedded binary Persian NMLM language model (v2).
func LoadLM() (*LangModel, error) {
	gr, err := gzip.NewReader(bytes.NewReader(lmGZ))
	if err != nil {
		return nil, err
	}
	defer gr.Close()

	br := bufio.NewReaderSize(gr, 64*1024)
	var magic [4]byte
	if _, err := io.ReadFull(br, magic[:]); err != nil {
		return nil, err
	}
	if string(magic[:]) != "NMLM" {
		return nil, fmt.Errorf("invalid LM magic %q", string(magic[:]))
	}
	var ver uint32
	if err := binary.Read(br, binary.LittleEndian, &ver); err != nil {
		return nil, err
	}
	if ver != 2 {
		return nil, fmt.Errorf("unsupported LM version %d (expected 2)", ver)
	}
	var hdr [5]uint32
	if err := binary.Read(br, binary.LittleEndian, &hdr); err != nil {
		return nil, err
	}
	V, B, T, BW, SK := hdr[0], hdr[1], hdr[2], hdr[3], hdr[4]

	lm := &LangModel{
		Version: ver,
		Vocab:   make([]string, V),
		WordID:  make(map[string]uint32, V),
		UniLP:   make([]float32, V),
		UniBOW:  make([]float32, V),
		BwdBOW:  make([]float32, V),
		SkipBOW: make([]float32, V),
		Style:   make([]float32, V),
		BiOff:   make([]uint32, V+1),
		BiW2:    make([]uint32, B),
		BiLP:    make([]float32, B),
		BiBOW:   make([]float32, B),
		TriOff:  make([]uint32, B+1),
		TriW3:   make([]uint32, T),
		TriLP:   make([]float32, T),
		BwdOff:  make([]uint32, V+1),
		BwdW:    make([]uint32, BW),
		BwdLP:   make([]float32, BW),
		SkipOff: make([]uint32, V+1),
		SkipW:   make([]uint32, SK),
		SkipLP:  make([]float32, SK),
	}

	var wbuf [256]byte
	var meta [9]byte
	for i := uint32(0); i < V; i++ {
		l, err := br.ReadByte()
		if err != nil {
			return nil, err
		}
		if _, err := io.ReadFull(br, wbuf[:l]); err != nil {
			return nil, err
		}
		w := string(wbuf[:l])
		lm.Vocab[i] = w
		lm.WordID[w] = i
		if _, err := io.ReadFull(br, meta[:]); err != nil {
			return nil, err
		}
		lm.UniLP[i] = float32(int16(binary.LittleEndian.Uint16(meta[0:2]))) * 0.01
		lm.UniBOW[i] = float32(int16(binary.LittleEndian.Uint16(meta[2:4]))) * 0.01
		lm.BwdBOW[i] = float32(int16(binary.LittleEndian.Uint16(meta[4:6]))) * 0.01
		lm.SkipBOW[i] = float32(int16(binary.LittleEndian.Uint16(meta[6:8]))) * 0.01
		lm.Style[i] = float32(int8(meta[8])) / 28.0
	}

	if err := readCSR(br, V, lm.BiOff, lm.BiW2, lm.BiLP, lm.BiBOW); err != nil {
		return nil, fmt.Errorf("read bigrams: %w", err)
	}
	if err := readCSR(br, B, lm.TriOff, lm.TriW3, lm.TriLP, nil); err != nil {
		return nil, fmt.Errorf("read trigrams: %w", err)
	}
	if err := readCSR(br, V, lm.BwdOff, lm.BwdW, lm.BwdLP, nil); err != nil {
		return nil, fmt.Errorf("read backward bigrams: %w", err)
	}
	if err := readCSR(br, V, lm.SkipOff, lm.SkipW, lm.SkipLP, nil); err != nil {
		return nil, fmt.Errorf("read skip bigrams: %w", err)
	}

	return lm, nil
}

func readCSR(br *bufio.Reader, nRows uint32, off, dst []uint32, lp, bow []float32) error {
	var pair [4]byte
	var two [2]byte
	var pos uint32
	for i := uint32(0); i < nRows; i++ {
		off[i] = pos
		rc, err := binary.ReadUvarint(br)
		if err != nil {
			return err
		}
		var prev uint32
		for j := uint64(0); j < rc; j++ {
			delta, err := binary.ReadUvarint(br)
			if err != nil {
				return err
			}
			prev += uint32(delta)
			dst[pos] = prev
			if bow != nil {
				if _, err := io.ReadFull(br, pair[:]); err != nil {
					return err
				}
				lp[pos] = float32(int16(binary.LittleEndian.Uint16(pair[0:2]))) * 0.01
				bow[pos] = float32(int16(binary.LittleEndian.Uint16(pair[2:4]))) * 0.01
			} else {
				if _, err := io.ReadFull(br, two[:]); err != nil {
					return err
				}
				lp[pos] = float32(int16(binary.LittleEndian.Uint16(two[0:2]))) * 0.01
			}
			pos++
		}
	}
	off[nRows] = pos
	return nil
}

func findInRow(off, dst []uint32, row, target uint32) (uint32, bool) {
	if row+1 >= uint32(len(off)) {
		return 0, false
	}
	lo, hi := off[row], off[row+1]
	for lo < hi {
		mid := lo + (hi-lo)/2
		v := dst[mid]
		if v < target {
			lo = mid + 1
		} else if v > target {
			hi = mid
		} else {
			return mid, true
		}
	}
	return 0, false
}

// FindBigram returns the CSR index of (w1, w2) if present.
func (lm *LangModel) FindBigram(w1, w2 uint32) (uint32, bool) {
	if w1 >= uint32(len(lm.Vocab)) || w2 >= uint32(len(lm.Vocab)) {
		return 0, false
	}
	return findInRow(lm.BiOff, lm.BiW2, w1, w2)
}

// ScoreBigram returns log P(w2 | w1) with unigram backoff.
func (lm *LangModel) ScoreBigram(w1, w2 uint32) float64 {
	if w2 >= uint32(len(lm.Vocab)) {
		return -16.5
	}
	if w1 == UnknownID || w1 >= uint32(len(lm.Vocab)) {
		return float64(lm.UniLP[w2])
	}
	if bidx, ok := findInRow(lm.BiOff, lm.BiW2, w1, w2); ok {
		return float64(lm.BiLP[bidx])
	}
	return float64(lm.UniBOW[w1]) + float64(lm.UniLP[w2])
}

// ScoreTrigram returns log P(w3 | w1, w2) with bigram and unigram backoff.
func (lm *LangModel) ScoreTrigram(w1, w2, w3 uint32) float64 {
	if w3 >= uint32(len(lm.Vocab)) {
		return -16.5
	}
	if w1 != UnknownID && w2 != UnknownID {
		if bidx, ok := findInRow(lm.BiOff, lm.BiW2, w1, w2); ok {
			if tidx, ok3 := findInRow(lm.TriOff, lm.TriW3, bidx, w3); ok3 {
				return float64(lm.TriLP[tidx])
			}
			return float64(lm.BiBOW[bidx]) + lm.ScoreBigram(w2, w3)
		}
	}
	return lm.ScoreBigram(w2, w3)
}

// ScoreBackwardBigram returns log P_bwd(wCur | wNext) with unigram backoff.
func (lm *LangModel) ScoreBackwardBigram(wNext, wCur uint32) float64 {
	if wCur >= uint32(len(lm.Vocab)) {
		return -16.5
	}
	if wNext == UnknownID || wNext >= uint32(len(lm.Vocab)) {
		return float64(lm.UniLP[wCur])
	}
	if idx, ok := findInRow(lm.BwdOff, lm.BwdW, wNext, wCur); ok {
		return float64(lm.BwdLP[idx])
	}
	return float64(lm.BwdBOW[wNext]) + float64(lm.UniLP[wCur])
}

// ScoreSkipBigram returns log P_skip(wCur | wPrev2, *) with unigram backoff.
func (lm *LangModel) ScoreSkipBigram(wPrev2, wCur uint32) float64 {
	if wCur >= uint32(len(lm.Vocab)) {
		return -16.5
	}
	if wPrev2 == UnknownID || wPrev2 >= uint32(len(lm.Vocab)) {
		return float64(lm.UniLP[wCur])
	}
	if idx, ok := findInRow(lm.SkipOff, lm.SkipW, wPrev2, wCur); ok {
		return float64(lm.SkipLP[idx])
	}
	return float64(lm.SkipBOW[wPrev2]) + float64(lm.UniLP[wCur])
}

// StyleOf returns the colloquial/formal log-odds of id (neg=colloquial, pos=formal).
func (lm *LangModel) StyleOf(id uint32) float64 {
	if id >= uint32(len(lm.Style)) {
		return 0
	}
	return float64(lm.Style[id])
}

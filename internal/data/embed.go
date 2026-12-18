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

// LangModel holds the compact CSR NMLM v3 bidirectional 4-gram Persian language model:
//   - 130k vocab with unigram LP & backoff weights
//   - Modified Kneser-Ney Forward Bigram, Trigram, and 4-gram
//   - Modified Kneser-Ney Backward Bigram and Backward Trigram (for verb-final SOV Persian)
//   - Skip-Bigram P(w_t | w_{t-2}, *)
type LangModel struct {
	Version uint32
	Vocab   []string
	WordID  map[string]uint32
	UniLP   []float32
	UniBOW  []float32
	BwdBOW  []float32
	SkipBOW []float32

	BiOff []uint32
	BiW2  []uint32
	BiLP  []float32
	BiBOW []float32

	TriOff []uint32
	TriW3  []uint32
	TriLP  []float32
	TriBOW []float32

	FG4Off []uint32
	FG4W4  []uint32
	FG4LP  []float32

	BBiOff []uint32
	BBiW   []uint32
	BBiLP  []float32
	BBiBOW []float32

	BTriOff []uint32
	BTriW   []uint32
	BTriLP  []float32

	SkipOff []uint32
	SkipW   []uint32
	SkipLP  []float32
}

// LoadLM decompresses and parses the embedded binary Persian NMLM v3 language model.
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
	if ver != 3 {
		return nil, fmt.Errorf("unsupported LM version %d (expected 3)", ver)
	}
	var hdr [7]uint32
	if err := binary.Read(br, binary.LittleEndian, &hdr); err != nil {
		return nil, err
	}
	V, B, T, F4, BB, BT, SK := hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6]

	lm := &LangModel{
		Version: ver,
		Vocab:   make([]string, V),
		WordID:  make(map[string]uint32, V),
		UniLP:   make([]float32, V),
		UniBOW:  make([]float32, V),
		BwdBOW:  make([]float32, V),
		SkipBOW: make([]float32, V),
		BiOff:   make([]uint32, V+1),
		BiW2:    make([]uint32, B),
		BiLP:    make([]float32, B),
		BiBOW:   make([]float32, B),
		TriOff:  make([]uint32, B+1),
		TriW3:   make([]uint32, T),
		TriLP:   make([]float32, T),
		TriBOW:  make([]float32, T),
		FG4Off:  make([]uint32, T+1),
		FG4W4:   make([]uint32, F4),
		FG4LP:   make([]float32, F4),
		BBiOff:  make([]uint32, V+1),
		BBiW:    make([]uint32, BB),
		BBiLP:   make([]float32, BB),
		BBiBOW:  make([]float32, BB),
		BTriOff: make([]uint32, BB+1),
		BTriW:   make([]uint32, BT),
		BTriLP:  make([]float32, BT),
		SkipOff: make([]uint32, V+1),
		SkipW:   make([]uint32, SK),
		SkipLP:  make([]float32, SK),
	}

	var wbuf [256]byte
	var meta [8]byte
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
	}

	if err := readCSR(br, V, lm.BiOff, lm.BiW2, lm.BiLP, lm.BiBOW); err != nil {
		return nil, fmt.Errorf("read bigrams: %w", err)
	}
	if err := readCSR(br, B, lm.TriOff, lm.TriW3, lm.TriLP, lm.TriBOW); err != nil {
		return nil, fmt.Errorf("read trigrams: %w", err)
	}
	if err := readCSR(br, T, lm.FG4Off, lm.FG4W4, lm.FG4LP, nil); err != nil {
		return nil, fmt.Errorf("read 4-grams: %w", err)
	}
	if err := readCSR(br, V, lm.BBiOff, lm.BBiW, lm.BBiLP, lm.BBiBOW); err != nil {
		return nil, fmt.Errorf("read backward bigrams: %w", err)
	}
	if err := readCSR(br, BB, lm.BTriOff, lm.BTriW, lm.BTriLP, nil); err != nil {
		return nil, fmt.Errorf("read backward trigrams: %w", err)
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

// ScoreBigram returns log P_fwd(w2 | w1).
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

// ScoreTrigram returns log P_fwd(w3 | w1, w2).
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

// Score4Gram returns log P_fwd(w4 | w1, w2, w3) with clean backoff (no double penalty from pruned 4-grams).
func (lm *LangModel) Score4Gram(w1, w2, w3, w4 uint32) float64 {
	if w4 >= uint32(len(lm.Vocab)) {
		return -16.5
	}
	p3 := lm.ScoreTrigram(w2, w3, w4)
	if w1 != UnknownID && w2 != UnknownID && w3 != UnknownID {
		if bidx, ok := findInRow(lm.BiOff, lm.BiW2, w1, w2); ok {
			if tidx, ok3 := findInRow(lm.TriOff, lm.TriW3, bidx, w3); ok3 {
				if fidx, ok4 := findInRow(lm.FG4Off, lm.FG4W4, tidx, w4); ok4 {
					p4 := float64(lm.FG4LP[fidx])
					if p4 > p3 {
						return p4
					}
				}
			}
		}
	}
	return p3
}

// ScoreBackwardBigram returns log P_bwd(wCur | wNext).
func (lm *LangModel) ScoreBackwardBigram(wNext, wCur uint32) float64 {
	if wCur >= uint32(len(lm.Vocab)) {
		return -16.5
	}
	if wNext == UnknownID || wNext >= uint32(len(lm.Vocab)) {
		return float64(lm.UniLP[wCur])
	}
	if idx, ok := findInRow(lm.BBiOff, lm.BBiW, wNext, wCur); ok {
		return float64(lm.BBiLP[idx])
	}
	return float64(lm.BwdBOW[wNext]) + float64(lm.UniLP[wCur])
}

// ScoreBackwardTrigram returns log P_bwd(wCur | wNext2, wNext1) with clean backoff (no double penalty).
func (lm *LangModel) ScoreBackwardTrigram(wNext2, wNext1, wCur uint32) float64 {
	if wCur >= uint32(len(lm.Vocab)) {
		return -16.5
	}
	p2 := lm.ScoreBackwardBigram(wNext1, wCur)
	if wNext2 != UnknownID && wNext1 != UnknownID {
		if bidx, ok := findInRow(lm.BBiOff, lm.BBiW, wNext2, wNext1); ok {
			if tidx, ok3 := findInRow(lm.BTriOff, lm.BTriW, bidx, wCur); ok3 {
				p3 := float64(lm.BTriLP[tidx])
				if p3 > p2 {
					return p3
				}
			}
		}
	}
	return p2
}

// ScoreSkipBigram returns log P_skip(wCur | wPrev2, *).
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

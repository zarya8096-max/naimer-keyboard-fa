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

	lpMin  = -16.5
	lpMax  = 0.0
	bowMin = -6.0
	bowMax = 0.0
)

// LangModel holds the ultra-compact, 8-bit quantized, SoA KL-entropy-pruned NMLM v5 model.
// Quantized tables stay in uint8 directly in RAM (4x smaller memory footprint than float32)
// and decode in a single L1-cached LUT lookup.
type LangModel struct {
	Version uint32
	Vocab   []string
	WordID  map[string]uint32

	lpLUT  [256]float64
	bowLUT [256]float64

	UniLP   []uint8
	UniBOW  []uint8
	BwdBOW  []uint8
	SkipBOW []uint8

	BiOff []uint32
	BiW2  []uint32
	BiLP  []uint8
	BiBOW []uint8

	TriOff []uint32
	TriW3  []uint32
	TriLP  []uint8

	FG4Off []uint32
	FG4W4  []uint32
	FG4LP  []uint8

	BBiOff []uint32
	BBiW   []uint32
	BBiLP  []uint8

	BTriOff []uint32
	BTriW   []uint32
	BTriLP  []uint8

	SkipOff []uint32
	SkipW   []uint32
	SkipLP  []uint8
}

// LoadLM decompresses and parses the embedded NMLM v5 SoA model with single-arena vocab strings.
func LoadLM() (*LangModel, error) {
	gr, err := gzip.NewReader(bytes.NewReader(lmGZ))
	if err != nil {
		return nil, err
	}
	defer gr.Close()

	br := bufio.NewReaderSize(gr, 128*1024)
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
	if ver != 5 {
		return nil, fmt.Errorf("unsupported LM version %d (expected 5)", ver)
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
		UniLP:   make([]uint8, V),
		UniBOW:  make([]uint8, V),
		BwdBOW:  make([]uint8, V),
		SkipBOW: make([]uint8, V),
		BiOff:   make([]uint32, V+1),
		BiW2:    make([]uint32, B),
		BiLP:    make([]uint8, B),
		BiBOW:   make([]uint8, B),
		TriOff:  make([]uint32, B+1),
		TriW3:   make([]uint32, T),
		TriLP:   make([]uint8, T),
		FG4Off:  make([]uint32, T+1),
		FG4W4:   make([]uint32, F4),
		FG4LP:   make([]uint8, F4),
		BBiOff:  make([]uint32, V+1),
		BBiW:    make([]uint32, BB),
		BBiLP:   make([]uint8, BB),
		BTriOff: make([]uint32, BB+1),
		BTriW:   make([]uint32, BT),
		BTriLP:  make([]uint8, BT),
		SkipOff: make([]uint32, V+1),
		SkipW:   make([]uint32, SK),
		SkipLP:  make([]uint8, SK),
	}

	for i := 0; i < 256; i++ {
		lm.lpLUT[i] = lpMin + (float64(i)/255.0)*(lpMax-lpMin)
		lm.bowLUT[i] = bowMin + (float64(i)/255.0)*(bowMax-bowMin)
	}

	// Read all vocab strings contiguously into one byte arena (1 allocation, fast sequential read).
	arena := make([]byte, 0, int(V)*12)
	lens := make([]uint8, V)
	var wbuf [256]byte
	for i := uint32(0); i < V; i++ {
		l, err := br.ReadByte()
		if err != nil {
			return nil, err
		}
		lens[i] = l
		if _, err := io.ReadFull(br, wbuf[:l]); err != nil {
			return nil, err
		}
		arena = append(arena, wbuf[:l]...)
	}
	strArena := string(arena)
	var off int
	for i := uint32(0); i < V; i++ {
		l := int(lens[i])
		w := strArena[off : off+l]
		off += l
		lm.Vocab[i] = w
		lm.WordID[w] = i
	}
	for _, col := range [][]uint8{lm.UniLP, lm.UniBOW, lm.BwdBOW, lm.SkipBOW} {
		if _, err := io.ReadFull(br, col); err != nil {
			return nil, fmt.Errorf("read unigram column: %w", err)
		}
	}

	if err := readSoACSR8(br, V, lm.BiOff, lm.BiW2, lm.BiLP, lm.BiBOW); err != nil {
		return nil, fmt.Errorf("read bigrams: %w", err)
	}
	if err := readSoACSR8(br, B, lm.TriOff, lm.TriW3, lm.TriLP, nil); err != nil {
		return nil, fmt.Errorf("read trigrams: %w", err)
	}
	if err := readSoACSR8(br, T, lm.FG4Off, lm.FG4W4, lm.FG4LP, nil); err != nil {
		return nil, fmt.Errorf("read 4-grams: %w", err)
	}
	if err := readSoACSR8(br, V, lm.BBiOff, lm.BBiW, lm.BBiLP, nil); err != nil {
		return nil, fmt.Errorf("read backward bigrams: %w", err)
	}
	if err := readSoACSR8(br, BB, lm.BTriOff, lm.BTriW, lm.BTriLP, nil); err != nil {
		return nil, fmt.Errorf("read backward trigrams: %w", err)
	}
	if err := readSoACSR8(br, V, lm.SkipOff, lm.SkipW, lm.SkipLP, nil); err != nil {
		return nil, fmt.Errorf("read skip bigrams: %w", err)
	}

	return lm, nil
}

// readSoACSR8 loads a Structure-of-Arrays CSR8 table in minimal bulk reads.
func readSoACSR8(br *bufio.Reader, nRows uint32, off, dst []uint32, lp, bow []uint8) error {
	var pos uint32
	for i := uint32(0); i < nRows; i++ {
		off[i] = pos
		rc, err := binary.ReadUvarint(br)
		if err != nil {
			return err
		}
		pos += uint32(rc)
	}
	off[nRows] = pos

	for i := uint32(0); i < nRows; i++ {
		var prev uint32
		hi := off[i+1]
		for p := off[i]; p < hi; p++ {
			delta, err := binary.ReadUvarint(br)
			if err != nil {
				return err
			}
			prev += uint32(delta)
			dst[p] = prev
		}
	}
	if _, err := io.ReadFull(br, lp[:pos]); err != nil {
		return err
	}
	if bow != nil {
		if _, err := io.ReadFull(br, bow[:pos]); err != nil {
			return err
		}
	}
	return nil
}

// findInRow uses cache-friendly linear scan for short rows (<=16) and binary search otherwise.
func findInRow(off, dst []uint32, row, target uint32) (uint32, bool) {
	lo, hi := off[row], off[row+1]
	if hi-lo <= 16 {
		for i := lo; i < hi; i++ {
			v := dst[i]
			if v == target {
				return i, true
			}
			if v > target {
				return 0, false
			}
		}
		return 0, false
	}
	for lo < hi {
		mid := lo + (hi-lo)>>1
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

// UniLogProb returns the decoded unigram log-probability of id.
func (lm *LangModel) UniLogProb(id uint32) float64 {
	if id >= uint32(len(lm.UniLP)) {
		return -18.5
	}
	return lm.lpLUT[lm.UniLP[id]]
}

// ScoreBigram returns log P_fwd(w2 | w1).
func (lm *LangModel) ScoreBigram(w1, w2 uint32) float64 {
	if w2 >= uint32(len(lm.UniLP)) {
		return -18.5
	}
	if w1 == UnknownID || w1 >= uint32(len(lm.UniLP)) {
		return lm.lpLUT[lm.UniLP[w2]]
	}
	if bidx, ok := findInRow(lm.BiOff, lm.BiW2, w1, w2); ok {
		return lm.lpLUT[lm.BiLP[bidx]]
	}
	return lm.bowLUT[lm.UniBOW[w1]] + lm.lpLUT[lm.UniLP[w2]]
}

// ScoreTrigram returns log P_fwd(w3 | w1, w2).
func (lm *LangModel) ScoreTrigram(w1, w2, w3 uint32) float64 {
	if w3 >= uint32(len(lm.UniLP)) {
		return -18.5
	}
	if w1 != UnknownID && w2 != UnknownID {
		if bidx, ok := findInRow(lm.BiOff, lm.BiW2, w1, w2); ok {
			if tidx, ok3 := findInRow(lm.TriOff, lm.TriW3, bidx, w3); ok3 {
				return lm.lpLUT[lm.TriLP[tidx]]
			}
			return lm.bowLUT[lm.BiBOW[bidx]] + lm.ScoreBigram(w2, w3)
		}
	}
	return lm.ScoreBigram(w2, w3)
}

// Score4Gram returns log P_fwd(w4 | w1, w2, w3) with clean backoff (zero double-penalty).
func (lm *LangModel) Score4Gram(w1, w2, w3, w4 uint32) float64 {
	if w4 >= uint32(len(lm.UniLP)) {
		return -18.5
	}
	p3 := lm.ScoreTrigram(w2, w3, w4)
	if w1 != UnknownID && w2 != UnknownID && w3 != UnknownID {
		if bidx, ok := findInRow(lm.BiOff, lm.BiW2, w1, w2); ok {
			if tidx, ok3 := findInRow(lm.TriOff, lm.TriW3, bidx, w3); ok3 {
				if fidx, ok4 := findInRow(lm.FG4Off, lm.FG4W4, tidx, w4); ok4 {
					p4 := lm.lpLUT[lm.FG4LP[fidx]]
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
	if wCur >= uint32(len(lm.UniLP)) {
		return -18.5
	}
	if wNext == UnknownID || wNext >= uint32(len(lm.UniLP)) {
		return lm.lpLUT[lm.UniLP[wCur]]
	}
	if idx, ok := findInRow(lm.BBiOff, lm.BBiW, wNext, wCur); ok {
		return lm.lpLUT[lm.BBiLP[idx]]
	}
	return lm.bowLUT[lm.BwdBOW[wNext]] + lm.lpLUT[lm.UniLP[wCur]]
}

// ScoreBackwardTrigram returns log P_bwd(wCur | wNext2, wNext1) with clean backoff.
func (lm *LangModel) ScoreBackwardTrigram(wNext2, wNext1, wCur uint32) float64 {
	if wCur >= uint32(len(lm.UniLP)) {
		return -18.5
	}
	p2 := lm.ScoreBackwardBigram(wNext1, wCur)
	if wNext2 != UnknownID && wNext1 != UnknownID {
		if bidx, ok := findInRow(lm.BBiOff, lm.BBiW, wNext2, wNext1); ok {
			if tidx, ok3 := findInRow(lm.BTriOff, lm.BTriW, bidx, wCur); ok3 {
				p3 := lm.lpLUT[lm.BTriLP[tidx]]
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
	if wCur >= uint32(len(lm.UniLP)) {
		return -18.5
	}
	if wPrev2 == UnknownID || wPrev2 >= uint32(len(lm.UniLP)) {
		return lm.lpLUT[lm.UniLP[wCur]]
	}
	if idx, ok := findInRow(lm.SkipOff, lm.SkipW, wPrev2, wCur); ok {
		return lm.lpLUT[lm.SkipLP[idx]]
	}
	return lm.bowLUT[lm.SkipBOW[wPrev2]] + lm.lpLUT[lm.UniLP[wCur]]
}

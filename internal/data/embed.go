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

// LangModel holds the compact CSR Persian Unigram + Bigram + Trigram language model.
type LangModel struct {
	Vocab   []string
	WordID  map[string]uint32
	UniLP   []float32
	UniBOW  []float32
	BiOff   []uint32
	BiW2    []uint32
	BiLP    []float32
	BiBOW   []float32
	TriOff  []uint32
	TriW3   []uint32
	TriLP   []float32
}

// LoadLM decompresses and parses the embedded binary Persian trigram language model.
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
	var hdr [4]uint32
	if err := binary.Read(br, binary.LittleEndian, &hdr); err != nil {
		return nil, err
	}
	ver, V, B, T := hdr[0], hdr[1], hdr[2], hdr[3]
	if ver != 1 {
		return nil, fmt.Errorf("unsupported LM version %d", ver)
	}

	lm := &LangModel{
		Vocab:  make([]string, V),
		WordID: make(map[string]uint32, V),
		UniLP:  make([]float32, V),
		UniBOW: make([]float32, V),
		BiOff:  make([]uint32, V+1),
		BiW2:   make([]uint32, B),
		BiLP:   make([]float32, B),
		BiBOW:  make([]float32, B),
		TriOff: make([]uint32, B+1),
		TriW3:  make([]uint32, T),
		TriLP:  make([]float32, T),
	}

	var wbuf [256]byte
	var pair [4]byte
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
		if _, err := io.ReadFull(br, pair[:]); err != nil {
			return nil, err
		}
		lp := int16(binary.LittleEndian.Uint16(pair[0:2]))
		bow := int16(binary.LittleEndian.Uint16(pair[2:4]))
		lm.UniLP[i] = float32(lp) * 0.01
		lm.UniBOW[i] = float32(bow) * 0.01
	}

	var biPos uint32
	for i1 := uint32(0); i1 < V; i1++ {
		lm.BiOff[i1] = biPos
		rc, err := binary.ReadUvarint(br)
		if err != nil {
			return nil, err
		}
		var prev uint32
		for j := uint64(0); j < rc; j++ {
			delta, err := binary.ReadUvarint(br)
			if err != nil {
				return nil, err
			}
			prev += uint32(delta)
			if _, err := io.ReadFull(br, pair[:]); err != nil {
				return nil, err
			}
			lm.BiW2[biPos] = prev
			lm.BiLP[biPos] = float32(int16(binary.LittleEndian.Uint16(pair[0:2]))) * 0.01
			lm.BiBOW[biPos] = float32(int16(binary.LittleEndian.Uint16(pair[2:4]))) * 0.01
			biPos++
		}
	}
	lm.BiOff[V] = biPos

	var triPos uint32
	var two [2]byte
	for bidx := uint32(0); bidx < B; bidx++ {
		lm.TriOff[bidx] = triPos
		rc, err := binary.ReadUvarint(br)
		if err != nil {
			return nil, err
		}
		var prev uint32
		for j := uint64(0); j < rc; j++ {
			delta, err := binary.ReadUvarint(br)
			if err != nil {
				return nil, err
			}
			prev += uint32(delta)
			if _, err := io.ReadFull(br, two[:]); err != nil {
				return nil, err
			}
			lm.TriW3[triPos] = prev
			lm.TriLP[triPos] = float32(int16(binary.LittleEndian.Uint16(two[0:2]))) * 0.01
			triPos++
		}
	}
	lm.TriOff[B] = triPos

	return lm, nil
}

// FindBigram returns the CSR index of (w1, w2) if present.
func (lm *LangModel) FindBigram(w1, w2 uint32) (uint32, bool) {
	if w1 >= uint32(len(lm.Vocab)) || w2 >= uint32(len(lm.Vocab)) {
		return 0, false
	}
	lo, hi := lm.BiOff[w1], lm.BiOff[w1+1]
	for lo < hi {
		mid := lo + (hi-lo)/2
		v := lm.BiW2[mid]
		if v < w2 {
			lo = mid + 1
		} else if v > w2 {
			hi = mid
		} else {
			return mid, true
		}
	}
	return 0, false
}

// FindTrigram returns the log-prob of (w1, w2, w3) if present via bidx=(w1,w2).
func (lm *LangModel) FindTrigram(bidx, w3 uint32) (float64, bool) {
	if bidx >= uint32(len(lm.BiW2)) {
		return 0, false
	}
	lo, hi := lm.TriOff[bidx], lm.TriOff[bidx+1]
	for lo < hi {
		mid := lo + (hi-lo)/2
		v := lm.TriW3[mid]
		if v < w3 {
			lo = mid + 1
		} else if v > w3 {
			hi = mid
		} else {
			return float64(lm.TriLP[mid]), true
		}
	}
	return 0, false
}

// ScoreBigram returns log P(w2 | w1) with unigram backoff.
func (lm *LangModel) ScoreBigram(w1, w2 uint32) float64 {
	if w2 >= uint32(len(lm.Vocab)) {
		return -16.5
	}
	if w1 == UnknownID || w1 >= uint32(len(lm.Vocab)) {
		return float64(lm.UniLP[w2])
	}
	if bidx, ok := lm.FindBigram(w1, w2); ok {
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
		if bidx, ok := lm.FindBigram(w1, w2); ok {
			if lp, ok3 := lm.FindTrigram(bidx, w3); ok3 {
				return lp
			}
			return float64(lm.BiBOW[bidx]) + lm.ScoreBigram(w2, w3)
		}
	}
	return lm.ScoreBigram(w2, w3)
}

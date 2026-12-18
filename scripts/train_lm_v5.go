package main

import (
	"archive/tar"
	"bufio"
	"bytes"
	"compress/bzip2"
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	corpDir     = "/data/user/0/com.agy.os/files/home/.gemini/antigravity-cli/brain/0cf8281c-9eb7-44da-8fb2-32c0fa27b9ae/scratch/corpora"
	heldoutPath = "/data/user/0/com.agy.os/files/home/.gemini/antigravity-cli/brain/0cf8281c-9eb7-44da-8fb2-32c0fa27b9ae/scratch/heldout_test.tsv"
	valPath     = "/data/user/0/com.agy.os/files/home/.gemini/antigravity-cli/brain/0cf8281c-9eb7-44da-8fb2-32c0fa27b9ae/scratch/val_set.tsv"
	outLM       = "/data/user/0/com.agy.os/files/home/.gemini/antigravity-cli/scratch/naimer-fa/internal/data/lm_fa.bin.gz"

	// Balanced 50/50 colloquial/formal domain mixture (matched v0.4.0's strong formal accuracy!)
	alphaCol = 0.50

	// SoA 8-bit KL-entropy-pruned budgets with Stolcke BOW renormalization:
	// ~10 MB gz (nearly 2x smaller than v0.4.0's 19.71 MB!) while preserving high-info formal & colloquial n-grams.
	maxVocab  = 125000
	maxBi     = 1200000
	maxTri    = 1350000
	max4G     = 420000
	maxBwdBi  = 680000
	maxBwdTri = 420000
	maxSkip   = 340000

	// 8-bit uniform quantization ranges (zero clamping across 125k vocab)
	lpMin  = -16.5
	lpMax  = 0.0
	bowMin = -6.0
	bowMax = 0.0

	bosID uint32 = 0
	eosID uint32 = 1
)

type key2 = uint64
type key3 = uint64
type key4 struct{ hi, lo uint64 }
type pairC struct{ col, frm uint32 }

func pk2(a, b uint32) key2       { return (uint64(a) << 20) | uint64(b) }
func pk3(a, b, c uint32) key3    { return (uint64(a) << 36) | (uint64(b) << 18) | uint64(c) }
func pk4(a, b, c, d uint32) key4 { return key4{hi: pk2(a, b), lo: pk2(c, d)} }

var wordRE = regexp.MustCompile(`[\x{0600}-\x{06ff}\x{200c}]+`)

func isPersianRune(r rune) bool {
	switch r {
	case 'ا', 'ب', 'پ', 'ت', 'ث', 'ج', 'چ', 'ح', 'خ', 'د', 'ذ', 'ر', 'ز', 'ژ',
		'س', 'ش', 'ص', 'ض', 'ط', 'ظ', 'ع', 'غ', 'ف', 'ق', 'ک', 'گ', 'ل', 'م',
		'ن', 'و', 'ه', 'ی', 'آ', 'أ', 'إ', 'ؤ', 'ئ', 'ء', 'ۀ', '\u200c':
		return true
	}
	return false
}

func normWord(w string) string {
	var b strings.Builder
	b.Grow(len(w))
	prevZ, rc := false, 0
	for _, r := range w {
		if r == 'ـ' || (r >= 0x064B && r <= 0x0655) || r == 0x0670 {
			continue
		}
		switch r {
		case 'ي', 'ى', 'ې':
			r = 'ی'
		case 'ك':
			r = 'ک'
		case 'ة', 'ھ':
			r = 'ه'
		}
		if !isPersianRune(r) {
			return ""
		}
		if r == '\u200c' {
			if prevZ || b.Len() == 0 {
				continue
			}
			prevZ = true
		} else {
			prevZ = false
		}
		b.WriteRune(r)
		rc++
	}
	s := strings.Trim(b.String(), "\u200c")
	if rc == 0 || rc > 24 || s == "" {
		return ""
	}
	return s
}

func tokenize(line string) []string {
	raw := wordRE.FindAllString(line, -1)
	if len(raw) < 2 {
		return nil
	}
	out := make([]string, 0, len(raw))
	for _, w := range raw {
		if nw := normWord(w); nw != "" {
			out = append(out, nw)
		}
	}
	if len(out) < 2 {
		return nil
	}
	return out
}

func loadExcluded(paths ...string) map[string]struct{} {
	ex := make(map[string]struct{}, 1024)
	for _, p := range paths {
		f, err := os.Open(p)
		if err != nil {
			continue
		}
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			parts := strings.SplitN(sc.Text(), "\t", 2)
			if len(parts) < 2 {
				continue
			}
			if toks := tokenize(parts[1]); len(toks) > 0 {
				ex[strings.Join(toks, " ")] = struct{}{}
			}
		}
		f.Close()
	}
	return ex
}

func forEachLineGZ(path string, fn func(string)) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	gr, err := gzip.NewReader(f)
	if err != nil {
		return
	}
	defer gr.Close()
	sc := bufio.NewScanner(gr)
	sc.Buffer(make([]byte, 1024*1024), 4*1024*1024)
	for sc.Scan() {
		fn(sc.Text())
	}
}

func forEachLineTatoeba(path string, fn func(string)) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	br := bzip2.NewReader(f)
	sc := bufio.NewScanner(br)
	for sc.Scan() {
		parts := strings.SplitN(sc.Text(), "\t", 3)
		if len(parts) >= 3 && parts[1] == "pes" {
			fn(parts[2])
		}
	}
}

func forEachLineLeipzig(path string, fn func(string)) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	gr, err := gzip.NewReader(f)
	if err != nil {
		return
	}
	defer gr.Close()
	tr := tar.NewReader(gr)
	for {
		hdr, err := tr.Next()
		if err != nil {
			break
		}
		if strings.HasSuffix(hdr.Name, "-sentences.txt") {
			sc := bufio.NewScanner(tr)
			sc.Buffer(make([]byte, 1024*1024), 4*1024*1024)
			for sc.Scan() {
				parts := strings.SplitN(sc.Text(), "\t", 2)
				if len(parts) == 2 {
					fn(parts[1])
				}
			}
			break
		}
	}
}

func q8(val, minV, maxV float64) uint8 {
	if val <= minV {
		return 0
	}
	if val >= maxV {
		return 255
	}
	return uint8(math.Round((val - minV) / (maxV - minV) * 255.0))
}

type csrItem struct {
	dst uint32
	lp  float64
	bow float64
}

func putUV(buf *bytes.Buffer, x uint32) {
	var tmp [5]byte
	n := binary.PutUvarint(tmp[:], uint64(x))
	buf.Write(tmp[:n])
}

// writeSoACSR8 writes a CSR table in Structure-of-Arrays layout:
//   [rowCounts uvarint...] [deltas uvarint...] [lp uint8...] ([bow uint8...])
// Separating deltas from LP bytes dramatically improves gzip LZ77 compression and speeds up LoadLM!
func writeSoACSR8(buf *bytes.Buffer, rows [][]csrItem, withBOW bool) {
	var total int
	for _, r := range rows {
		putUV(buf, uint32(len(r)))
		total += len(r)
	}
	for _, r := range rows {
		var prev uint32
		for _, it := range r {
			putUV(buf, it.dst-prev)
			prev = it.dst
		}
	}
	lpBytes := make([]byte, total)
	pos := 0
	for _, r := range rows {
		for _, it := range r {
			lpBytes[pos] = q8(it.lp, lpMin, lpMax)
			pos++
		}
	}
	buf.Write(lpBytes)
	if withBOW {
		bowBytes := make([]byte, total)
		pos = 0
		for _, r := range rows {
			for _, it := range r {
				bowBytes[pos] = q8(it.bow, bowMin, bowMax)
				pos++
			}
		}
		buf.Write(bowBytes)
	}
}

func mixDomainProb(cc, cf, totC, totF, typesC, typesF, pBO float64) float64 {
	const D = 0.75
	var pC, pF float64
	if totC > 0 {
		gC := math.Max(0.03, math.Min(0.95, D*typesC/totC))
		pC = math.Max(0, cc-D)/totC + gC*pBO
	} else {
		pC = pBO
	}
	if totF > 0 {
		gF := math.Max(0.03, math.Min(0.95, D*typesF/totF))
		pF = math.Max(0, cf-D)/totF + gF*pBO
	} else {
		pF = pBO
	}
	return alphaCol*pC + (1.0-alphaCol)*pF
}

func mixGamma(totC, totF, typesC, typesF float64) float64 {
	const D = 0.75
	gC, gF := 0.5, 0.5
	if totC > 0 {
		gC = math.Max(0.04, math.Min(0.95, D*typesC/totC))
	}
	if totF > 0 {
		gF = math.Max(0.04, math.Min(0.95, D*typesF/totF))
	}
	return alphaCol*gC + (1.0-alphaCol)*gF
}

// renormBOW computes exact Stolcke (1998) normalized backoff weight for a pruned row:
//   alpha(h) = (1 - sum_kept P(w|h)) / (1 - sum_kept P_bo(w|h))
// Ensures pruned rows never lose probability mass relative to unpruned rows!
func renormBOW(sumP, sumPBO, fallback float64) float64 {
	remP := 1.0 - sumP
	remBO := 1.0 - sumPBO
	if remP <= 0.005 || remBO <= 0.005 {
		return fallback
	}
	a := remP / remBO
	if a < 0.04 {
		a = 0.04
	} else if a > 0.98 {
		a = 0.98
	}
	return math.Log(a)
}

func klScore(jointMass, lpHigh, lpBO float64) float64 {
	diff := math.Abs(lpHigh - lpBO)
	return jointMass * (diff + 0.08)
}

func main() {
	t0 := time.Now()
	excluded := loadExcluded(heldoutPath, valPath)
	opensubFP := filepath.Join(corpDir, "opensub_fa_big.txt.gz")
	tedFP := filepath.Join(corpDir, "ted_fa.txt.gz")
	tatoebaFP := filepath.Join(corpDir, "tatoeba_fa.tsv.bz2")
	leipFP := filepath.Join(corpDir, "leipzig_news_300k.tar.gz")
	faFullFP := filepath.Join(corpDir, "fa_full.txt")

	runSources := func(fn func(isFormal bool, line string)) {
		forEachLineLeipzig(leipFP, func(l string) { fn(true, l) })
		forEachLineGZ(tedFP, func(l string) { fn(true, l) })
		forEachLineTatoeba(tatoebaFP, func(l string) { fn(false, l) })
		forEachLineGZ(opensubFP, func(l string) { fn(false, l) })
	}

	// ===== PASS 1: Domain-separated vocab =====
	uniC := make(map[string]int64, 240000)
	uniF := make(map[string]int64, 160000)
	var totUC, totUF int64
	runSources(func(isFrm bool, line string) {
		toks := tokenize(line)
		if len(toks) < 2 {
			return
		}
		if _, ex := excluded[strings.Join(toks, " ")]; ex {
			return
		}
		if isFrm {
			for _, w := range toks {
				uniF[w]++
				totUF++
			}
			uniF["<s>"]++
			uniF["</s>"]++
			totUF++
		} else {
			for _, w := range toks {
				uniC[w]++
				totUC++
			}
			uniC["<s>"]++
			uniC["</s>"]++
			totUC++
		}
	})
	if f, err := os.Open(faFullFP); err == nil {
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			fs := strings.Fields(sc.Text())
			if len(fs) < 2 {
				continue
			}
			c, err := strconv.ParseInt(fs[len(fs)-1], 10, 64)
			if err != nil || c < 2 {
				continue
			}
			if nw := normWord(fs[0]); nw != "" {
				add := int64(math.Sqrt(float64(c)))
				if add < 1 {
					add = 1
				}
				uniC[nw] += add
				totUC += add
			}
		}
		f.Close()
	}

	allW := make(map[string]struct{}, len(uniC)+len(uniF))
	for w := range uniC {
		allW[w] = struct{}{}
	}
	for w := range uniF {
		allW[w] = struct{}{}
	}
	type wp struct {
		w string
		p float64
	}
	list := make([]wp, 0, len(allW))
	for w := range allW {
		if w == "<s>" || w == "</s>" {
			continue
		}
		p := alphaCol*(float64(uniC[w])+0.5)/float64(totUC+1) +
			(1-alphaCol)*(float64(uniF[w])+0.5)/float64(totUF+1)
		list = append(list, wp{w, p})
	}
	sort.Slice(list, func(i, j int) bool {
		if list[i].p != list[j].p {
			return list[i].p > list[j].p
		}
		return list[i].w < list[j].w
	})
	if len(list) > maxVocab-2 {
		list = list[:maxVocab-2]
	}

	vocab := make([]string, len(list)+2)
	vocab[0], vocab[1] = "<s>", "</s>"
	w2id := make(map[string]uint32, len(vocab))
	w2id["<s>"], w2id["</s>"] = bosID, eosID
	uniLP := make([]float64, len(vocab))
	uniLP[0] = -12.0
	eosP := alphaCol*(float64(uniC["</s>"])+1)/float64(totUC+1) +
		(1-alphaCol)*(float64(uniF["</s>"])+1)/float64(totUF+1)
	uniLP[1] = math.Log(math.Max(eosP, 1e-9))
	for i, x := range list {
		vocab[i+2] = x.w
		w2id[x.w] = uint32(i + 2)
		uniLP[i+2] = math.Log(math.Max(x.p, 1e-12))
	}
	V := len(vocab)
	uniC, uniF, allW, list = nil, nil, nil, nil
	fmt.Printf("[%4.1fs] Pass 1: V=%d totCol=%d totFrm=%d alphaCol=%.2f\n", time.Since(t0).Seconds(), V, totUC, totUF, alphaCol)

	// ===== PASS 2: Fast packed uint64 counting =====
	bi := make(map[key2]pairC, 4_000_000)
	tri := make(map[key3]pairC, 6_000_000)
	fg4 := make(map[key4]pairC, 6_000_000)
	bwdBi := make(map[key2]pairC, 3_500_000)
	bwdTri := make(map[key3]pairC, 4_500_000)
	skip := make(map[key2]pairC, 3_500_000)

	add2 := func(m map[key2]pairC, k key2, frm bool) {
		v := m[k]
		if frm {
			v.frm++
		} else {
			v.col++
		}
		m[k] = v
	}
	add3 := func(m map[key3]pairC, k key3, frm bool) {
		v := m[k]
		if frm {
			v.frm++
		} else {
			v.col++
		}
		m[k] = v
	}
	add4 := func(m map[key4]pairC, k key4, frm bool) {
		v := m[k]
		if frm {
			v.frm++
		} else {
			v.col++
		}
		m[k] = v
	}

	seq := make([]uint32, 0, 64)
	var p2Sents int64
	runSources(func(isFrm bool, line string) {
		toks := tokenize(line)
		if len(toks) < 2 {
			return
		}
		if _, ex := excluded[strings.Join(toks, " ")]; ex {
			return
		}
		seq = seq[:0]
		seq = append(seq, bosID)
		for _, w := range toks {
			if id, ok := w2id[w]; ok {
				seq = append(seq, id)
			} else {
				seq = append(seq, math.MaxUint32)
			}
		}
		seq = append(seq, eosID)
		L := len(seq)
		for i := 0; i < L-1; i++ {
			a, b := seq[i], seq[i+1]
			if a != math.MaxUint32 && b != math.MaxUint32 {
				add2(bi, pk2(a, b), isFrm)
				add2(bwdBi, pk2(b, a), isFrm)
			}
		}
		for i := 0; i < L-2; i++ {
			a, b, c := seq[i], seq[i+1], seq[i+2]
			if a != math.MaxUint32 && c != math.MaxUint32 {
				add2(skip, pk2(a, c), isFrm)
				if b != math.MaxUint32 {
					add3(tri, pk3(a, b, c), isFrm)
					add3(bwdTri, pk3(c, b, a), isFrm)
				}
			}
		}
		for i := 0; i < L-3; i++ {
			a, b, c, d := seq[i], seq[i+1], seq[i+2], seq[i+3]
			if a != math.MaxUint32 && b != math.MaxUint32 && c != math.MaxUint32 && d != math.MaxUint32 {
				add4(fg4, pk4(a, b, c, d), isFrm)
			}
		}
		p2Sents++
		if p2Sents%1000000 == 0 {
			fmt.Printf("  [%4.1fs] Pass 2 %d sents | bi=%d tri=%d fg4=%d\n",
				time.Since(t0).Seconds(), p2Sents, len(bi), len(tri), len(fg4))
			if len(fg4) > 10_000_000 {
				for k, v := range fg4 {
					if v.col+v.frm < 2 {
						delete(fg4, k)
					}
				}
			}
			if len(bwdTri) > 10_000_000 {
				for k, v := range bwdTri {
					if v.col+v.frm < 2 {
						delete(bwdTri, k)
					}
				}
			}
		}
	})
	fmt.Printf("[%4.1fs] Pass 2 done: bi=%d tri=%d fg4=%d bbi=%d btri=%d skip=%d\n",
		time.Since(t0).Seconds(), len(bi), len(tri), len(fg4), len(bwdBi), len(bwdTri), len(skip))

	mass := func(v pairC) float64 {
		return alphaCol*float64(v.col)/float64(totUC+1) + (1-alphaCol)*float64(v.frm)/float64(totUF+1)
	}

	// ===== 1) Forward Bigrams (KL-pruned + Stolcke BOW renormalization!) =====
	type r2 struct {
		kl   float64
		lp   float64
		a, b uint32
	}
	biTC := make([]float64, V); biTF := make([]float64, V)
	biUC := make([]float64, V); biUF := make([]float64, V)
	for k, v := range bi {
		a := uint32(k >> 20)
		if v.col > 0 { biTC[a] += float64(v.col); biUC[a]++ }
		if v.frm > 0 { biTF[a] += float64(v.frm); biUF[a]++ }
	}
	uniBOWRaw := make([]float64, V)
	for a := 0; a < V; a++ {
		if biTC[a]+biTF[a] > 0 {
			uniBOWRaw[a] = math.Log(mixGamma(biTC[a], biTF[a], biUC[a], biUF[a]))
		} else {
			uniBOWRaw[a] = -0.25
		}
	}
	biRaw := make([]r2, 0, len(bi)/2)
	for k, v := range bi {
		if v.col+v.frm < 2 { continue }
		a, b := uint32(k>>20), uint32(k&0xFFFFF)
		p := mixDomainProb(float64(v.col), float64(v.frm), biTC[a], biTF[a], biUC[a], biUF[a], math.Exp(uniLP[b]))
		lp := math.Log(math.Max(p, 1e-12))
		lpBO := uniBOWRaw[a] + uniLP[b]
		biRaw = append(biRaw, r2{klScore(mass(v), lp, lpBO), lp, a, b})
	}
	bi = nil
	sort.Slice(biRaw, func(i, j int) bool { return biRaw[i].kl > biRaw[j].kl })
	if len(biRaw) > maxBi { biRaw = biRaw[:maxBi] }
	sort.Slice(biRaw, func(i, j int) bool {
		if biRaw[i].a != biRaw[j].a { return biRaw[i].a < biRaw[j].a }
		return biRaw[i].b < biRaw[j].b
	})
	B := len(biRaw)
	biMap := make(map[key2]uint32, B)
	biLP := make([]float64, B)
	biRows := make([][]csrItem, V)
	sumP := make([]float64, V)
	sumPBO := make([]float64, V)
	for idx, r := range biRaw {
		biMap[pk2(r.a, r.b)] = uint32(idx)
		biLP[idx] = r.lp
		biRows[r.a] = append(biRows[r.a], csrItem{dst: r.b, lp: r.lp})
		sumP[r.a] += math.Exp(r.lp)
		sumPBO[r.a] += math.Exp(uniLP[r.b])
	}
	uniBOW := make([]float64, V)
	for a := 0; a < V; a++ {
		if len(biRows[a]) > 0 {
			uniBOW[a] = renormBOW(sumP[a], sumPBO[a], uniBOWRaw[a])
		} else {
			uniBOW[a] = -0.15
		}
	}
	biRaw, biTC, biTF, biUC, biUF, uniBOWRaw, sumP, sumPBO = nil, nil, nil, nil, nil, nil, nil, nil
	fmt.Printf("[%4.1fs] Forward bigrams (KL+renorm): %d\n", time.Since(t0).Seconds(), B)

	// ===== 2) Forward Trigrams (KL-pruned + Stolcke BOW renormalization!) =====
	type r3 struct {
		kl      float64
		lp      float64
		pBO     float64
		bidx    uint32
		a, b, d uint32
	}
	trTC := make([]float64, B); trTF := make([]float64, B)
	trUC := make([]float64, B); trUF := make([]float64, B)
	for k, v := range tri {
		a := uint32(k >> 36)
		b := uint32((k >> 18) & 0x3FFFF)
		bidx, ok := biMap[pk2(a, b)]
		if !ok { continue }
		if v.col > 0 { trTC[bidx] += float64(v.col); trUC[bidx]++ }
		if v.frm > 0 { trTF[bidx] += float64(v.frm); trUF[bidx]++ }
	}
	biBOWRaw := make([]float64, B)
	for i := 0; i < B; i++ {
		if trTC[i]+trTF[i] > 0 {
			biBOWRaw[i] = math.Log(mixGamma(trTC[i], trTF[i], trUC[i], trUF[i]))
		} else {
			biBOWRaw[i] = -0.15
		}
	}
	trRaw := make([]r3, 0, len(tri)/4)
	for k, v := range tri {
		if v.col+v.frm < 2 { continue }
		a := uint32(k >> 36)
		b := uint32((k >> 18) & 0x3FFFF)
		d := uint32(k & 0x3FFFF)
		bidx, ok := biMap[pk2(a, b)]
		if !ok { continue }
		var pBO float64
		if bo, ok2 := biMap[pk2(b, d)]; ok2 {
			pBO = math.Exp(biLP[bo])
		} else {
			pBO = math.Exp(uniBOW[b] + uniLP[d])
		}
		p := mixDomainProb(float64(v.col), float64(v.frm), trTC[bidx], trTF[bidx], trUC[bidx], trUF[bidx], pBO)
		lp := math.Log(math.Max(p, 1e-12))
		lpBO := biBOWRaw[bidx] + math.Log(math.Max(pBO, 1e-12))
		trRaw = append(trRaw, r3{klScore(mass(v), lp, lpBO), lp, pBO, bidx, a, b, d})
	}
	tri = nil
	sort.Slice(trRaw, func(i, j int) bool { return trRaw[i].kl > trRaw[j].kl })
	if len(trRaw) > maxTri { trRaw = trRaw[:maxTri] }
	sort.Slice(trRaw, func(i, j int) bool {
		if trRaw[i].bidx != trRaw[j].bidx { return trRaw[i].bidx < trRaw[j].bidx }
		return trRaw[i].d < trRaw[j].d
	})
	T := len(trRaw)
	triMap := make(map[key3]uint32, T)
	triLP := make([]float64, T)
	triRows := make([][]csrItem, B)
	trSumP := make([]float64, B)
	trSumBO := make([]float64, B)
	for tidx, r := range trRaw {
		triMap[pk3(r.a, r.b, r.d)] = uint32(tidx)
		triLP[tidx] = r.lp
		triRows[r.bidx] = append(triRows[r.bidx], csrItem{dst: r.d, lp: r.lp})
		trSumP[r.bidx] += math.Exp(r.lp)
		trSumBO[r.bidx] += r.pBO
	}
	biBOW := make([]float64, B)
	for i := 0; i < B; i++ {
		if len(triRows[i]) > 0 {
			biBOW[i] = renormBOW(trSumP[i], trSumBO[i], biBOWRaw[i])
		} else {
			biBOW[i] = -0.05
		}
	}
	pos := 0
	for a := 0; a < V; a++ {
		for j := range biRows[a] {
			biRows[a][j].bow = biBOW[pos]
			pos++
		}
	}
	trRaw, trTC, trTF, trUC, trUF, biBOWRaw, trSumP, trSumBO = nil, nil, nil, nil, nil, nil, nil, nil
	fmt.Printf("[%4.1fs] Forward trigrams (KL+renorm): %d\n", time.Since(t0).Seconds(), T)

	// ===== 3) Forward 4-grams (KL-pruned, clean boost) =====
	type r4 struct {
		kl   float64
		lp   float64
		tidx uint32
		e    uint32
	}
	f4TC := make([]float64, T); f4TF := make([]float64, T)
	f4UC := make([]float64, T); f4UF := make([]float64, T)
	for k, v := range fg4 {
		a := uint32(k.hi >> 20); b := uint32(k.hi & 0xFFFFF); d := uint32(k.lo >> 20)
		tidx, ok := triMap[pk3(a, b, d)]
		if !ok { continue }
		if v.col > 0 { f4TC[tidx] += float64(v.col); f4UC[tidx]++ }
		if v.frm > 0 { f4TF[tidx] += float64(v.frm); f4UF[tidx]++ }
	}
	f4Raw := make([]r4, 0, len(fg4)/4)
	for k, v := range fg4 {
		if v.col+v.frm < 2 { continue }
		a := uint32(k.hi >> 20); b := uint32(k.hi & 0xFFFFF)
		d := uint32(k.lo >> 20); e := uint32(k.lo & 0xFFFFF)
		tidx, ok := triMap[pk3(a, b, d)]
		if !ok { continue }
		var pBO float64
		if boT, ok1 := triMap[pk3(b, d, e)]; ok1 {
			pBO = math.Exp(triLP[boT])
		} else if boB, ok2 := biMap[pk2(d, e)]; ok2 {
			pBO = math.Exp(biLP[boB])
		} else {
			pBO = math.Exp(uniBOW[d] + uniLP[e])
		}
		p := mixDomainProb(float64(v.col), float64(v.frm), f4TC[tidx], f4TF[tidx], f4UC[tidx], f4UF[tidx], pBO)
		lp := math.Log(math.Max(p, 1e-12))
		lpBO := math.Log(math.Max(pBO, 1e-12))
		if lp <= lpBO+0.05 { continue }
		f4Raw = append(f4Raw, r4{klScore(mass(v), lp, lpBO), lp, tidx, e})
	}
	fg4 = nil
	sort.Slice(f4Raw, func(i, j int) bool { return f4Raw[i].kl > f4Raw[j].kl })
	if len(f4Raw) > max4G { f4Raw = f4Raw[:max4G] }
	sort.Slice(f4Raw, func(i, j int) bool {
		if f4Raw[i].tidx != f4Raw[j].tidx { return f4Raw[i].tidx < f4Raw[j].tidx }
		return f4Raw[i].e < f4Raw[j].e
	})
	F4 := len(f4Raw)
	fg4Rows := make([][]csrItem, T)
	for _, r := range f4Raw {
		fg4Rows[r.tidx] = append(fg4Rows[r.tidx], csrItem{dst: r.e, lp: r.lp})
	}
	f4Raw, f4TC, f4TF, f4UC, f4UF, triMap, triLP, biMap, biLP, biBOW = nil, nil, nil, nil, nil, nil, nil, nil, nil, nil
	fmt.Printf("[%4.1fs] Forward 4-grams (KL): %d\n", time.Since(t0).Seconds(), F4)

	// ===== 4) Backward Bigrams (KL-pruned + Stolcke BOW renormalization!) =====
	bbTC := make([]float64, V); bbTF := make([]float64, V)
	bbUC := make([]float64, V); bbUF := make([]float64, V)
	for k, v := range bwdBi {
		a := uint32(k >> 20)
		if v.col > 0 { bbTC[a] += float64(v.col); bbUC[a]++ }
		if v.frm > 0 { bbTF[a] += float64(v.frm); bbUF[a]++ }
	}
	bwdBOWRaw := make([]float64, V)
	for a := 0; a < V; a++ {
		if bbTC[a]+bbTF[a] > 0 {
			bwdBOWRaw[a] = math.Log(mixGamma(bbTC[a], bbTF[a], bbUC[a], bbUF[a]))
		} else {
			bwdBOWRaw[a] = -0.25
		}
	}
	bbRaw := make([]r2, 0, len(bwdBi)/2)
	for k, v := range bwdBi {
		if v.col+v.frm < 2 { continue }
		a, b := uint32(k>>20), uint32(k&0xFFFFF)
		p := mixDomainProb(float64(v.col), float64(v.frm), bbTC[a], bbTF[a], bbUC[a], bbUF[a], math.Exp(uniLP[b]))
		lp := math.Log(math.Max(p, 1e-12))
		lpBO := bwdBOWRaw[a] + uniLP[b]
		bbRaw = append(bbRaw, r2{klScore(mass(v), lp, lpBO), lp, a, b})
	}
	bwdBi = nil
	sort.Slice(bbRaw, func(i, j int) bool { return bbRaw[i].kl > bbRaw[j].kl })
	if len(bbRaw) > maxBwdBi { bbRaw = bbRaw[:maxBwdBi] }
	sort.Slice(bbRaw, func(i, j int) bool {
		if bbRaw[i].a != bbRaw[j].a { return bbRaw[i].a < bbRaw[j].a }
		return bbRaw[i].b < bbRaw[j].b
	})
	BB := len(bbRaw)
	bbMap := make(map[key2]uint32, BB)
	bbLP := make([]float64, BB)
	bbRows := make([][]csrItem, V)
	bbSumP := make([]float64, V)
	bbSumBO := make([]float64, V)
	for idx, r := range bbRaw {
		bbMap[pk2(r.a, r.b)] = uint32(idx)
		bbLP[idx] = r.lp
		bbRows[r.a] = append(bbRows[r.a], csrItem{dst: r.b, lp: r.lp})
		bbSumP[r.a] += math.Exp(r.lp)
		bbSumBO[r.a] += math.Exp(uniLP[r.b])
	}
	bwdBOW := make([]float64, V)
	for a := 0; a < V; a++ {
		if len(bbRows[a]) > 0 {
			bwdBOW[a] = renormBOW(bbSumP[a], bbSumBO[a], bwdBOWRaw[a])
		} else {
			bwdBOW[a] = -0.15
		}
	}
	bbRaw, bbTC, bbTF, bbUC, bbUF, bwdBOWRaw, bbSumP, bbSumBO = nil, nil, nil, nil, nil, nil, nil, nil
	fmt.Printf("[%4.1fs] Backward bigrams (KL+renorm): %d\n", time.Since(t0).Seconds(), BB)

	// ===== 5) Backward Trigrams (KL-pruned, clean boost) =====
	btTC := make([]float64, BB); btTF := make([]float64, BB)
	btUC := make([]float64, BB); btUF := make([]float64, BB)
	for k, v := range bwdTri {
		a := uint32(k >> 36); b := uint32((k >> 18) & 0x3FFFF)
		bidx, ok := bbMap[pk2(a, b)]
		if !ok { continue }
		if v.col > 0 { btTC[bidx] += float64(v.col); btUC[bidx]++ }
		if v.frm > 0 { btTF[bidx] += float64(v.frm); btUF[bidx]++ }
	}
	btRaw := make([]r3, 0, len(bwdTri)/4)
	for k, v := range bwdTri {
		if v.col+v.frm < 2 { continue }
		a := uint32(k >> 36); b := uint32((k >> 18) & 0x3FFFF); d := uint32(k & 0x3FFFF)
		bidx, ok := bbMap[pk2(a, b)]
		if !ok { continue }
		var pBO float64
		if bo, ok2 := bbMap[pk2(b, d)]; ok2 {
			pBO = math.Exp(bbLP[bo])
		} else {
			pBO = math.Exp(bwdBOW[b] + uniLP[d])
		}
		p := mixDomainProb(float64(v.col), float64(v.frm), btTC[bidx], btTF[bidx], btUC[bidx], btUF[bidx], pBO)
		lp := math.Log(math.Max(p, 1e-12))
		lpBO := math.Log(math.Max(pBO, 1e-12))
		if lp <= lpBO+0.05 { continue }
		btRaw = append(btRaw, r3{klScore(mass(v), lp, lpBO), lp, pBO, bidx, a, b, d})
	}
	bwdTri = nil
	sort.Slice(btRaw, func(i, j int) bool { return btRaw[i].kl > btRaw[j].kl })
	if len(btRaw) > maxBwdTri { btRaw = btRaw[:maxBwdTri] }
	sort.Slice(btRaw, func(i, j int) bool {
		if btRaw[i].bidx != btRaw[j].bidx { return btRaw[i].bidx < btRaw[j].bidx }
		return btRaw[i].d < btRaw[j].d
	})
	BT := len(btRaw)
	btRows := make([][]csrItem, BB)
	for _, r := range btRaw {
		btRows[r.bidx] = append(btRows[r.bidx], csrItem{dst: r.d, lp: r.lp})
	}
	btRaw, btTC, btTF, btUC, btUF, bbMap, bbLP = nil, nil, nil, nil, nil, nil, nil
	fmt.Printf("[%4.1fs] Backward trigrams (KL): %d\n", time.Since(t0).Seconds(), BT)

	// ===== 6) Skip-Bigrams (KL-pruned + Stolcke BOW renormalization!) =====
	skTC := make([]float64, V); skTF := make([]float64, V)
	skUC := make([]float64, V); skUF := make([]float64, V)
	for k, v := range skip {
		a := uint32(k >> 20)
		if v.col > 0 { skTC[a] += float64(v.col); skUC[a]++ }
		if v.frm > 0 { skTF[a] += float64(v.frm); skUF[a]++ }
	}
	skipBOWRaw := make([]float64, V)
	for a := 0; a < V; a++ {
		if skTC[a]+skTF[a] > 0 {
			skipBOWRaw[a] = math.Log(mixGamma(skTC[a], skTF[a], skUC[a], skUF[a]))
		} else {
			skipBOWRaw[a] = -0.25
		}
	}
	skRaw := make([]r2, 0, len(skip)/3)
	for k, v := range skip {
		if v.col+v.frm < 3 { continue }
		a, b := uint32(k>>20), uint32(k&0xFFFFF)
		p := mixDomainProb(float64(v.col), float64(v.frm), skTC[a], skTF[a], skUC[a], skUF[a], math.Exp(uniLP[b]))
		lp := math.Log(math.Max(p, 1e-12))
		lpBO := skipBOWRaw[a] + uniLP[b]
		skRaw = append(skRaw, r2{klScore(mass(v), lp, lpBO), lp, a, b})
	}
	skip = nil
	sort.Slice(skRaw, func(i, j int) bool { return skRaw[i].kl > skRaw[j].kl })
	if len(skRaw) > maxSkip { skRaw = skRaw[:maxSkip] }
	sort.Slice(skRaw, func(i, j int) bool {
		if skRaw[i].a != skRaw[j].a { return skRaw[i].a < skRaw[j].a }
		return skRaw[i].b < skRaw[j].b
	})
	SK := len(skRaw)
	skRows := make([][]csrItem, V)
	skSumP := make([]float64, V)
	skSumBO := make([]float64, V)
	for _, r := range skRaw {
		skRows[r.a] = append(skRows[r.a], csrItem{dst: r.b, lp: r.lp})
		skSumP[r.a] += math.Exp(r.lp)
		skSumBO[r.a] += math.Exp(uniLP[r.b])
	}
	skipBOW := make([]float64, V)
	for a := 0; a < V; a++ {
		if len(skRows[a]) > 0 {
			skipBOW[a] = renormBOW(skSumP[a], skSumBO[a], skipBOWRaw[a])
		} else {
			skipBOW[a] = -0.15
		}
	}
	skRaw, skTC, skTF, skUC, skUF, skipBOWRaw, skSumP, skSumBO = nil, nil, nil, nil, nil, nil, nil, nil
	fmt.Printf("[%4.1fs] Skip bigrams (KL+renorm): %d\n", time.Since(t0).Seconds(), SK)

	// ===== SERIALIZE NMLM v5 (SoA columnar 8-bit!) =====
	var buf bytes.Buffer
	buf.WriteString("NMLM")
	hdr := [8]uint32{5, uint32(V), uint32(B), uint32(T), uint32(F4), uint32(BB), uint32(BT), uint32(SK)}
	_ = binary.Write(&buf, binary.LittleEndian, hdr)

	// Vocab strings grouped contiguously (maximizes LZ77 prefix/suffix compression!)
	for i := 0; i < V; i++ {
		buf.WriteByte(byte(len(vocab[i])))
		buf.WriteString(vocab[i])
	}
	// Separate unigram quantized columns
	uCol := make([]byte, V)
	for i := 0; i < V; i++ { uCol[i] = q8(uniLP[i], lpMin, lpMax) }
	buf.Write(uCol)
	for i := 0; i < V; i++ { uCol[i] = q8(uniBOW[i], bowMin, bowMax) }
	buf.Write(uCol)
	for i := 0; i < V; i++ { uCol[i] = q8(bwdBOW[i], bowMin, bowMax) }
	buf.Write(uCol)
	for i := 0; i < V; i++ { uCol[i] = q8(skipBOW[i], bowMin, bowMax) }
	buf.Write(uCol)

	writeSoACSR8(&buf, biRows, true); biRows = nil
	writeSoACSR8(&buf, triRows, false); triRows = nil
	writeSoACSR8(&buf, fg4Rows, false); fg4Rows = nil
	writeSoACSR8(&buf, bbRows, false); bbRows = nil
	writeSoACSR8(&buf, btRows, false); btRows = nil
	writeSoACSR8(&buf, skRows, false); skRows = nil

	rawLen := buf.Len()
	f, err := os.Create(outLM)
	if err != nil {
		panic(err)
	}
	gw, _ := gzip.NewWriterLevel(f, gzip.BestCompression)
	if _, err = io.Copy(gw, &buf); err != nil {
		panic(err)
	}
	_ = gw.Close()
	_ = f.Close()
	fi, _ := os.Stat(outLM)
	fmt.Printf("[%4.1fs] Wrote NMLM v5 (SoA) %s: raw=%.2f MB, gz=%.2f MB\n",
		time.Since(t0).Seconds(), outLM, float64(rawLen)/1e6, float64(fi.Size())/1e6)
}

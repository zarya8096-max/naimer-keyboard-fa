package main

import (
	"bufio"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/naimer-fa/naimer-fa/internal/config"
	"github.com/naimer-fa/naimer-fa/internal/decoder"
	"github.com/naimer-fa/naimer-fa/internal/keymap"
)

const version = "0.4.0"

func main() {
	cliMode := flag.Bool("cli", false, "Run interactive CLI decoder/encoder for testing")
	benchMode := flag.Bool("bench", false, "Run quick benchmark on sample Persian sentences")
	evalPath := flag.String("eval", "", "Evaluate accuracy on a held-out TSV file (genre<TAB>sentence)")
	noiseRate := flag.Float64("noise", 0.0, "Simulated per-word keyboard slip rate (0..0.3) for --eval")
	layoutFlag := flag.String("layout", "", "Override layout: isiri10, isiri11, or legacy10")
	decodeStr := flag.String("decode", "", "Decode a single space-separated home-row key string and exit")
	encodeStr := flag.String("encode", "", "Encode a Persian sentence into home-row keys and exit")
	showVer := flag.Bool("version", false, "Print version and exit")
	verbose := flag.Bool("v", false, "Verbose diff output during --eval")

	// Weight overrides for validation-set tuning
	wLM := flag.Float64("lm-w", -1, "Override LMWeight")
	wFwd := flag.Float64("w-fwd", -1, "Override FwdWeight")
	wBwd := flag.Float64("w-bwd", -1, "Override BwdWeight")
	wSkip := flag.Float64("w-skip", -1, "Override SkipWeight")
	wEOS := flag.Float64("w-eos", -1, "Override EOSWeight")
	flag.Parse()

	if *showVer {
		fmt.Printf("naimer-fa %s\n", version)
		return
	}

	cfg := config.Load()
	if *layoutFlag != "" {
		cfg.Layout = *layoutFlag
	}
	if *wLM >= 0 {
		cfg.LMWeight = *wLM
	}
	if *wFwd >= 0 {
		cfg.FwdWeight = *wFwd
	}
	if *wBwd >= 0 {
		cfg.BwdWeight = *wBwd
	}
	if *wSkip >= 0 {
		cfg.SkipWeight = *wSkip
	}
	if *wEOS >= 0 {
		cfg.EOSWeight = *wEOS
	}

	t0 := time.Now()
	dec, err := decoder.New(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to load Persian decoder: %v\n", err)
		os.Exit(1)
	}
	loadMs := time.Since(t0).Milliseconds()
	vN, bN, tN, f4N, bbN, btN, skN := dec.Stats()

	if *encodeStr != "" {
		fmt.Println(encodeSentence(dec.Layout(), *encodeStr))
		return
	}
	if *decodeStr != "" {
		best, hyps := dec.DecodeKeysSpaceSeparated(*decodeStr)
		fmt.Println(best)
		for i, h := range hyps {
			if i == 0 || i >= 6 {
				continue
			}
			fmt.Printf("  alt %d: %s (lm=%.2f ch=%.2f total=%.2f)\n", i, strings.Join(h.Words, " "), h.LMScore, h.ChScore, h.Score)
		}
		return
	}
	if *evalPath != "" {
		runEval(dec, *evalPath, loadMs, vN, bN, tN, f4N, bbN, btN, skN, *noiseRate, *verbose)
		return
	}
	if *benchMode {
		runBench(dec, loadMs, vN, bN, tN, f4N, bbN, btN, skN)
		return
	}
	if *cliMode {
		runCLI(dec, loadMs, vN, bN, tN, f4N, bbN, btN, skN)
		return
	}

	if err := runDefault(cfg, dec, loadMs); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func encodeSentence(l *keymap.Layout, s string) string {
	fields := strings.Fields(s)
	out := make([]string, len(fields))
	for i, f := range fields {
		if sig, ok := l.Encode(f); ok {
			out[i] = sig
		} else {
			out[i] = f
		}
	}
	return strings.Join(out, " ")
}

func stripZWNJ(s string) string {
	return strings.ReplaceAll(s, string(keymap.ZWNJ), "")
}

func injectSlip(rng *rand.Rand, l *keymap.Layout, sig string) string {
	if len(sig) < 3 {
		return sig
	}
	kind := rng.Intn(5)
	buf := []byte(sig)
	switch kind {
	case 0: // adjacent key substitution
		i := rng.Intn(len(buf))
		if nbs := l.Neighbors[buf[i]]; len(nbs) > 0 {
			buf[i] = nbs[rng.Intn(len(nbs))]
			return string(buf)
		}
	case 1: // adjacent transposition
		i := rng.Intn(len(buf) - 1)
		if buf[i] != buf[i+1] {
			buf[i], buf[i+1] = buf[i+1], buf[i]
			return string(buf)
		}
	case 2: // doubled key press
		i := rng.Intn(len(buf))
		return sig[:i+1] + sig[i:]
	case 3: // extra adjacent key
		i := rng.Intn(len(buf))
		if nbs := l.Neighbors[buf[i]]; len(nbs) > 0 {
			return sig[:i+1] + string(nbs[rng.Intn(len(nbs))]) + sig[i+1:]
		}
	case 4: // missed key
		if len(sig) >= 4 {
			i := rng.Intn(len(buf))
			return sig[:i] + sig[i+1:]
		}
	}
	return sig
}

func levenshteinRunes(a, b []rune) int {
	if len(a) == 0 {
		return len(b)
	}
	if len(b) == 0 {
		return len(a)
	}
	prev := make([]int, len(b)+1)
	cur := make([]int, len(b)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(a); i++ {
		cur[0] = i
		for j := 1; j <= len(b); j++ {
			cost := 0
			if a[i-1] != b[j-1] {
				cost = 1
			}
			m := prev[j] + 1
			if cur[j-1]+1 < m {
				m = cur[j-1] + 1
			}
			if prev[j-1]+cost < m {
				m = prev[j-1] + cost
			}
			cur[j] = m
		}
		prev, cur = cur, prev
	}
	return prev[len(b)]
}

func pct(vals []int64, p float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := make([]int64, len(vals))
	copy(cp, vals)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	idx := int(float64(len(cp)-1) * p)
	return float64(cp[idx]) / 1000.0
}

func runCLI(dec *decoder.Decoder, loadMs int64, vN, bN, tN, f4N, bbN, btN, skN int) {
	fmt.Printf("Naimer FA %s (layout=%s, V=%d bi=%d tri=%d 4g=%d bbi=%d btri=%d skip=%d, load=%dms)\n",
		version, dec.Layout().Name, vN, bN, tN, f4N, bbN, btN, skN, loadMs)
	fmt.Println("Type home-row keys separated by spaces (e.g. 'sghl'), or ':e <persian>' to encode, ':q' to quit.")
	sc := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("> ")
		if !sc.Scan() {
			break
		}
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		if line == ":q" || line == "exit" || line == "quit" {
			break
		}
		if strings.HasPrefix(line, ":e ") {
			fmt.Println("  keys:", encodeSentence(dec.Layout(), strings.TrimSpace(line[3:])))
			continue
		}
		t0 := time.Now()
		best, hyps := dec.DecodeKeysSpaceSeparated(line)
		us := time.Since(t0).Microseconds()
		fmt.Printf("  %s  (%.2f ms)\n", best, float64(us)/1000.0)
		for i := 1; i < len(hyps) && i < 5; i++ {
			fmt.Printf("    [%d] %s\n", i+1, strings.Join(hyps[i].Words, " "))
		}
	}
}

func runBench(dec *decoder.Decoder, loadMs int64, vN, bN, tN, f4N, bbN, btN, skN int) {
	samples := []string{
		"سلام خوبی چطوری",
		"من خیلی خوبم ممنون",
		"امروز هوا خیلی خوبه",
		"من می‌خوام برم خونه",
		"فکر می‌کنم این کار خیلی جالبه",
		"لطفا این فایل رو برای من بفرست",
		"فردا ساعت ده میام",
		"دستت درد نکنه خیلی ممنون",
		"نمی‌دونم چرا اینطوری شد",
		"این کیبورد فارسی برای ویندوز خیلی راحته",
		"به نظرم باید سریع‌تر شروع کنیم",
		"هیچ وقت این کار رو نکن",
		"همه چیز درست می‌شه نگران نباش",
		"صبح بخیر چه خبر",
		"دوستت دارم عزیزم",
		"الان وقت ندارم بعدا حرف می‌زنیم",
		"می‌تونی یه کم کمکم کنی",
		"زبان فارسی خیلی زیباست",
		"هوش مصنوعی داره دنیا رو تغییر می‌ده",
		"خسته نباشی موفق باشی",
	}

	lay := dec.Layout()
	totalWords, exactWords, top5Words, noZwnjWords := 0, 0, 0, 0
	latUs := make([]int64, 0, len(samples))

	fmt.Printf("Benchmark v%s | layout=%s | V=%d bi=%d tri=%d 4g=%d bbi=%d btri=%d skip=%d | load=%dms\n",
		version, lay.Name, vN, bN, tN, f4N, bbN, btN, skN, loadMs)
	fmt.Println(strings.Repeat("-", 72))
	for _, s := range samples {
		keys := encodeSentence(lay, s)
		t0 := time.Now()
		got, _ := dec.DecodeKeysSpaceSeparated(keys)
		latUs = append(latUs, time.Since(t0).Microseconds())

		wantW := strings.Fields(s)
		gotW := strings.Fields(got)
		keyW := strings.Fields(keys)
		for i := range wantW {
			totalWords++
			if i < len(gotW) {
				if gotW[i] == wantW[i] {
					exactWords++
					noZwnjWords++
					top5Words++
					continue
				}
				if stripZWNJ(gotW[i]) == stripZWNJ(wantW[i]) {
					noZwnjWords++
				}
			}
			if i < len(keyW) {
				cands := dec.CandidatesForWord(decoder.WordInput{Sig: keyW[i], Finished: true}, 5)
				for _, c := range cands {
					if stripZWNJ(c.Word) == stripZWNJ(wantW[i]) {
						top5Words++
						break
					}
				}
			}
		}
		mark := "OK"
		if got != s {
			if stripZWNJ(got) == stripZWNJ(s) {
				mark = "ZWNJ"
			} else {
				mark = "DIFF"
			}
		}
		fmt.Printf("[%4s] %s\n", mark, s)
		if got != s {
			fmt.Printf("       got : %s\n", got)
		}
	}
	fmt.Println(strings.Repeat("-", 72))
	fmt.Printf("Word top-1 (strict):    %d/%d (%.1f%%)\n", exactWords, totalWords, 100*float64(exactWords)/float64(totalWords))
	fmt.Printf("Word top-1 (no ZWNJ):   %d/%d (%.1f%%)\n", noZwnjWords, totalWords, 100*float64(noZwnjWords)/float64(totalWords))
	fmt.Printf("Word top-5 recall:      %d/%d (%.1f%%)\n", top5Words, totalWords, 100*float64(top5Words)/float64(totalWords))
	fmt.Printf("Latency p50/p95/p99:    %.2f / %.2f / %.2f ms\n", pct(latUs, 0.50), pct(latUs, 0.95), pct(latUs, 0.99))
}

func runEval(dec *decoder.Decoder, path string, loadMs int64, vN, bN, tN, f4N, bbN, btN, skN int, noise float64, verbose bool) {
	f, err := os.Open(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open eval file: %v\n", err)
		os.Exit(1)
	}
	defer f.Close()

	type stats struct {
		sents, sentOK, sentOKNZ int
		words, wordOK, wordOKNZ int
		wordInBeam, oracleSent  int
		wordTop10               int
		charErr, charTot        int
		latUs                   []int64
	}
	byGenre := map[string]*stats{}
	overall := &stats{}
	lay := dec.Layout()
	rng := rand.New(rand.NewSource(42))

	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		genre, sent, ok := strings.Cut(line, "\t")
		if !ok {
			genre = "all"
			sent = line
		}
		gs := byGenre[genre]
		if gs == nil {
			gs = &stats{}
			byGenre[genre] = gs
		}

		wantW := strings.Fields(sent)
		if len(wantW) == 0 {
			continue
		}
		keys := make([]string, len(wantW))
		skip := false
		for i, w := range wantW {
			sig, ok := lay.Encode(w)
			if !ok {
				skip = true
				break
			}
			if noise > 0 && rng.Float64() < noise {
				sig = injectSlip(rng, lay, sig)
			}
			keys[i] = sig
		}
		if skip {
			continue
		}

		t0 := time.Now()
		wis := make([]decoder.WordInput, len(keys))
		for i, k := range keys {
			wis[i] = decoder.WordInput{Sig: k, Finished: true}
		}
		hyps := dec.DecodeLineFinal(wis, 12, true)
		us := time.Since(t0).Microseconds()

		gotW := []string{}
		if len(hyps) > 0 {
			gotW = hyps[0].Words
		}
		got := strings.Join(gotW, " ")
		wantNZ := stripZWNJ(sent)
		gotNZ := stripZWNJ(got)

		sentMatch := got == sent
		sentMatchNZ := gotNZ == wantNZ

		oracleHit := false
		for _, h := range hyps {
			if stripZWNJ(strings.Join(h.Words, " ")) == wantNZ {
				oracleHit = true
				break
			}
		}

		wantR := []rune(wantNZ)
		gotR := []rune(gotNZ)
		ce := levenshteinRunes(wantR, gotR)
		gs.charErr += ce
		gs.charTot += len(wantR)
		overall.charErr += ce
		overall.charTot += len(wantR)

		for i, ww := range wantW {
			wwNZ := stripZWNJ(ww)
			gs.words++
			overall.words++
			if i < len(gotW) {
				if gotW[i] == ww {
					gs.wordOK++
					overall.wordOK++
				}
				if stripZWNJ(gotW[i]) == wwNZ {
					gs.wordOKNZ++
					overall.wordOKNZ++
				}
			}
			inBeam := false
			for _, h := range hyps {
				if i < len(h.Words) && stripZWNJ(h.Words[i]) == wwNZ {
					inBeam = true
					break
				}
			}
			if inBeam {
				gs.wordInBeam++
				overall.wordInBeam++
			}
			cands := dec.CandidatesForWord(decoder.WordInput{Sig: keys[i], Finished: true}, 10)
			for _, c := range cands {
				if stripZWNJ(c.Word) == wwNZ {
					gs.wordTop10++
					overall.wordTop10++
					break
				}
			}
		}

		gs.sents++
		overall.sents++
		gs.latUs = append(gs.latUs, us)
		overall.latUs = append(overall.latUs, us)
		if sentMatch {
			gs.sentOK++
			overall.sentOK++
		}
		if sentMatchNZ {
			gs.sentOKNZ++
			overall.sentOKNZ++
		}
		if oracleHit {
			gs.oracleSent++
			overall.oracleSent++
		}
		if verbose && !sentMatchNZ {
			fmt.Printf("[%s] WANT: %s\n       GOT : %s\n", genre, sent, got)
		}
	}

	fmt.Printf("Eval v%s | layout=%s noise=%.0f%% | V=%d bi=%d tri=%d 4g=%d bbi=%d btri=%d skip=%d | load=%dms\n",
		version, lay.Name, noise*100, vN, bN, tN, f4N, bbN, btN, skN, loadMs)
	fmt.Println(strings.Repeat("=", 96))
	printStats := func(label string, s *stats) {
		if s.sents == 0 {
			return
		}
		fmt.Printf("%-11s sents=%3d | word1=%5.2f%% (strict=%5.2f%%) | CER=%4.2f%% | beam=%5.2f%% | sent=%5.1f%% | oracle12=%5.1f%% | p50/p95=%4.2f/%4.2fms\n",
			label, s.sents,
			100*float64(s.wordOKNZ)/float64(s.words),
			100*float64(s.wordOK)/float64(s.words),
			100*float64(s.charErr)/float64(s.charTot),
			100*float64(s.wordInBeam)/float64(s.words),
			100*float64(s.sentOKNZ)/float64(s.sents),
			100*float64(s.oracleSent)/float64(s.sents),
			pct(s.latUs, 0.50), pct(s.latUs, 0.95),
		)
	}
	for _, g := range []string{"colloquial", "formal", "all"} {
		if s := byGenre[g]; s != nil {
			printStats(g, s)
		}
	}
	fmt.Println(strings.Repeat("-", 96))
	printStats("OVERALL", overall)
}

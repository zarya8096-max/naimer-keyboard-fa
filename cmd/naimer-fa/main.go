package main

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/naimer-fa/naimer-fa/internal/config"
	"github.com/naimer-fa/naimer-fa/internal/decoder"
	"github.com/naimer-fa/naimer-fa/internal/keymap"
)

const version = "0.2.0"

func main() {
	cliMode := flag.Bool("cli", false, "Run interactive CLI decoder/encoder for testing")
	benchMode := flag.Bool("bench", false, "Run quick benchmark on sample Persian sentences")
	evalPath := flag.String("eval", "", "Evaluate accuracy on a held-out TSV file (genre<TAB>sentence)")
	layoutFlag := flag.String("layout", "", "Override layout: isiri10, isiri11, or legacy10")
	decodeStr := flag.String("decode", "", "Decode a single space-separated home-row key string and exit")
	encodeStr := flag.String("encode", "", "Encode a Persian sentence into home-row keys and exit")
	showVer := flag.Bool("version", false, "Print version and exit")
	verbose := flag.Bool("v", false, "Verbose diff output during --eval")
	flag.Parse()

	if *showVer {
		fmt.Printf("naimer-fa %s\n", version)
		return
	}

	cfg := config.Load()
	if *layoutFlag != "" {
		cfg.Layout = *layoutFlag
	}

	t0 := time.Now()
	dec, err := decoder.New(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to load Persian decoder: %v\n", err)
		os.Exit(1)
	}
	loadMs := time.Since(t0).Milliseconds()
	vN, bN, tN := dec.Stats()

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
		runEval(dec, *evalPath, loadMs, vN, bN, tN, *verbose)
		return
	}
	if *benchMode {
		runBench(dec, loadMs, vN, bN, tN)
		return
	}
	if *cliMode {
		runCLI(dec, loadMs, vN, bN, tN)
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

func runCLI(dec *decoder.Decoder, loadMs int64, vN, bN, tN int) {
	fmt.Printf("Naimer FA %s (layout=%s, vocab=%d, bi=%d, tri=%d, loaded in %dms)\n", version, dec.Layout().Name, vN, bN, tN, loadMs)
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

func runBench(dec *decoder.Decoder, loadMs int64, vN, bN, tN int) {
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
	var totalUs int64

	fmt.Printf("Benchmark v%s: layout=%s (vocab=%d, bi=%d, tri=%d, loaded in %dms)\n", version, lay.Name, vN, bN, tN, loadMs)
	fmt.Println(strings.Repeat("-", 68))
	for _, s := range samples {
		keys := encodeSentence(lay, s)
		t0 := time.Now()
		got, _ := dec.DecodeKeysSpaceSeparated(keys)
		totalUs += time.Since(t0).Microseconds()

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
	fmt.Println(strings.Repeat("-", 68))
	fmt.Printf("Word top-1 (strict):    %d/%d (%.1f%%)\n", exactWords, totalWords, 100*float64(exactWords)/float64(totalWords))
	fmt.Printf("Word top-1 (no ZWNJ):   %d/%d (%.1f%%)\n", noZwnjWords, totalWords, 100*float64(noZwnjWords)/float64(totalWords))
	fmt.Printf("Word top-5 recall:      %d/%d (%.1f%%)\n", top5Words, totalWords, 100*float64(top5Words)/float64(totalWords))
	fmt.Printf("Avg sentence latency:   %.2f ms\n", float64(totalUs)/1000.0/float64(len(samples)))
}

func runEval(dec *decoder.Decoder, path string, loadMs int64, vN, bN, tN int, verbose bool) {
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
		totalUs                 int64
	}
	byGenre := map[string]*stats{}
	overall := &stats{}
	lay := dec.Layout()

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
			// Check whether correct word appeared in any beam hypothesis.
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
		gs.totalUs += us
		overall.totalUs += us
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

	fmt.Printf("Held-out Eval v%s | layout=%s | vocab=%d bi=%d tri=%d | load=%dms\n", version, lay.Name, vN, bN, tN, loadMs)
	fmt.Println(strings.Repeat("=", 76))
	printStats := func(label string, s *stats) {
		if s.sents == 0 {
			return
		}
		fmt.Printf("%-12s sents=%3d | word1=%5.1f%% (noZWNJ=%5.1f%%) | beamRecall=%5.1f%% | cand10=%5.1f%% | sentExact=%5.1f%% | oracle12=%5.1f%% | avg=%4.2fms\n",
			label, s.sents,
			100*float64(s.wordOK)/float64(s.words),
			100*float64(s.wordOKNZ)/float64(s.words),
			100*float64(s.wordInBeam)/float64(s.words),
			100*float64(s.wordTop10)/float64(s.words),
			100*float64(s.sentOKNZ)/float64(s.sents),
			100*float64(s.oracleSent)/float64(s.sents),
			float64(s.totalUs)/1000.0/float64(s.sents),
		)
	}
	for _, g := range []string{"colloquial", "formal", "all"} {
		if s := byGenre[g]; s != nil {
			printStats(g, s)
		}
	}
	fmt.Println(strings.Repeat("-", 76))
	printStats("OVERALL", overall)
}

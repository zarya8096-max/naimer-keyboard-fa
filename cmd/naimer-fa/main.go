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

const version = "0.1.0"

func main() {
	cliMode := flag.Bool("cli", false, "Run interactive CLI decoder/encoder for testing")
	benchMode := flag.Bool("bench", false, "Run accuracy & latency benchmark on sample Persian sentences")
	layoutFlag := flag.String("layout", "", "Override layout: isiri10, isiri11, or legacy10")
	decodeStr := flag.String("decode", "", "Decode a single space-separated home-row key string and exit")
	encodeStr := flag.String("encode", "", "Encode a Persian sentence into home-row keys and exit")
	showVer := flag.Bool("version", false, "Print version and exit")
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

	if *encodeStr != "" {
		fmt.Println(encodeSentence(dec.Layout(), *encodeStr))
		return
	}
	if *decodeStr != "" {
		best, hyps := dec.DecodeKeysSpaceSeparated(*decodeStr)
		fmt.Println(best)
		for i, h := range hyps {
			if i == 0 || i >= 4 {
				continue
			}
			fmt.Printf("  alt %d: %s (%.2f)\n", i, strings.Join(h.Words, " "), h.Score)
		}
		return
	}
	if *benchMode {
		runBench(dec, loadMs)
		return
	}
	if *cliMode {
		runCLI(dec, loadMs)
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

func runCLI(dec *decoder.Decoder, loadMs int64) {
	fmt.Printf("Naimer FA %s (layout=%s, loaded in %dms)\n", version, dec.Layout().Name, loadMs)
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
		for i := 1; i < len(hyps) && i < 4; i++ {
			fmt.Printf("    [%d] %s\n", i+1, strings.Join(hyps[i].Words, " "))
		}
	}
}

func runBench(dec *decoder.Decoder, loadMs int64) {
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
	totalWords, exactWords, top3Words := 0, 0, 0
	var totalUs int64

	fmt.Printf("Benchmark: layout=%s (loaded in %dms)\n", lay.Name, loadMs)
	fmt.Println(strings.Repeat("-", 64))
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
			if i < len(gotW) && gotW[i] == wantW[i] {
				exactWords++
				top3Words++
			} else if i < len(keyW) {
				cands := dec.CandidatesForWord(decoder.WordInput{Sig: keyW[i], Finished: true}, 5)
				for _, c := range cands {
					if c.Word == wantW[i] {
						top3Words++
						break
					}
				}
			}
		}
		mark := "OK"
		if got != s {
			mark = "DIFF"
		}
		fmt.Printf("[%4s] %s\n       keys: %s\n", mark, s, keys)
		if got != s {
			fmt.Printf("       got : %s\n", got)
		}
	}
	fmt.Println(strings.Repeat("-", 64))
	fmt.Printf("Word top-1 accuracy: %d/%d (%.1f%%)\n", exactWords, totalWords, 100*float64(exactWords)/float64(totalWords))
	fmt.Printf("Word top-5 accuracy: %d/%d (%.1f%%)\n", top3Words, totalWords, 100*float64(top3Words)/float64(totalWords))
	fmt.Printf("Avg sentence latency: %.2f ms\n", float64(totalUs)/1000.0/float64(len(samples)))
}

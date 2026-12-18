package decoder_test

import (
	"os"
	"strings"
	"testing"

	"github.com/naimer-fa/naimer-fa/internal/composer"
	"github.com/naimer-fa/naimer-fa/internal/config"
	"github.com/naimer-fa/naimer-fa/internal/decoder"
	"github.com/naimer-fa/naimer-fa/internal/keymap"
)

func newTestDecoder(t *testing.T, layout string) *decoder.Decoder {
	t.Helper()
	tmp := t.TempDir()
	t.Setenv("NAIMER_FA_DIR", tmp)
	cfg := config.Default()
	cfg.Layout = layout
	dec, err := decoder.New(cfg)
	if err != nil {
		t.Fatalf("decoder.New: %v", err)
	}
	return dec
}

func TestEncodeAndDecodeBasic(t *testing.T) {
	dec := newTestDecoder(t, "isiri10")
	lay := dec.Layout()

	sig, ok := lay.Encode("سلام")
	if !ok || sig != "sghl" {
		t.Fatalf("expected سلام -> sghl, got %q (%v)", sig, ok)
	}
	got, _ := dec.DecodeKeysSpaceSeparated("sghl")
	if got != "سلام" {
		t.Fatalf("expected sghl -> سلام, got %q", got)
	}
}

func TestZWNJAuto(t *testing.T) {
	dec := newTestDecoder(t, "isiri10")
	lay := dec.Layout()
	sig, ok := lay.Encode("میکنم")
	if !ok {
		t.Fatalf("encode failed")
	}
	cands := dec.CandidatesForWord(decoder.WordInput{Sig: sig, Finished: true}, 5)
	found := false
	for _, c := range cands {
		if c.Word == "می‌کنم" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected می‌کنم in candidates for %q, got %+v", sig, cands)
	}
}

func TestTrigramDisambiguation(t *testing.T) {
	dec := newTestDecoder(t, "isiri10")
	lay := dec.Layout()
	// Check heavy collision cases resolved by trigram context.
	cases := []string{
		"به نظرم خوبه",
		"من این کار رو دوست دارم",
		"صبح بخیر چه خبر",
		"هوا خیلی خوبه",
		"دستت درد نکنه",
	}
	for _, want := range cases {
		ws := strings.Fields(want)
		ks := make([]string, len(ws))
		for i, w := range ws {
			sig, ok := lay.Encode(w)
			if !ok {
				t.Fatalf("encode %q failed", w)
			}
			ks[i] = sig
		}
		got, _ := dec.DecodeKeysSpaceSeparated(strings.Join(ks, " "))
		if got != want {
			t.Errorf("trigram decode failed: want %q, got %q (keys=%s)", want, got, strings.Join(ks, " "))
		}
	}
}

func TestMissingSpaceSplit(t *testing.T) {
	dec := newTestDecoder(t, "isiri10")
	lay := dec.Layout()
	// "سلامخوبی" typed without space should split to "سلام خوبی"
	sig, ok := lay.Encode("سلامخوبی")
	if !ok {
		t.Fatal("encode failed")
	}
	cands := dec.CandidatesForWord(decoder.WordInput{Sig: sig, Finished: true}, 6)
	found := false
	for _, c := range cands {
		if c.Word == "سلام خوبی" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected split 'سلام خوبی' in candidates for %q, got %+v", sig, cands)
	}
}

func TestSlipCorrection(t *testing.T) {
	dec := newTestDecoder(t, "isiri10")
	cands := dec.CandidatesForWord(decoder.WordInput{Sig: "sghhl", Finished: true}, 5)
	found := false
	for _, c := range cands {
		if c.Word == "سلام" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected سلام via slip correction for sghhl, got %+v", cands)
	}
}

func TestComposerIncrementalAndCycle(t *testing.T) {
	dec := newTestDecoder(t, "isiri10")
	comp := composer.New(dec, nil)

	var screen []rune
	apply := func(e composer.Edit) {
		if e.Backspaces > len(screen) {
			t.Fatalf("backspaces %d > screen len %d (%q)", e.Backspaces, len(screen), string(screen))
		}
		screen = screen[:len(screen)-e.Backspaces]
		screen = append(screen, []rune(e.Insert)...)
	}

	for _, ch := range "sghl" {
		apply(comp.OnKey(byte(ch), false))
	}
	apply(comp.OnSpace())
	if string(screen) != "سلام " {
		t.Fatalf("expected 'سلام ', got %q", string(screen))
	}

	apply(comp.CycleLastWord())
	if string(screen) == "سلام " && len(dec.WordAlternatives([]decoder.WordInput{{Sig: "sghl", Finished: true}}, 0, 5)) > 1 {
		t.Fatalf("expected cycle to change word from سلام")
	}

	for len(screen) > 0 {
		apply(comp.OnBackspace())
	}
	if !comp.IsEmpty() {
		t.Fatalf("expected composer to be empty")
	}
}

func TestLayoutsValid(t *testing.T) {
	for _, name := range []string{"isiri10", "isiri11", "legacy10"} {
		l := keymap.Get(name)
		for _, w := range []string{"سلام", "پاییز", "ژاله", "گنجشک", "چراغ", "آسمان"} {
			if _, ok := l.Encode(w); !ok {
				t.Fatalf("layout %s failed to encode %q", name, w)
			}
		}
	}
}

func TestLearnPersists(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("NAIMER_FA_DIR", tmp)
	cfg := config.Default()
	dec, err := decoder.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dec.LearnLine("سلام زومبا امروز")
	if _, err := os.Stat(tmp + "/learned.json"); err != nil {
		t.Fatalf("learned.json not created: %v", err)
	}
}

func TestExactWordNotDestroyedByShorterSlip(t *testing.T) {
	dec := newTestDecoder(t, "isiri10")
	lay := dec.Layout()
	// Regression: valid exact words must NOT be overwritten by shorter frequent words.
	cases := []string{
		"به نظرم خوبه",
		"سلام جکی من مکس هستم",
		"صبحه زود بیدار شدم",
	}
	for _, s := range cases {
		ws := strings.Fields(s)
		ks := make([]string, len(ws))
		for i, w := range ws {
			sig, ok := lay.Encode(w)
			if !ok {
				t.Fatalf("encode %q", w)
			}
			ks[i] = sig
		}
		got, _ := dec.DecodeKeysSpaceSeparated(strings.Join(ks, " "))
		// Check word count stayed identical (no shorter deletion slip ate a word!)
		if len(strings.Fields(got)) != len(ws) {
			t.Errorf("unexpected word count for %q -> %q", s, got)
		}
	}
}

func TestBidirectionalStats(t *testing.T) {
	dec := newTestDecoder(t, "isiri10")
	v, bi, tri, f4, bbi, btri, skip := dec.Stats()
	if v < 120000 || bi < 1100000 || tri < 1250000 || f4 < 380000 || bbi < 600000 || btri < 380000 || skip < 300000 {
		t.Fatalf("unexpected NMLM v5 stats: V=%d bi=%d tri=%d 4g=%d bbi=%d btri=%d skip=%d", v, bi, tri, f4, bbi, btri, skip)
	}
}

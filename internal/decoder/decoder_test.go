package decoder_test

import (
	"os"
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

func TestSlipCorrection(t *testing.T) {
	dec := newTestDecoder(t, "isiri10")
	// "sghhl" has a doubled 'h' (instead of "sghl" -> سلام)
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

	// Cycle alternative word
	apply(comp.CycleLastWord())
	if string(screen) == "سلام " && len(dec.WordAlternatives([]decoder.WordInput{{Sig: "sghl", Finished: true}}, 0, 5)) > 1 {
		t.Fatalf("expected cycle to change word from سلام")
	}

	// Backspace everything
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
	dec.LearnLine("سلام زومبا")
	if _, err := os.Stat(tmp + "/learned.json"); err != nil {
		t.Fatalf("learned.json not created: %v", err)
	}
}

//go:build linux

package linuxui

import (
	"testing"
	"unsafe"
)

func TestInputEventSize64Bit(t *testing.T) {
	if got := unsafe.Sizeof(inputEvent{}); got != 24 {
		t.Fatalf("inputEvent must be 24 bytes on 64-bit Linux, got %d", got)
	}
	if got := unsafe.Sizeof(uinputSetup{}); got != 92 {
		t.Fatalf("uinputSetup must be 92 bytes (matching UI_DEV_SETUP 0x405c5503), got %d", got)
	}
}

func TestEvdevHomeRowMapping(t *testing.T) {
	want := map[uint16]byte{
		keyA: 'a', keyS: 's', keyD: 'd', keyF: 'f', keyG: 'g',
		keyH: 'h', keyJ: 'j', keyK: 'k', keyL: 'l', keySemicolon: ';',
		keyApostrophe: '\'',
	}
	for code, ch := range want {
		got, ok := evdevCodeToQWERTY(code)
		if !ok || got != ch {
			t.Fatalf("code %d: want %q, got %q (%v)", code, ch, got, ok)
		}
	}
}

func TestKeyboardKeyMaskDetection(t *testing.T) {
	// Typical full keyboard key mask low 64-bit word (contains A,S,D,F,Enter,Space)
	if !looksLikeRealKeyboardKeyMask("120210000007 ff9f207ac14057ff febeffdfffefffff fffffffffffffffe") {
		t.Fatal("expected full keyboard key mask to match")
	}
	// Power button mask (only bit 116)
	if looksLikeRealKeyboardKeyMask("100000 0 0 0") {
		t.Fatal("expected power button mask NOT to match")
	}
}

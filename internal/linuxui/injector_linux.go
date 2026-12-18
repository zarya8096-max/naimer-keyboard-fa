//go:build linux

package linuxui

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
	"time"
)

// UnicodeInjector sends backspaces and arbitrary UTF-8 Persian text (incl. ZWNJ)
// to the focused Linux window across X11 and Wayland.
type UnicodeInjector struct {
	mode string // "xdotool", "wtype", "ctrl-u", "ydotool"
	u    *uinputDev
}

// NewUnicodeInjector picks the best available Unicode injection method for the current session.
func NewUnicodeInjector(preferred string, u *uinputDev) *UnicodeInjector {
	p := strings.ToLower(strings.TrimSpace(preferred))
	if p != "" && p != "auto" {
		return &UnicodeInjector{mode: p, u: u}
	}
	isWayland := os.Getenv("WAYLAND_DISPLAY") != ""
	isX11 := os.Getenv("DISPLAY") != ""

	if isWayland {
		if _, err := exec.LookPath("wtype"); err == nil {
			return &UnicodeInjector{mode: "wtype", u: u}
		}
	}
	if isX11 {
		if _, err := exec.LookPath("xdotool"); err == nil {
			return &UnicodeInjector{mode: "xdotool", u: u}
		}
	}
	if _, err := exec.LookPath("wtype"); err == nil {
		return &UnicodeInjector{mode: "wtype", u: u}
	}
	if _, err := exec.LookPath("xdotool"); err == nil {
		return &UnicodeInjector{mode: "xdotool", u: u}
	}
	if u != nil {
		return &UnicodeInjector{mode: "ctrl-u", u: u}
	}
	return &UnicodeInjector{mode: "stdout", u: u}
}

// Mode returns the active Unicode injection backend name.
func (inj *UnicodeInjector) Mode() string {
	return inj.mode
}

// SendBackspaces deletes n characters before the cursor.
func (inj *UnicodeInjector) SendBackspaces(n int) {
	if n <= 0 {
		return
	}
	if inj.u != nil {
		for i := 0; i < n; i++ {
			_ = inj.u.tap(keyBackspace)
		}
		if inj.mode == "xdotool" || inj.mode == "wtype" {
			time.Sleep(4 * time.Millisecond)
		}
		return
	}
	switch inj.mode {
	case "xdotool":
		args := make([]string, 0, n+3)
		args = append(args, "key", "--clearmodifiers", "--delay", "0")
		for i := 0; i < n; i++ {
			args = append(args, "BackSpace")
		}
		_ = exec.Command("xdotool", args...).Run()
	case "wtype":
		args := make([]string, 0, n*2)
		for i := 0; i < n; i++ {
			args = append(args, "-k", "BackSpace")
		}
		_ = exec.Command("wtype", args...).Run()
	}
}

// SendText types arbitrary UTF-8 Persian text (including ZWNJ U+200C).
func (inj *UnicodeInjector) SendText(text string) {
	if text == "" {
		return
	}
	switch inj.mode {
	case "xdotool":
		_ = exec.Command("xdotool", "type", "--clearmodifiers", "--delay", "0", "--", text).Run()
	case "wtype":
		_ = exec.Command("wtype", "--", text).Run()
	case "ctrl-u":
		inj.sendViaCtrlShiftU(text)
	default:
		fmt.Print(text)
	}
}

// sendViaCtrlShiftU injects Unicode codepoints directly via uinput using GTK/Qt/Chromium's
// built-in Ctrl+Shift+U <hex> Space sequence — zero external tools and zero clipboard touch.
func (inj *UnicodeInjector) sendViaCtrlShiftU(text string) {
	if inj.u == nil {
		return
	}
	for _, r := range text {
		switch r {
		case ' ':
			_ = inj.u.tap(keySpace)
			continue
		case '\n':
			_ = inj.u.tap(keyEnter)
			continue
		case '\t':
			_ = inj.u.tap(keyTab)
			continue
		}
		// Ctrl+Shift+U
		_ = inj.u.emit(evKey, keyLeftCtrl, 1)
		_ = inj.u.emit(evKey, keyLeftShift, 1)
		_ = inj.u.sync()
		_ = inj.u.tap(keyU)
		_ = inj.u.emit(evKey, keyLeftShift, 0)
		_ = inj.u.emit(evKey, keyLeftCtrl, 0)
		_ = inj.u.sync()
		time.Sleep(2 * time.Millisecond)

		hex := fmt.Sprintf("%x", r)
		for _, hc := range hex {
			if code, ok := hexRuneToKey(hc); ok {
				_ = inj.u.tap(code)
			}
		}
		_ = inj.u.tap(keySpace)
		time.Sleep(2 * time.Millisecond)
	}
}

// SendEnter sends an Enter key press.
func (inj *UnicodeInjector) SendEnter() {
	if inj.u != nil {
		_ = inj.u.tap(keyEnter)
		return
	}
	switch inj.mode {
	case "xdotool":
		_ = exec.Command("xdotool", "key", "--clearmodifiers", "Return").Run()
	case "wtype":
		_ = exec.Command("wtype", "-k", "Return").Run()
	}
}

func notifyDesktop(title, body string) {
	if _, err := exec.LookPath("notify-send"); err == nil {
		_ = exec.Command("notify-send", "-a", "Naimer FA", "-t", "1400", title, body).Start()
	}
}

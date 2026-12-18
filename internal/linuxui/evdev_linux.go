//go:build linux

package linuxui

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"unsafe"
)

// Linux input event constants (linux/input-event-codes.h)
const (
	evSyn = 0x00
	evKey = 0x01

	synReport = 0

	keyEsc       = 1
	keyBackspace = 14
	keyTab       = 15
	keyQ         = 16
	keyW         = 17
	keyE         = 18
	keyR         = 19
	keyT         = 20
	keyY         = 21
	keyU         = 22
	keyI         = 23
	keyO         = 24
	keyP         = 25
	keyLeftBrace = 26
	keyRightBrac = 27
	keyEnter     = 28
	keyLeftCtrl  = 29
	keyA         = 30
	keyS         = 31
	keyD         = 32
	keyF         = 33
	keyG         = 34
	keyH         = 35
	keyJ         = 36
	keyK         = 37
	keyL         = 38
	keySemicolon = 39
	keyApostrophe = 40
	keyLeftShift = 42
	keyBackslash = 43
	keyZ         = 44
	keyX         = 45
	keyC         = 46
	keyV         = 47
	keyB         = 48
	keyN         = 49
	keyM         = 50
	keyComma     = 51
	keyDot       = 52
	keySlash     = 53
	keyRightShft = 54
	keyLeftAlt   = 56
	keySpace     = 57
	keyRightCtrl = 97
	keyRightAlt  = 100
	keyHome      = 102
	keyUp        = 103
	keyPageUp    = 104
	keyLeft      = 105
	keyRight     = 106
	keyEnd       = 107
	keyDown      = 108
	keyPageDown  = 109
	keyDelete    = 111
	keyLeftMeta  = 125
	keyRightMeta = 126

	// Digit keys for Ctrl+Shift+U Unicode fallback
	key1 = 2
	key2 = 3
	key3 = 4
	key4 = 5
	key5 = 6
	key6 = 7
	key7 = 8
	key8 = 9
	key9 = 10
	key0 = 11

	// ioctl constants (x86_64 & arm64 Linux ABI)
	eviocGrab    = 0x40044590 // _IOW('E', 0x90, int)
	uiSetEvBit   = 0x40045564 // _IOW('U', 100, int)
	uiSetKeyBit  = 0x40045565 // _IOW('U', 101, int)
	uiDevCreate  = 0x5501     // _IO('U', 1)
	uiDevDestroy = 0x5502     // _IO('U', 2)
	uiDevSetup   = 0x405c5503 // _IOW('U', 3, struct uinput_setup)
	busVirtual   = 0x06

	keyMax = 255
)

// inputEvent matches struct input_event on 64-bit Linux (24 bytes).
type inputEvent struct {
	Sec   int64
	Usec  int64
	Type  uint16
	Code  uint16
	Value int32
}

type inputID struct {
	BusType uint16
	Vendor  uint16
	Product uint16
	Version uint16
}

type uinputSetup struct {
	ID            inputID
	Name          [80]byte
	FfEffectsMax  uint32
}

// evdevCodeToQWERTY maps Linux evdev key codes to lowercase physical QWERTY bytes.
func evdevCodeToQWERTY(code uint16) (byte, bool) {
	switch code {
	case keyQ:
		return 'q', true
	case keyW:
		return 'w', true
	case keyE:
		return 'e', true
	case keyR:
		return 'r', true
	case keyT:
		return 't', true
	case keyY:
		return 'y', true
	case keyU:
		return 'u', true
	case keyI:
		return 'i', true
	case keyO:
		return 'o', true
	case keyP:
		return 'p', true
	case keyLeftBrace:
		return '[', true
	case keyRightBrac:
		return ']', true
	case keyA:
		return 'a', true
	case keyS:
		return 's', true
	case keyD:
		return 'd', true
	case keyF:
		return 'f', true
	case keyG:
		return 'g', true
	case keyH:
		return 'h', true
	case keyJ:
		return 'j', true
	case keyK:
		return 'k', true
	case keyL:
		return 'l', true
	case keySemicolon:
		return ';', true
	case keyApostrophe:
		return '\'', true
	case keyZ:
		return 'z', true
	case keyX:
		return 'x', true
	case keyC:
		return 'c', true
	case keyV:
		return 'v', true
	case keyB:
		return 'b', true
	case keyN:
		return 'n', true
	case keyM:
		return 'm', true
	case keyComma:
		return ',', true
	case keyDot:
		return '.', true
	case keySlash:
		return '/', true
	case keyBackslash:
		return '\\', true
	default:
		return 0, false
	}
}

func hexRuneToKey(r rune) (uint16, bool) {
	switch r {
	case '0':
		return key0, true
	case '1':
		return key1, true
	case '2':
		return key2, true
	case '3':
		return key3, true
	case '4':
		return key4, true
	case '5':
		return key5, true
	case '6':
		return key6, true
	case '7':
		return key7, true
	case '8':
		return key8, true
	case '9':
		return key9, true
	case 'a', 'A':
		return keyA, true
	case 'b', 'B':
		return keyB, true
	case 'c', 'C':
		return keyC, true
	case 'd', 'D':
		return keyD, true
	case 'e', 'E':
		return keyE, true
	case 'f', 'F':
		return keyF, true
	default:
		return 0, false
	}
}

func ioctl(fd uintptr, req uintptr, arg uintptr) error {
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, fd, req, arg)
	if errno != 0 {
		return errno
	}
	return nil
}

// findKeyboardDevices inspects /proc/bus/input/devices to locate real keyboard event nodes.
func findKeyboardDevices() ([]string, error) {
	raw, err := os.ReadFile("/proc/bus/input/devices")
	if err != nil {
		return nil, err
	}
	var found []string
	blocks := bytes.Split(raw, []byte("\n\n"))
	for _, blk := range blocks {
		text := string(blk)
		if strings.Contains(text, "Naimer FA Virtual Keyboard") {
			continue
		}
		if !strings.Contains(text, "EV=") {
			continue
		}
		// Must support keyboard handler and full alpha/space keybit mask.
		if !strings.Contains(text, "kbd") {
			continue
		}
		if strings.Contains(strings.ToLower(text), "power button") ||
			strings.Contains(strings.ToLower(text), "sleep button") ||
			strings.Contains(strings.ToLower(text), "video bus") ||
			strings.Contains(strings.ToLower(text), "lid switch") {
			continue
		}
		var handlersLine, keyLine string
		for _, ln := range strings.Split(text, "\n") {
			if strings.HasPrefix(ln, "H: Handlers=") {
				handlersLine = ln
			} else if strings.HasPrefix(ln, "B: KEY=") {
				keyLine = strings.TrimPrefix(ln, "B: KEY=")
			}
		}
		if !looksLikeRealKeyboardKeyMask(keyLine) {
			continue
		}
		for _, tok := range strings.Fields(handlersLine) {
			if strings.HasPrefix(tok, "event") {
				dev := filepath.Join("/dev/input", tok)
				if _, err := os.Stat(dev); err == nil {
					found = append(found, dev)
				}
			}
		}
	}
	if len(found) == 0 {
		return nil, errors.New("no keyboard devices found in /proc/bus/input/devices (check 'input' group permissions)")
	}
	return found, nil
}

// looksLikeRealKeyboardKeyMask verifies the lowest 64-bit word contains QWERTY/Space/Enter bits.
func looksLikeRealKeyboardKeyMask(maskLine string) bool {
	fields := strings.Fields(maskLine)
	if len(fields) == 0 {
		return false
	}
	// The rightmost field is word 0 (keys 0..63).
	var low uint64
	if _, err := fmt.Sscanf(fields[len(fields)-1], "%x", &low); err != nil {
		return false
	}
	// Require keyA(30), keyS(31), keyD(32), keyF(33), keyEnter(28), keySpace(57).
	need := uint64(1<<keyA) | uint64(1<<keyS) | uint64(1<<keyD) | uint64(1<<keyF) | uint64(1<<keyEnter) | uint64(1<<keySpace)
	return (low & need) == need
}

// uinputDev is a minimal pure-Go virtual keyboard backed by /dev/uinput.
type uinputDev struct {
	f *os.File
}

func openUinput() (*uinputDev, error) {
	f, err := os.OpenFile("/dev/uinput", os.O_WRONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, fmt.Errorf("open /dev/uinput: %w (run scripts/install-linux.sh or grant uinput permission)", err)
	}
	if err := ioctl(f.Fd(), uiSetEvBit, evKey); err != nil {
		_ = f.Close()
		return nil, err
	}
	if err := ioctl(f.Fd(), uiSetEvBit, evSyn); err != nil {
		_ = f.Close()
		return nil, err
	}
	for code := uintptr(1); code <= keyMax; code++ {
		if err := ioctl(f.Fd(), uiSetKeyBit, code); err != nil {
			_ = f.Close()
			return nil, err
		}
	}
	var setup uinputSetup
	setup.ID.BusType = busVirtual
	setup.ID.Vendor = 0x1D6B
	setup.ID.Product = 0x01FA
	setup.ID.Version = 1
	copy(setup.Name[:], "Naimer FA Virtual Keyboard")
	if err := ioctl(f.Fd(), uiDevSetup, uintptr(unsafe.Pointer(&setup))); err != nil {
		_ = f.Close()
		return nil, err
	}
	if err := ioctl(f.Fd(), uiDevCreate, 0); err != nil {
		_ = f.Close()
		return nil, err
	}
	return &uinputDev{f: f}, nil
}

func (u *uinputDev) emit(typ, code uint16, val int32) error {
	ev := inputEvent{Type: typ, Code: code, Value: val}
	var buf [24]byte
	binary.LittleEndian.PutUint64(buf[0:8], uint64(ev.Sec))
	binary.LittleEndian.PutUint64(buf[8:16], uint64(ev.Usec))
	binary.LittleEndian.PutUint16(buf[16:18], ev.Type)
	binary.LittleEndian.PutUint16(buf[18:20], ev.Code)
	binary.LittleEndian.PutUint32(buf[20:24], uint32(ev.Value))
	_, err := u.f.Write(buf[:])
	return err
}

func (u *uinputDev) sync() error {
	return u.emit(evSyn, synReport, 0)
}

func (u *uinputDev) tap(code uint16) error {
	if err := u.emit(evKey, code, 1); err != nil {
		return err
	}
	if err := u.sync(); err != nil {
		return err
	}
	if err := u.emit(evKey, code, 0); err != nil {
		return err
	}
	return u.sync()
}

func (u *uinputDev) close() {
	if u == nil || u.f == nil {
		return
	}
	_ = ioctl(u.f.Fd(), uiDevDestroy, 0)
	_ = u.f.Close()
	u.f = nil
}

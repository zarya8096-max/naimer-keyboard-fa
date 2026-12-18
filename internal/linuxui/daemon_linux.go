//go:build linux

package linuxui

import (
	"encoding/binary"
	"fmt"
	"os"
	"os/signal"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/naimer-fa/naimer-fa/internal/composer"
	"github.com/naimer-fa/naimer-fa/internal/config"
	"github.com/naimer-fa/naimer-fa/internal/decoder"
	"github.com/naimer-fa/naimer-fa/internal/llm"
)

type keyEventKind int

const (
	evKeyIn keyEventKind = iota
	evSpaceIn
	evZWNJIn
	evBackIn
	evEnterIn
	evCycleWordIn
	evCycleLineIn
	evResetIn
)

type queuedEv struct {
	kind    keyEventKind
	key     byte
	shifted bool
}

// Options configures the Linux daemon.
type Options struct {
	Injector string // "auto", "xdotool", "wtype", or "ctrl-u"
	Device   string // optional explicit /dev/input/eventX
	Quiet    bool
}

// Run starts the Linux evdev/uinput daemon and blocks until SIGINT/SIGTERM.
// When disabled, keyboards are NOT grabbed so normal typing is completely untouched.
func Run(cfg config.Config, dec *decoder.Decoder, opts Options) error {
	var devs []string
	var err error
	if opts.Device != "" {
		devs = []string{opts.Device}
	} else {
		devs, err = findKeyboardDevices()
		if err != nil {
			return err
		}
	}

	u, err := openUinput()
	if err != nil {
		return err
	}
	defer u.close()

	inj := NewUnicodeInjector(opts.Injector, u)
	rr := llm.NewReranker()
	srv := llm.NewServerManager()
	defer srv.Stop()
	if cfg.LLM.Enabled && cfg.LLM.AutoStart {
		go srv.StartIfNeeded(cfg.LLM, rr)
	}

	comp := composer.New(dec, rr)
	events := make(chan queuedEv, 128)

	var enabled atomic.Bool
	var hasText atomic.Bool
	enabled.Store(cfg.StartEnabled)

	// Open all matching keyboard devices.
	var mu sync.Mutex
	openFiles := make([]*os.File, 0, len(devs))
	for _, p := range devs {
		f, err := os.OpenFile(p, os.O_RDONLY, 0)
		if err != nil {
			continue
		}
		openFiles = append(openFiles, f)
	}
	if len(openFiles) == 0 {
		return fmt.Errorf("failed to open any keyboard device in %v (run scripts/install-linux.sh or add user to 'input' group)", devs)
	}
	defer func() {
		mu.Lock()
		for _, f := range openFiles {
			_ = ioctl(f.Fd(), eviocGrab, 0)
			_ = f.Close()
		}
		mu.Unlock()
	}()

	setGrab := func(on bool) {
		val := uintptr(0)
		if on {
			val = 1
		}
		mu.Lock()
		for _, f := range openFiles {
			_ = ioctl(f.Fd(), eviocGrab, val)
		}
		mu.Unlock()
	}

	if enabled.Load() {
		setGrab(true)
	}

	toggle := func() {
		on := !enabled.Load()
		enabled.Store(on)
		setGrab(on)
		events <- queuedEv{kind: evResetIn}
		hasText.Store(false)
		if on {
			if !opts.Quiet {
				fmt.Println("[Naimer FA] فعال شد (۱۰ کلید فارسی)")
			}
			notifyDesktop("Naimer FA", "فعال شد (۱۰ کلید فارسی)")
		} else {
			if !opts.Quiet {
				fmt.Println("[Naimer FA] غیرفعال شد")
			}
			notifyDesktop("Naimer FA", "غیرفعال شد")
		}
	}

	// Ensure settings.json exists.
	_ = config.Save(cfg)

	if !opts.Quiet {
		vN, bN, tN, f4N, bbN, btN, skN := dec.Stats()
		fmt.Printf("Naimer FA (Linux) | layout=%s | injector=%s | devices=%d | V=%d bi=%d tri=%d 4g=%d bbi=%d btri=%d skip=%d\n",
			dec.Layout().Name, inj.Mode(), len(openFiles), vN, bN, tN, f4N, bbN, btN, skN)
		fmt.Println("دو بار Alt سمت راست (Right Alt) را بزنید تا کیبورد فعال/غیرفعال شود. خروج: Ctrl+C")
	}

	// Worker goroutine applies decoding and Unicode injection off the evdev read path.
	doneWorker := make(chan struct{})
	go func() {
		defer close(doneWorker)
		for ev := range events {
			var edit composer.Edit
			switch ev.kind {
			case evResetIn:
				comp.Reset()
				hasText.Store(false)
				continue
			case evKeyIn:
				edit = comp.OnKey(ev.key, ev.shifted)
			case evSpaceIn:
				edit = comp.OnSpace()
			case evZWNJIn:
				edit = comp.OnZWNJ()
			case evBackIn:
				edit = comp.OnBackspace()
			case evEnterIn:
				edit = comp.OnEnter()
				if edit.Backspaces > 0 {
					inj.SendBackspaces(edit.Backspaces)
				}
				if edit.Insert != "" {
					inj.SendText(edit.Insert)
				}
				inj.SendEnter()
				hasText.Store(false)
				continue
			case evCycleWordIn:
				edit = comp.CycleLastWord()
			case evCycleLineIn:
				edit = comp.CycleLine()
			}
			if edit.Backspaces > 0 {
				inj.SendBackspaces(edit.Backspaces)
			}
			if edit.Insert != "" {
				inj.SendText(edit.Insert)
			}
			hasText.Store(!comp.IsEmpty())
		}
	}()

	// Shared modifier/chord state protected by stateMu (multiple physical keyboards possible).
	var stateMu sync.Mutex
	var (
		lShiftDown, rShiftDown bool
		lCtrlDown, rCtrlDown   bool
		lAltDown, rAltDown     bool
		lMetaDown, rMetaDown   bool
		shiftFirst             int
		shiftOtherKey          bool
		rAltAlone              bool
		lastRAltUp             time.Time
		win                    = time.Duration(cfg.DoubleTapMs) * time.Millisecond
	)

	stopCh := make(chan struct{})
	var wg sync.WaitGroup
	for _, f := range openFiles {
		wg.Add(1)
		go func(dev *os.File) {
			defer wg.Done()
			var buf [24]byte
			for {
				select {
				case <-stopCh:
					return
				default:
				}
				n, err := dev.Read(buf[:])
				if err != nil || n != 24 {
					return
				}
				typ := binary.LittleEndian.Uint16(buf[16:18])
				if typ != evKey {
					continue
				}
				code := binary.LittleEndian.Uint16(buf[18:20])
				val := int32(binary.LittleEndian.Uint32(buf[20:24]))
				isDown := val == 1
				isRepeat := val == 2
				isUp := val == 0

				forward := func() {
					if enabled.Load() {
						_ = u.emit(typ, code, val)
						_ = u.sync()
					}
				}

				stateMu.Lock()
				// Track Right Alt double-tap toggle.
				if code == keyRightAlt {
					if isDown {
						rAltDown = true
						rAltAlone = true
					} else if isUp {
						rAltDown = false
						fire := false
						if rAltAlone {
							now := time.Now()
							if !lastRAltUp.IsZero() && now.Sub(lastRAltUp) <= win {
								lastRAltUp = time.Time{}
								fire = true
							} else {
								lastRAltUp = now
							}
						}
						rAltAlone = false
						stateMu.Unlock()
						if fire {
							toggle()
							continue
						}
						forward()
						continue
					}
					stateMu.Unlock()
					forward()
					continue
				}
				if isDown {
					rAltAlone = false
				}

				// Track modifiers.
				switch code {
				case keyLeftCtrl:
					lCtrlDown = isDown || isRepeat
					stateMu.Unlock()
					forward()
					continue
				case keyRightCtrl:
					rCtrlDown = isDown || isRepeat
					stateMu.Unlock()
					forward()
					continue
				case keyLeftAlt:
					lAltDown = isDown || isRepeat
					stateMu.Unlock()
					forward()
					continue
				case keyLeftMeta:
					lMetaDown = isDown || isRepeat
					stateMu.Unlock()
					forward()
					continue
				case keyRightMeta:
					rMetaDown = isDown || isRepeat
					stateMu.Unlock()
					forward()
					continue
				case keyLeftShift, keyRightShft:
					var fireCycle int
					if isDown {
						if code == keyLeftShift {
							if !lShiftDown {
								lShiftDown = true
								if !rShiftDown {
									shiftFirst = 1
									shiftOtherKey = false
								}
							}
						} else {
							if !rShiftDown {
								rShiftDown = true
								if !lShiftDown {
									shiftFirst = 2
									shiftOtherKey = false
								}
							}
						}
					} else if isUp {
						both := lShiftDown && rShiftDown
						if code == keyLeftShift {
							lShiftDown = false
						} else {
							rShiftDown = false
						}
						if both && !shiftOtherKey && enabled.Load() && hasText.Load() {
							fireCycle = shiftFirst
							shiftOtherKey = true
						}
						if !lShiftDown && !rShiftDown {
							shiftFirst = 0
							shiftOtherKey = false
						}
					}
					stateMu.Unlock()
					if fireCycle == 1 {
						events <- queuedEv{kind: evCycleWordIn}
					} else if fireCycle == 2 {
						events <- queuedEv{kind: evCycleLineIn}
					}
					forward()
					continue
				}

				if isDown && (lShiftDown || rShiftDown) {
					shiftOtherKey = true
				}
				if !enabled.Load() {
					stateMu.Unlock()
					continue
				}

				// Pass through shortcuts with Ctrl/Alt/Super.
				if lCtrlDown || rCtrlDown || lAltDown || rAltDown || lMetaDown || rMetaDown {
					if isDown && hasText.Load() {
						hasText.Store(false)
						events <- queuedEv{kind: evResetIn}
					}
					stateMu.Unlock()
					forward()
					continue
				}

				shifted := lShiftDown || rShiftDown
				stateMu.Unlock()

				if !isDown && !isRepeat {
					// Key-up for non-modifier keys we handle is swallowed.
					if _, ok := evdevCodeToQWERTY(code); ok || code == keySpace || code == keyBackspace || code == keyEnter {
						continue
					}
					forward()
					continue
				}

				switch code {
				case keySpace:
					if shifted {
						events <- queuedEv{kind: evZWNJIn}
					} else if hasText.Load() {
						events <- queuedEv{kind: evSpaceIn}
					} else {
						forward()
					}
					continue
				case keyBackspace:
					if hasText.Load() {
						events <- queuedEv{kind: evBackIn}
					} else {
						forward()
					}
					continue
				case keyEnter:
					if hasText.Load() {
						events <- queuedEv{kind: evEnterIn}
					} else {
						forward()
					}
					continue
				case keyTab, keyEsc, keyLeft, keyRight, keyUp, keyDown, keyHome, keyEnd, keyDelete, keyPageUp, keyPageDown:
					if hasText.Load() {
						hasText.Store(false)
						events <- queuedEv{kind: evResetIn}
					}
					forward()
					continue
				}

				if ch, ok := evdevCodeToQWERTY(code); ok {
					hasText.Store(true)
					events <- queuedEv{kind: evKeyIn, key: ch, shifted: shifted}
					continue
				}
				forward()
			}
		}(f)
	}

	// Wait for SIGINT / SIGTERM to ungrab keyboards cleanly.
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	<-sigCh

	close(stopCh)
	setGrab(false)
	close(events)
	<-doneWorker
	return nil
}

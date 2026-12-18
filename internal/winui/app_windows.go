//go:build windows

package winui

import (
	"fmt"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"github.com/naimer-fa/naimer-fa/internal/composer"
	"github.com/naimer-fa/naimer-fa/internal/config"
	"github.com/naimer-fa/naimer-fa/internal/decoder"
	"github.com/naimer-fa/naimer-fa/internal/llm"
)

const (
	cmdToggle   = 1001
	cmdISIRI10  = 1002
	cmdISIRI11  = 1003
	cmdLegacy10 = 1004
	cmdOverlay  = 1005
	cmdSlips    = 1006
	cmdLearn    = 1007
	cmdLLM      = 1008
	cmdZWNJ     = 1009
	cmdOpenCfg  = 1010
	cmdClearMem = 1011
	cmdExit     = 1012
	cmdSplit    = 1013
	cmdModels   = 1014
)

type keyEventKind int

const (
	evKey keyEventKind = iota
	evSpace
	evZWNJ
	evBackspace
	evEnter
	evCycleWord
	evCycleLine
	evReset
)

type keyEvent struct {
	kind    keyEventKind
	key     byte
	shifted bool
}

// App manages the Windows keyboard hook, system tray icon, overlay bar, and decoder worker.
type App struct {
	dec      *decoder.Decoder
	comp     *composer.Composer
	rr       *llm.Reranker
	srv      *llm.ServerManager
	cfg      config.Config
	cfgMu    sync.RWMutex
	enabled  atomic.Bool
	hasText  atomic.Bool
	hwnd     uintptr
	kbHook   uintptr
	msHook   uintptr
	iconOn   uintptr
	iconOff  uintptr
	ov       *overlay
	events   chan keyEvent
	lastFg   uintptr

	// Modifier state (only touched on hook thread)
	lShiftDown    bool
	rShiftDown    bool
	shiftFirst    int // 1 = left, 2 = right
	shiftOtherKey bool
	lastRAltUp    time.Time
	rAltAlone     bool

	// Overlay payload posted to UI thread
	uiMu     sync.Mutex
	uiCands  []string
	uiStatus string
}

var activeApp *App

// Run starts the Windows tray application and blocks until the user exits.
func Run(cfg config.Config, dec *decoder.Decoder) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	rr := llm.NewReranker()
	srv := llm.NewServerManager()
	a := &App{
		dec:    dec,
		rr:     rr,
		srv:    srv,
		comp:   composer.New(dec, rr),
		cfg:    cfg,
		events: make(chan keyEvent, 128),
	}
	a.enabled.Store(cfg.StartEnabled)
	activeApp = a
	defer srv.Stop()
	if cfg.LLM.Enabled && cfg.LLM.AutoStart {
		go srv.StartIfNeeded(cfg.LLM, rr)
	}

	hInst, _, _ := procGetModuleHandleW.Call(0)
	clsName := utf16Ptr("NaimerFATrayHost")
	wc := wndClassExW{
		CbSize:        uint32(unsafe.Sizeof(wndClassExW{})),
		LpfnWndProc:   syscall.NewCallback(trayWndProc),
		HInstance:     hInst,
		LpszClassName: clsName,
	}
	procRegisterClassExW.Call(uintptr(unsafe.Pointer(&wc)))

	hwnd, _, err := procCreateWindowExW.Call(
		0, uintptr(unsafe.Pointer(clsName)),
		uintptr(unsafe.Pointer(utf16Ptr("Naimer FA"))),
		0, 0, 0, 0, 0, 0, 0, hInst, 0,
	)
	if hwnd == 0 {
		return fmt.Errorf("create tray host window: %w", err)
	}
	a.hwnd = hwnd
	defer procDestroyWindow.Call(hwnd)

	a.iconOn = createBadgeIcon(true)
	a.iconOff = createBadgeIcon(false)
	defer procDestroyIcon.Call(a.iconOn)
	defer procDestroyIcon.Call(a.iconOff)

	a.addTrayIcon()
	defer a.removeTrayIcon()

	a.ov, _ = newOverlay(hInst)
	defer a.ov.destroy()

	// Ensure default settings.json exists for easy editing.
	_ = config.Save(cfg)

	kbHook, _, err := procSetWindowsHookExW.Call(whKeyboardLL, syscall.NewCallback(lowLevelKeyboardProc), hInst, 0)
	if kbHook == 0 {
		return fmt.Errorf("install keyboard hook: %w", err)
	}
	a.kbHook = kbHook
	defer procUnhookWindowsHookEx.Call(kbHook)

	msHook, _, _ := procSetWindowsHookExW.Call(whMouseLL, syscall.NewCallback(lowLevelMouseProc), hInst, 0)
	a.msHook = msHook
	if msHook != 0 {
		defer procUnhookWindowsHookEx.Call(msHook)
	}

	go a.workerLoop()

	if cfg.StartEnabled {
		a.flashStatus("ن | کیبورد فعال شد (۱۰ کلید فارسی)", 1800*time.Millisecond)
	} else {
		a.flashStatus("ن | آماده — دو بار Alt راست بزنید", 2200*time.Millisecond)
	}

	var m msg
	for {
		ret, _, _ := procGetMessageW.Call(uintptr(unsafe.Pointer(&m)), 0, 0, 0)
		if int32(ret) <= 0 {
			break
		}
		procTranslateMessage.Call(uintptr(unsafe.Pointer(&m)))
		procDispatchMessageW.Call(uintptr(unsafe.Pointer(&m)))
	}
	close(a.events)
	return nil
}

func (a *App) getCfg() config.Config {
	a.cfgMu.RLock()
	defer a.cfgMu.RUnlock()
	return a.cfg
}

func (a *App) setCfg(fn func(*config.Config)) {
	a.cfgMu.Lock()
	fn(&a.cfg)
	cfg := a.cfg
	a.cfgMu.Unlock()
	a.dec.UpdateConfig(cfg)
	_ = config.Save(cfg)
}

func (a *App) toggleEnabled() {
	on := !a.enabled.Load()
	a.enabled.Store(on)
	a.enqueue(keyEvent{kind: evReset})
	a.updateTrayIcon()
	if on {
		a.flashStatus("ن | فعال شد", 1200*time.Millisecond)
	} else {
		a.flashStatus("ن | غیرفعال شد", 1000*time.Millisecond)
	}
}

func (a *App) enqueue(ev keyEvent) {
	select {
	case a.events <- ev:
	default:
	}
}

func (a *App) workerLoop() {
	for ev := range a.events {
		var edit composer.Edit
		switch ev.kind {
		case evReset:
			a.comp.Reset()
			a.hasText.Store(false)
			a.postUI(nil, "")
			continue
		case evKey:
			edit = a.comp.OnKey(ev.key, ev.shifted)
		case evSpace:
			edit = a.comp.OnSpace()
		case evZWNJ:
			edit = a.comp.OnZWNJ()
		case evBackspace:
			edit = a.comp.OnBackspace()
		case evEnter:
			edit = a.comp.OnEnter()
			if edit.Backspaces > 0 {
				sendBackspaces(edit.Backspaces)
			}
			if edit.Insert != "" {
				sendUnicode(edit.Insert)
			}
			sendVK(vkReturn)
			a.hasText.Store(false)
			a.postUI(nil, "")
			continue
		case evCycleWord:
			edit = a.comp.CycleLastWord()
		case evCycleLine:
			edit = a.comp.CycleLine()
		}

		if edit.Backspaces > 0 {
			sendBackspaces(edit.Backspaces)
		}
		if edit.Insert != "" {
			sendUnicode(edit.Insert)
		}
		a.hasText.Store(!a.comp.IsEmpty())
		if a.comp.IsEmpty() {
			a.postUI(nil, "")
		} else {
			a.postUI(edit.Candidates, "")
		}
	}
}

func (a *App) postUI(cands []string, status string) {
	a.uiMu.Lock()
	a.uiCands = cands
	a.uiStatus = status
	a.uiMu.Unlock()
	procPostMessageW.Call(a.hwnd, wmUpdateUI, 0, 0)
}

func (a *App) flashStatus(status string, d time.Duration) {
	a.postUI(nil, status)
	go func() {
		time.Sleep(d)
		a.uiMu.Lock()
		same := a.uiStatus == status
		if same {
			a.uiStatus = ""
		}
		a.uiMu.Unlock()
		if same {
			procPostMessageW.Call(a.hwnd, wmUpdateUI, 0, 0)
		}
	}()
}

func (a *App) addTrayIcon() {
	nid := a.buildNID()
	procShellNotifyIconW.Call(nimAdd, uintptr(unsafe.Pointer(&nid)))
}

func (a *App) updateTrayIcon() {
	nid := a.buildNID()
	procShellNotifyIconW.Call(nimModify, uintptr(unsafe.Pointer(&nid)))
}

func (a *App) removeTrayIcon() {
	nid := notifyIconDataW{
		CbSize: uint32(unsafe.Sizeof(notifyIconDataW{})),
		HWnd:   a.hwnd,
		UID:    1,
	}
	procShellNotifyIconW.Call(nimDelete, uintptr(unsafe.Pointer(&nid)))
}

func (a *App) buildNID() notifyIconDataW {
	icon := a.iconOff
	tip := "Naimer FA v0.5 — غیرفعال (Alt راست ×۲)"
	if a.enabled.Load() {
		icon = a.iconOn
		tip = "Naimer FA v0.5 — فعال (۱۰ کلید فارسی)"
	}
	nid := notifyIconDataW{
		CbSize:           uint32(unsafe.Sizeof(notifyIconDataW{})),
		HWnd:             a.hwnd,
		UID:              1,
		UFlags:           nifMsg | nifIcon | nifTip,
		UCallbackMessage: wmTrayIcon,
		HIcon:            icon,
	}
	u16, _ := syscall.UTF16FromString(tip)
	copy(nid.SzTip[:], u16)
	return nid
}

func (a *App) showTrayMenu() {
	menu, _, _ := procCreatePopupMenu.Call()
	defer procDestroyMenu.Call(menu)

	cfg := a.getCfg()
	add := func(id uintptr, label string, checked bool) {
		flags := uintptr(mfString)
		if checked {
			flags |= mfChecked
		}
		procAppendMenuW.Call(menu, flags, id, uintptr(unsafe.Pointer(utf16Ptr(label))))
	}
	sep := func() {
		procAppendMenuW.Call(menu, mfSeparator, 0, 0)
	}

	add(cmdToggle, "فعال / غیرفعال (Alt راست ×۲)", a.enabled.Load())
	sep()
	add(cmdISIRI10, "چیدمان استاندارد ۱۰ کلید (ISIRI)", cfg.Layout == "isiri10")
	add(cmdISIRI11, "چیدمان استاندارد ۱۱ کلید (+ گ)", cfg.Layout == "isiri11")
	add(cmdLegacy10, "چیدمان قدیمی ویندوز ۱۰ کلید", cfg.Layout == "legacy10")
	sep()
	add(cmdOverlay, "نوار پیشنهاد شناور", cfg.ShowOverlay)
	add(cmdSlips, "تصحیح لغزش تایپ", cfg.EnableSlips)
	add(cmdSplit, "جداکردن خودکار فاصله جاافتاده", cfg.EnableSplit)
	add(cmdZWNJ, "نیم‌فاصله خودکار (می‌شود)", cfg.AutoZWNJ)
	add(cmdLearn, "یادگیری محلی کلمات و جملات", cfg.EnableLearn)
	llmLabel := "هوش مصنوعی محلی (llama.cpp / Ollama)"
	if cfg.LLM.Enabled {
		if a.rr.HealthCheck(cfg.LLM) {
			llmLabel = "هوش مصنوعی محلی — متصل ✓"
		} else {
			llmLabel = "هوش مصنوعی محلی — سرور یافت نشد"
		}
	}
	add(cmdLLM, llmLabel, cfg.LLM.Enabled)
	sep()
	add(cmdModels, "باز کردن پوشه مدل‌ها (GGUF)...", false)
	add(cmdOpenCfg, "باز کردن فایل تنظیمات...", false)
	add(cmdClearMem, "پاک کردن حافظه یادگیری", false)
	sep()
	add(cmdExit, "خروج", false)

	var pt point
	procGetCursorPos.Call(uintptr(unsafe.Pointer(&pt)))
	procSetForegroundWindow.Call(a.hwnd)
	procTrackPopupMenu.Call(menu, tpmRightButton|tpmBottomAlign, uintptr(pt.X), uintptr(pt.Y), 0, a.hwnd, 0)
	procPostMessageW.Call(a.hwnd, wmNull, 0, 0)
}

func (a *App) handleCommand(id int) {
	switch id {
	case cmdToggle:
		a.toggleEnabled()
	case cmdISIRI10:
		a.setCfg(func(c *config.Config) { c.Layout = "isiri10" })
		a.enqueue(keyEvent{kind: evReset})
	case cmdISIRI11:
		a.setCfg(func(c *config.Config) { c.Layout = "isiri11" })
		a.enqueue(keyEvent{kind: evReset})
	case cmdLegacy10:
		a.setCfg(func(c *config.Config) { c.Layout = "legacy10" })
		a.enqueue(keyEvent{kind: evReset})
	case cmdOverlay:
		a.setCfg(func(c *config.Config) { c.ShowOverlay = !c.ShowOverlay })
		procPostMessageW.Call(a.hwnd, wmUpdateUI, 0, 0)
	case cmdSlips:
		a.setCfg(func(c *config.Config) { c.EnableSlips = !c.EnableSlips })
	case cmdSplit:
		a.setCfg(func(c *config.Config) { c.EnableSplit = !c.EnableSplit })
	case cmdZWNJ:
		a.setCfg(func(c *config.Config) { c.AutoZWNJ = !c.AutoZWNJ })
	case cmdLearn:
		a.setCfg(func(c *config.Config) { c.EnableLearn = !c.EnableLearn })
	case cmdLLM:
		a.setCfg(func(c *config.Config) { c.LLM.Enabled = !c.LLM.Enabled })
		c := a.getCfg()
		if c.LLM.Enabled {
			go func() {
				if c.LLM.AutoStart {
					a.srv.StartIfNeeded(c.LLM, a.rr)
				}
				time.Sleep(300 * time.Millisecond)
				if a.rr.HealthCheck(c.LLM) {
					a.flashStatus("ن | هوش مصنوعی محلی متصل شد ✓", 1800*time.Millisecond)
				} else {
					a.flashStatus("ن | LLM روشن شد — setup-neural-windows.ps1 را اجرا کنید", 2800*time.Millisecond)
				}
			}()
		} else {
			a.srv.Stop()
		}
	case cmdModels:
		_ = os.MkdirAll(config.ModelsDir(), 0o700)
		procShellExecuteW.Call(0, uintptr(unsafe.Pointer(utf16Ptr("open"))), uintptr(unsafe.Pointer(utf16Ptr(config.ModelsDir()))), 0, 0, 1)
	case cmdOpenCfg:
		_ = config.Save(a.getCfg())
		procShellExecuteW.Call(0, uintptr(unsafe.Pointer(utf16Ptr("open"))), uintptr(unsafe.Pointer(utf16Ptr(config.SettingsPath()))), 0, 0, 1)
	case cmdClearMem:
		a.dec.ClearLearned()
		a.flashStatus("ن | حافظه یادگیری پاک شد", 1400*time.Millisecond)
	case cmdExit:
		procPostQuitMessage.Call(0)
	}
}

func trayWndProc(hwnd uintptr, umsg uint32, wParam, lParam uintptr) uintptr {
	a := activeApp
	if a != nil {
		switch umsg {
		case wmTrayIcon:
			if lParam == wmRButtonUp {
				a.showTrayMenu()
			} else if lParam == wmLButtonDbl {
				a.toggleEnabled()
			}
			return 0
		case wmCommand:
			a.handleCommand(int(wParam & 0xFFFF))
			return 0
		case wmUpdateUI:
			a.uiMu.Lock()
			cands := a.uiCands
			status := a.uiStatus
			a.uiMu.Unlock()
			a.ov.update(a.enabled.Load(), a.getCfg().ShowOverlay, cands, status)
			return 0
		case wmDestroy:
			procPostQuitMessage.Call(0)
			return 0
		}
	}
	ret, _, _ := procDefWindowProcW.Call(hwnd, uintptr(umsg), wParam, lParam)
	return ret
}

func lowLevelMouseProc(nCode int32, wParam, lParam uintptr) uintptr {
	a := activeApp
	if nCode >= 0 && a != nil && a.enabled.Load() {
		if wParam == wmLButtonDown || wParam == wmRButtonDown {
			if a.hasText.Load() {
				a.hasText.Store(false)
				a.enqueue(keyEvent{kind: evReset})
			}
		}
	}
	ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
	return ret
}

func lowLevelKeyboardProc(nCode int32, wParam, lParam uintptr) uintptr {
	a := activeApp
	if nCode < 0 || a == nil {
		ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
		return ret
	}

	kb := (*kbdLLHookStruct)(unsafe.Pointer(lParam))
	if kb.DwExtraInfo == injectedTag || kb.Flags&llkhfInjected != 0 {
		ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
		return ret
	}

	vk := int(kb.VkCode)
	isDown := wParam == wmKeyDown || wParam == wmSysKeyDown
	isUp := wParam == wmKeyUp || wParam == wmSysKeyUp

	// Double-tap Right Alt toggles Naimer FA on/off (just like Right Option on Mac).
	if vk == vkRMenu {
		if isDown {
			a.rAltAlone = true
		} else if isUp {
			if a.rAltAlone {
				now := time.Now()
				win := time.Duration(a.getCfg().DoubleTapMs) * time.Millisecond
				if !a.lastRAltUp.IsZero() && now.Sub(a.lastRAltUp) <= win {
					a.lastRAltUp = time.Time{}
					a.toggleEnabled()
					return 1
				}
				a.lastRAltUp = now
			}
			a.rAltAlone = false
		}
		ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
		return ret
	}
	if isDown && vk != vkLControl { // ignore AltGr's synthetic LCtrl
		a.rAltAlone = false
	}

	// Track Left/Right Shift chord for cycling alternatives (when enabled).
	if vk == vkLShift || vk == vkRShift {
		if isDown {
			if vk == vkLShift {
				if !a.lShiftDown {
					a.lShiftDown = true
					if !a.rShiftDown {
						a.shiftFirst = 1
						a.shiftOtherKey = false
					}
				}
			} else {
				if !a.rShiftDown {
					a.rShiftDown = true
					if !a.lShiftDown {
						a.shiftFirst = 2
						a.shiftOtherKey = false
					}
				}
			}
		} else if isUp {
			bothWereDown := a.lShiftDown && a.rShiftDown
			if vk == vkLShift {
				a.lShiftDown = false
			} else {
				a.rShiftDown = false
			}
			if bothWereDown && !a.shiftOtherKey && a.enabled.Load() && a.hasText.Load() {
				if a.shiftFirst == 1 {
					a.enqueue(keyEvent{kind: evCycleWord})
				} else if a.shiftFirst == 2 {
					a.enqueue(keyEvent{kind: evCycleLine})
				}
				a.shiftOtherKey = true // avoid firing twice when second shift lifts
			}
			if !a.lShiftDown && !a.rShiftDown {
				a.shiftFirst = 0
				a.shiftOtherKey = false
			}
		}
		ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
		return ret
	}

	if isDown && (a.lShiftDown || a.rShiftDown) {
		a.shiftOtherKey = true
	}

	if !a.enabled.Load() {
		ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
		return ret
	}

	// If foreground window changed, reset composing buffer.
	if isDown {
		fg, _, _ := procGetForegroundWindow.Call()
		if fg != a.lastFg {
			a.lastFg = fg
			if a.hasText.Load() {
				a.hasText.Store(false)
				a.enqueue(keyEvent{kind: evReset})
			}
		}
	}

	// Pass through Ctrl / Alt / Win shortcuts (and reset composing buffer).
	ctrlDown := isKeyDown(vkControl) || isKeyDown(vkLControl) || isKeyDown(vkRControl)
	altDown := isKeyDown(vkMenu) || isKeyDown(vkLMenu) || isKeyDown(vkRMenu)
	winDown := isKeyDown(vkLWin) || isKeyDown(vkRWin)
	if ctrlDown || altDown || winDown {
		if isDown && a.hasText.Load() && vk != vkControl && vk != vkLControl && vk != vkRControl && vk != vkMenu && vk != vkLMenu && vk != vkRMenu && vk != vkLWin && vk != vkRWin {
			a.hasText.Store(false)
			a.enqueue(keyEvent{kind: evReset})
		}
		ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
		return ret
	}

	if !isDown {
		ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
		return ret
	}

	shifted := a.lShiftDown || a.rShiftDown || isKeyDown(vkShift)

	switch vk {
	case vkSpace:
		if shifted {
			a.enqueue(keyEvent{kind: evZWNJ})
			return 1
		}
		if a.hasText.Load() {
			a.enqueue(keyEvent{kind: evSpace})
			return 1
		}
		ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
		return ret

	case vkBack:
		if a.hasText.Load() {
			a.enqueue(keyEvent{kind: evBackspace})
			return 1
		}
		ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
		return ret

	case vkReturn:
		if a.hasText.Load() {
			a.enqueue(keyEvent{kind: evEnter})
			return 1
		}
		ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
		return ret

	case vkTab, vkEscape, vkLeft, vkRight, vkUp, vkDown, vkHome, vkEnd, vkDelete, vkPrior, vkNext:
		if a.hasText.Load() {
			a.hasText.Store(false)
			a.enqueue(keyEvent{kind: evReset})
		}
		ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
		return ret
	}

	if ch, ok := vkToQWERTY(vk); ok {
		a.hasText.Store(true)
		a.enqueue(keyEvent{kind: evKey, key: ch, shifted: shifted})
		return 1
	}

	ret, _, _ := procCallNextHookEx.Call(0, uintptr(nCode), wParam, lParam)
	return ret
}

func vkToQWERTY(vk int) (byte, bool) {
	if vk >= 'A' && vk <= 'Z' {
		return byte(vk + ('a' - 'A')), true
	}
	switch vk {
	case vkOem1:
		return ';', true
	case vkOem7:
		return '\'', true
	case vkOemComma:
		return ',', true
	case vkOemPer:
		return '.', true
	case vkOem2:
		return '/', true
	case vkOem4:
		return '[', true
	case vkOem6:
		return ']', true
	case vkOem5:
		return '\\', true
	default:
		return 0, false
	}
}

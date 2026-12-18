//go:build windows

package winui

import (
	"syscall"
	"unsafe"
)

var (
	user32   = syscall.NewLazyDLL("user32.dll")
	kernel32 = syscall.NewLazyDLL("kernel32.dll")
	shell32  = syscall.NewLazyDLL("shell32.dll")
	gdi32    = syscall.NewLazyDLL("gdi32.dll")

	procSetWindowsHookExW          = user32.NewProc("SetWindowsHookExW")
	procUnhookWindowsHookEx        = user32.NewProc("UnhookWindowsHookEx")
	procCallNextHookEx             = user32.NewProc("CallNextHookEx")
	procSendInput                  = user32.NewProc("SendInput")
	procGetMessageW                = user32.NewProc("GetMessageW")
	procTranslateMessage           = user32.NewProc("TranslateMessage")
	procDispatchMessageW           = user32.NewProc("DispatchMessageW")
	procPostQuitMessage            = user32.NewProc("PostQuitMessage")
	procPostMessageW               = user32.NewProc("PostMessageW")
	procDefWindowProcW             = user32.NewProc("DefWindowProcW")
	procRegisterClassExW           = user32.NewProc("RegisterClassExW")
	procCreateWindowExW            = user32.NewProc("CreateWindowExW")
	procDestroyWindow              = user32.NewProc("DestroyWindow")
	procShowWindow                 = user32.NewProc("ShowWindow")
	procSetWindowPos               = user32.NewProc("SetWindowPos")
	procInvalidateRect             = user32.NewProc("InvalidateRect")
	procBeginPaint                 = user32.NewProc("BeginPaint")
	procEndPaint                   = user32.NewProc("EndPaint")
	procFillRect                   = user32.NewProc("FillRect")
	procDrawTextW                  = user32.NewProc("DrawTextW")
	procSetLayeredWindowAttributes = user32.NewProc("SetLayeredWindowAttributes")
	procGetSystemMetrics           = user32.NewProc("GetSystemMetrics")
	procCreatePopupMenu            = user32.NewProc("CreatePopupMenu")
	procDestroyMenu                = user32.NewProc("DestroyMenu")
	procAppendMenuW                = user32.NewProc("AppendMenuW")
	procTrackPopupMenu             = user32.NewProc("TrackPopupMenu")
	procSetForegroundWindow        = user32.NewProc("SetForegroundWindow")
	procGetCursorPos               = user32.NewProc("GetCursorPos")
	procGetAsyncKeyState           = user32.NewProc("GetAsyncKeyState")
	procCreateIconIndirect         = user32.NewProc("CreateIconIndirect")
	procDestroyIcon                = user32.NewProc("DestroyIcon")
	procGetDC                      = user32.NewProc("GetDC")
	procReleaseDC                  = user32.NewProc("ReleaseDC")
	procGetForegroundWindow        = user32.NewProc("GetForegroundWindow")
	procMessageBoxW                = user32.NewProc("MessageBoxW")

	procGetModuleHandleW = kernel32.NewProc("GetModuleHandleW")

	procShellNotifyIconW = shell32.NewProc("Shell_NotifyIconW")
	procShellExecuteW    = shell32.NewProc("ShellExecuteW")

	procCreateCompatibleDC     = gdi32.NewProc("CreateCompatibleDC")
	procDeleteDC               = gdi32.NewProc("DeleteDC")
	procCreateCompatibleBitmap = gdi32.NewProc("CreateCompatibleBitmap")
	procCreateBitmap           = gdi32.NewProc("CreateBitmap")
	procSelectObject           = gdi32.NewProc("SelectObject")
	procDeleteObject           = gdi32.NewProc("DeleteObject")
	procCreateSolidBrush       = gdi32.NewProc("CreateSolidBrush")
	procCreatePen              = gdi32.NewProc("CreatePen")
	procRoundRect              = gdi32.NewProc("RoundRect")
	procCreateFontW            = gdi32.NewProc("CreateFontW")
	procSetTextColor           = gdi32.NewProc("SetTextColor")
	procSetBkMode              = gdi32.NewProc("SetBkMode")
)

const (
	whKeyboardLL = 13
	whMouseLL    = 14

	wmNull        = 0x0000
	wmDestroy     = 0x0002
	wmPaint       = 0x000F
	wmKeyDown     = 0x0100
	wmKeyUp       = 0x0101
	wmSysKeyDown  = 0x0104
	wmSysKeyUp    = 0x0105
	wmCommand     = 0x0111
	wmLButtonDown = 0x0201
	wmRButtonDown = 0x0204
	wmRButtonUp   = 0x0205
	wmLButtonDbl  = 0x0203
	wmApp         = 0x8000
	wmTrayIcon    = wmApp + 1
	wmUpdateUI    = wmApp + 2

	llkhfInjected = 0x10

	inputKeyboard    = 1
	keyeventfKeyUp   = 0x0002
	keyeventfUnicode = 0x0004

	vkBack     = 0x08
	vkTab      = 0x09
	vkReturn   = 0x0D
	vkShift    = 0x10
	vkControl  = 0x11
	vkMenu     = 0x12
	vkEscape   = 0x1B
	vkSpace    = 0x20
	vkLeft     = 0x25
	vkUp       = 0x26
	vkRight    = 0x27
	vkDown     = 0x28
	vkDelete   = 0x2E
	vkHome     = 0x24
	vkEnd      = 0x23
	vkPrior    = 0x21
	vkNext     = 0x22
	vkLWin     = 0x5B
	vkRWin     = 0x5C
	vkLShift   = 0xA0
	vkRShift   = 0xA1
	vkLControl = 0xA2
	vkRControl = 0xA3
	vkLMenu    = 0xA4
	vkRMenu    = 0xA5
	vkOem1     = 0xBA // ;
	vkOemPlus  = 0xBB
	vkOemComma = 0xBC // ,
	vkOemMinus = 0xBD
	vkOemPer   = 0xBE // .
	vkOem2     = 0xBF // /
	vkOem4     = 0xDB // [
	vkOem5     = 0xDC // \
	vkOem6     = 0xDD // ]
	vkOem7     = 0xDE // '

	nimAdd    = 0x00000000
	nimModify = 0x00000001
	nimDelete = 0x00000002
	nifMsg    = 0x00000001
	nifIcon   = 0x00000002
	nifTip    = 0x00000004

	mfString    = 0x00000000
	mfChecked   = 0x00000008
	mfSeparator = 0x00000800

	tpmRightButton = 0x0002
	tpmBottomAlign = 0x0020

	wsPopup         = 0x80000000
	wsExTopmost     = 0x00000008
	wsExToolWindow  = 0x00000080
	wsExLayered     = 0x00080000
	wsExNoActivate  = 0x08000000
	wsExTransparent = 0x00000020

	swHide       = 0
	swShowNA     = 8
	lwaAlpha     = 0x02
	smCxScreen   = 0
	smCyScreen   = 1
	transparent  = 1
	psSolid      = 0
	dtRight      = 0x00000002
	dtCenter     = 0x00000001
	dtVCenter    = 0x00000004
	dtSingleLine = 0x00000020
	dtRTLReading = 0x00020000
	dtNoPrefix   = 0x00000800

	injectedTag uintptr = 0x4E41494D // "NAIM"
)

type point struct {
	X, Y int32
}

type rect struct {
	Left, Top, Right, Bottom int32
}

type msg struct {
	Hwnd     uintptr
	Message  uint32
	WParam   uintptr
	LParam   uintptr
	Time     uint32
	Pt       point
	LPrivate uint32
}

type wndClassExW struct {
	CbSize        uint32
	Style         uint32
	LpfnWndProc   uintptr
	CbClsExtra    int32
	CbWndExtra    int32
	HInstance     uintptr
	HIcon         uintptr
	HCursor       uintptr
	HbrBackground uintptr
	LpszMenuName  *uint16
	LpszClassName *uint16
	HIconSm       uintptr
}

type paintStruct struct {
	Hdc        uintptr
	FErase     int32
	RcPaint    rect
	FRestore   int32
	FIncUpdate int32
	RgbReserve [32]byte
}

type kbdLLHookStruct struct {
	VkCode      uint32
	ScanCode    uint32
	Flags       uint32
	Time        uint32
	DwExtraInfo uintptr
}

type keybdInput struct {
	WVk         uint16
	WScan       uint16
	DwFlags     uint32
	Time        uint32
	DwExtraInfo uintptr
	_pad        [8]byte // match MOUSEINPUT union size on 64-bit Windows
}

type inputEvent struct {
	Type uint32
	Ki   keybdInput
}

type iconInfo struct {
	FIcon    int32
	XHotspot uint32
	YHotspot uint32
	HbmMask  uintptr
	HbmColor uintptr
}

type notifyIconDataW struct {
	CbSize           uint32
	HWnd             uintptr
	UID              uint32
	UFlags           uint32
	UCallbackMessage uint32
	HIcon            uintptr
	SzTip            [128]uint16
	DwState          uint32
	DwStateMask      uint32
	SzInfo           [256]uint16
	UVersion         uint32
	SzInfoTitle      [64]uint16
	DwInfoFlags      uint32
	GuidItem         [16]byte
	HBalloonIcon     uintptr
}

func utf16Ptr(s string) *uint16 {
	p, _ := syscall.UTF16PtrFromString(s)
	return p
}

func rgb(r, g, b byte) uintptr {
	return uintptr(r) | uintptr(g)<<8 | uintptr(b)<<16
}

func isKeyDown(vk int) bool {
	r, _, _ := procGetAsyncKeyState.Call(uintptr(vk))
	return r&0x8000 != 0
}

func sendVK(vk uint16) {
	events := [2]inputEvent{
		{Type: inputKeyboard, Ki: keybdInput{WVk: vk, DwExtraInfo: injectedTag}},
		{Type: inputKeyboard, Ki: keybdInput{WVk: vk, DwFlags: keyeventfKeyUp, DwExtraInfo: injectedTag}},
	}
	procSendInput.Call(2, uintptr(unsafe.Pointer(&events[0])), unsafe.Sizeof(events[0]))
}

func sendBackspaces(n int) {
	if n <= 0 {
		return
	}
	events := make([]inputEvent, 0, n*2)
	for i := 0; i < n; i++ {
		events = append(events,
			inputEvent{Type: inputKeyboard, Ki: keybdInput{WVk: vkBack, DwExtraInfo: injectedTag}},
			inputEvent{Type: inputKeyboard, Ki: keybdInput{WVk: vkBack, DwFlags: keyeventfKeyUp, DwExtraInfo: injectedTag}},
		)
	}
	procSendInput.Call(uintptr(len(events)), uintptr(unsafe.Pointer(&events[0])), unsafe.Sizeof(events[0]))
}

func sendUnicode(text string) {
	if text == "" {
		return
	}
	u16, err := syscall.UTF16FromString(text)
	if err != nil || len(u16) <= 1 {
		return
	}
	u16 = u16[:len(u16)-1] // strip NUL
	events := make([]inputEvent, 0, len(u16)*2)
	for _, code := range u16 {
		events = append(events,
			inputEvent{Type: inputKeyboard, Ki: keybdInput{WScan: code, DwFlags: keyeventfUnicode, DwExtraInfo: injectedTag}},
			inputEvent{Type: inputKeyboard, Ki: keybdInput{WScan: code, DwFlags: keyeventfUnicode | keyeventfKeyUp, DwExtraInfo: injectedTag}},
		)
	}
	procSendInput.Call(uintptr(len(events)), uintptr(unsafe.Pointer(&events[0])), unsafe.Sizeof(events[0]))
}

func createBadgeIcon(active bool) uintptr {
	const size = 32
	screenDC, _, _ := procGetDC.Call(0)
	memDC, _, _ := procCreateCompatibleDC.Call(screenDC)
	colorBmp, _, _ := procCreateCompatibleBitmap.Call(screenDC, size, size)
	oldBmp, _, _ := procSelectObject.Call(memDC, colorBmp)

	bg := rgb(100, 110, 125)
	if active {
		bg = rgb(16, 163, 127)
	}
	brush, _, _ := procCreateSolidBrush.Call(bg)
	pen, _, _ := procCreatePen.Call(psSolid, 1, bg)
	oldBrush, _, _ := procSelectObject.Call(memDC, brush)
	oldPen, _, _ := procSelectObject.Call(memDC, pen)
	procRoundRect.Call(memDC, 0, 0, size, size, 10, 10)

	fontH := int32(-22)
	font, _, _ := procCreateFontW.Call(
		uintptr(fontH), 0, 0, 0, 700, 0, 0, 0,
		1, 0, 0, 5, 0, uintptr(unsafe.Pointer(utf16Ptr("Segoe UI"))),
	)
	oldFont, _, _ := procSelectObject.Call(memDC, font)
	procSetBkMode.Call(memDC, transparent)
	procSetTextColor.Call(memDC, rgb(255, 255, 255))
	rc := rect{0, -2, size, size}
	label, _ := syscall.UTF16FromString("ن")
	procDrawTextW.Call(memDC, uintptr(unsafe.Pointer(&label[0])), uintptr(len(label)-1), uintptr(unsafe.Pointer(&rc)), dtCenter|dtVCenter|dtSingleLine)

	procSelectObject.Call(memDC, oldFont)
	procSelectObject.Call(memDC, oldPen)
	procSelectObject.Call(memDC, oldBrush)
	procSelectObject.Call(memDC, oldBmp)
	procDeleteObject.Call(font)
	procDeleteObject.Call(pen)
	procDeleteObject.Call(brush)
	procDeleteDC.Call(memDC)
	procReleaseDC.Call(0, screenDC)

	maskBmp, _, _ := procCreateBitmap.Call(size, size, 1, 1, 0)
	ii := iconInfo{
		FIcon:    1,
		HbmMask:  maskBmp,
		HbmColor: colorBmp,
	}
	icon, _, _ := procCreateIconIndirect.Call(uintptr(unsafe.Pointer(&ii)))
	procDeleteObject.Call(colorBmp)
	procDeleteObject.Call(maskBmp)
	return icon
}

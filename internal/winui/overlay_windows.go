//go:build windows

package winui

import (
	"fmt"
	"strings"
	"sync"
	"syscall"
	"unsafe"
)

const (
	overlayW = 540
	overlayH = 40
)

type overlay struct {
	mu      sync.RWMutex
	hwnd    uintptr
	visible bool
	enabled bool
	text    string
	font    uintptr
}

var globalOverlay *overlay

func newOverlay(hInst uintptr) (*overlay, error) {
	o := &overlay{}
	globalOverlay = o

	clsName := utf16Ptr("NaimerFAOverlay")
	wc := wndClassExW{
		CbSize:        uint32(unsafe.Sizeof(wndClassExW{})),
		LpfnWndProc:   syscall.NewCallback(overlayWndProc),
		HInstance:     hInst,
		LpszClassName: clsName,
	}
	procRegisterClassExW.Call(uintptr(unsafe.Pointer(&wc)))

	sw, _, _ := procGetSystemMetrics.Call(smCxScreen)
	sh, _, _ := procGetSystemMetrics.Call(smCyScreen)
	x := (int(sw) - overlayW) / 2
	y := int(sh) - overlayH - 68

	hwnd, _, err := procCreateWindowExW.Call(
		wsExTopmost|wsExToolWindow|wsExLayered|wsExNoActivate|wsExTransparent,
		uintptr(unsafe.Pointer(clsName)),
		uintptr(unsafe.Pointer(utf16Ptr("Naimer FA"))),
		wsPopup,
		uintptr(x), uintptr(y), overlayW, overlayH,
		0, 0, hInst, 0,
	)
	if hwnd == 0 {
		return nil, fmt.Errorf("create overlay window: %w", err)
	}
	o.hwnd = hwnd
	fontH := int32(-19)
	o.font, _, _ = procCreateFontW.Call(
		uintptr(fontH), 0, 0, 0, 500, 0, 0, 0,
		1, 0, 0, 5, 0, uintptr(unsafe.Pointer(utf16Ptr("Segoe UI"))),
	)
	procSetLayeredWindowAttributes.Call(hwnd, 0, 232, lwaAlpha)
	return o, nil
}

func (o *overlay) update(enabled, show bool, cands []string, status string) {
	if o == nil || o.hwnd == 0 {
		return
	}
	o.mu.Lock()
	o.enabled = enabled
	shouldShow := show && (len(cands) > 0 || status != "")
	var sb strings.Builder
	if status != "" {
		sb.WriteString(status)
	} else {
		sb.WriteString("ن  |  ")
		for i, c := range cands {
			if i >= 5 {
				break
			}
			if i > 0 {
				sb.WriteString("   ")
			}
			fmt.Fprintf(&sb, "%d. %s", i+1, c)
		}
	}
	o.text = sb.String()
	prevVis := o.visible
	o.visible = shouldShow
	o.mu.Unlock()

	if shouldShow {
		if !prevVis {
			procShowWindow.Call(o.hwnd, swShowNA)
		}
		procInvalidateRect.Call(o.hwnd, 0, 1)
	} else if prevVis {
		procShowWindow.Call(o.hwnd, swHide)
	}
}

func (o *overlay) destroy() {
	if o == nil {
		return
	}
	if o.hwnd != 0 {
		procDestroyWindow.Call(o.hwnd)
		o.hwnd = 0
	}
	if o.font != 0 {
		procDeleteObject.Call(o.font)
		o.font = 0
	}
}

func overlayWndProc(hwnd uintptr, umsg uint32, wParam, lParam uintptr) uintptr {
	if umsg == wmPaint && globalOverlay != nil {
		var ps paintStruct
		hdc, _, _ := procBeginPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))

		globalOverlay.mu.RLock()
		text := globalOverlay.text
		enabled := globalOverlay.enabled
		font := globalOverlay.font
		globalOverlay.mu.RUnlock()

		bg := rgb(24, 28, 36)
		border := rgb(16, 163, 127)
		if !enabled {
			border = rgb(100, 110, 125)
		}
		brush, _, _ := procCreateSolidBrush.Call(bg)
		pen, _, _ := procCreatePen.Call(psSolid, 2, border)
		oldBrush, _, _ := procSelectObject.Call(hdc, brush)
		oldPen, _, _ := procSelectObject.Call(hdc, pen)
		procRoundRect.Call(hdc, 1, 1, overlayW-1, overlayH-1, 16, 16)

		oldFont, _, _ := procSelectObject.Call(hdc, font)
		procSetBkMode.Call(hdc, transparent)
		procSetTextColor.Call(hdc, rgb(242, 246, 250))

		u16, _ := syscall.UTF16FromString(text)
		rc := rect{14, 0, overlayW - 14, overlayH}
		if len(u16) > 1 {
			procDrawTextW.Call(hdc, uintptr(unsafe.Pointer(&u16[0])), uintptr(len(u16)-1), uintptr(unsafe.Pointer(&rc)), dtCenter|dtVCenter|dtSingleLine|dtRTLReading|dtNoPrefix)
		}

		procSelectObject.Call(hdc, oldFont)
		procSelectObject.Call(hdc, oldPen)
		procSelectObject.Call(hdc, oldBrush)
		procDeleteObject.Call(pen)
		procDeleteObject.Call(brush)
		procEndPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))
		return 0
	}
	ret, _, _ := procDefWindowProcW.Call(hwnd, uintptr(umsg), wParam, lParam)
	return ret
}

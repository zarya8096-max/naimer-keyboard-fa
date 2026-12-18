#!/usr/bin/env bash
# Naimer Keyboard FA — نصب و راه‌اندازی روی لینوکس (X11 و Wayland)
set -euo pipefail

BIN_SRC="${1:-}"
INSTALL_DIR="${HOME}/.local/bin"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/NaimerFA"
SYSTEMD_DIR="${HOME}/.config/systemd/user"

mkdir -p "$INSTALL_DIR" "$CONFIG_DIR" "$SYSTEMD_DIR"

if [ -z "$BIN_SRC" ]; then
  ARCH="$(uname -m)"
  case "$ARCH" in
    x86_64|amd64) ASSET="naimer-fa-linux-amd64" ;;
    aarch64|arm64) ASSET="naimer-fa-linux-arm64" ;;
    *) echo "معماری پشتیبانی‌نشده: $ARCH"; exit 1 ;;
  esac
  if [ -f "./$ASSET" ]; then
    BIN_SRC="./$ASSET"
  elif [ -f "./naimer-fa" ]; then
    BIN_SRC="./naimer-fa"
  else
    echo "1/4) دانلود $ASSET از آخرین ریلیز گیت‌هاب..."
    curl -fsSL "https://github.com/zarya8096-max/naimer-keyboard-fa/releases/latest/download/$ASSET" -o "$INSTALL_DIR/naimer-fa"
    chmod +x "$INSTALL_DIR/naimer-fa"
  fi
fi

if [ -n "$BIN_SRC" ]; then
  echo "1/4) کپی باینری به $INSTALL_DIR/naimer-fa..."
  install -m 0755 "$BIN_SRC" "$INSTALL_DIR/naimer-fa"
fi

echo "2/4) تنظیم دسترسی input و uinput برای کاربر '$USER'..."
if ! id -nG "$USER" | grep -qw "input"; then
  sudo usermod -aG input "$USER" || true
fi

UDEV_RULE='/etc/udev/rules.d/99-naimer-fa.rules'
if [ ! -f "$UDEV_RULE" ]; then
  echo 'KERNEL=="uinput", MODE="0660", GROUP="input", OPTIONS+="static_node=uinput"' | sudo tee "$UDEV_RULE" >/dev/null
  sudo modprobe uinput 2>/dev/null || true
  sudo udevadm control --reload-rules && sudo udevadm trigger 2>/dev/null || true
fi

echo "3/4) بررسی ابزار تزریق یونیکد (X11 / Wayland)..."
if [ -n "${WAYLAND_DISPLAY:-}" ]; then
  if ! command -v wtype >/dev/null 2>&1; then
    echo "   نکته: برای بهترین تجربه روی Wayland (Sway/Hyprland) ابزار wtype را نصب کنید."
    echo "   (روی GNOME/KDE حالت داخلی Ctrl+Shift+U بدون نیاز به ابزار اضافه کار می‌کند.)"
  fi
elif [ -n "${DISPLAY:-}" ]; then
  if ! command -v xdotool >/dev/null 2>&1; then
    echo "   نکته: برای بهترین تجربه روی X11 ابزار xdotool را نصب کنید:"
    echo "     Ubuntu/Debian: sudo apt install xdotool"
    echo "     Fedora:        sudo dnf install xdotool"
    echo "     Arch:          sudo pacman -S xdotool"
  fi
fi

echo "4/4) ساخت سرویس کاربری systemd (اختیاری)..."
cat > "$SYSTEMD_DIR/naimer-fa.service" <<EOF
[Unit]
Description=Naimer Keyboard FA (Persian 10-key home-row keyboard)
After=graphical-session.target

[Service]
ExecStart=%h/.local/bin/naimer-fa
Restart=on-failure
RestartSec=2

[Install]
WantedBy=default.target
EOF

echo ""
echo "✓ نصب تمام شد!"
echo "  اجرای مستقیم:        $INSTALL_DIR/naimer-fa"
echo "  اجرای خودکار پس‌زمینه: systemctl --user enable --now naimer-fa"
echo "  نکته: اگر تازه‌وارد گروه input شده‌اید، یک بار Logout / Login کنید."
echo "  دو بار Alt سمت راست را بزنید تا کیبورد فعال/غیرفعال شود."

#!/usr/bin/env bash
# Naimer Keyboard FA — نصب خودکار llama-server + Qwen3 روی لینوکس
set -euo pipefail

MODEL_SIZE="${1:-0.6b}"
APP_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/NaimerFA"
LLAMA_DIR="$APP_DIR/llama"
MODEL_DIR="$APP_DIR/models"
mkdir -p "$LLAMA_DIR" "$MODEL_DIR"

echo "1/3) دریافت آخرین نسخه llama-server لینوکس..."
ASSET_URL="$(curl -fsSL "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10" | python3 -c '
import sys, json
for rel in json.load(sys.stdin):
    for a in rel.get("assets", []):
        n = a["name"].lower()
        if "ubuntu-x64" in n and n.endswith(".tar.gz") and "cuda" not in n and "vulkan" not in n:
            print(a["browser_download_url"])
            sys.exit(0)
')"
if [ -z "$ASSET_URL" ]; then
  echo "فایل llama-server لینوکس پیدا نشد."
  exit 1
fi
TMP_TAR="$(mktemp /tmp/llama-XXXXXX.tar.gz)"
curl -fL "$ASSET_URL" -o "$TMP_TAR"
tar -xzf "$TMP_TAR" -C "$LLAMA_DIR" --strip-components=1 2>/dev/null || tar -xzf "$TMP_TAR" -C "$LLAMA_DIR"
rm -f "$TMP_TAR"

SERVER_BIN="$(find "$LLAMA_DIR" -name llama-server -type f | head -n 1)"
if [ -z "$SERVER_BIN" ]; then
  echo "llama-server در آرشیو پیدا نشد."
  exit 1
fi
chmod +x "$SERVER_BIN"

echo "2/3) دانلود مدل Qwen3-$MODEL_SIZE (GGUF فارسی‌دان)..."
if [ "$MODEL_SIZE" = "4b" ]; then
  MODEL_NAME="Qwen3-4B-Q4_K_M.gguf"
  MODEL_URL="https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
elif [ "$MODEL_SIZE" = "1.7b" ]; then
  MODEL_NAME="Qwen3-1.7B-Q8_0.gguf"
  MODEL_URL="https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf"
else
  MODEL_NAME="Qwen3-0.6B-Q8_0.gguf"
  MODEL_URL="https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf"
fi
MODEL_PATH="$MODEL_DIR/$MODEL_NAME"
if [ ! -f "$MODEL_PATH" ]; then
  curl -fL "$MODEL_URL" -o "$MODEL_PATH"
fi

echo "3/3) به‌روزرسانی $APP_DIR/settings.json..."
python3 - "$APP_DIR/settings.json" "$SERVER_BIN" "$MODEL_PATH" "$MODEL_NAME" <<'PY'
import json, os, sys
cfg_path, srv, mod, mname = sys.argv[1:5]
cfg = {}
if os.path.exists(cfg_path):
    try:
        cfg = json.load(open(cfg_path, encoding="utf-8"))
    except Exception:
        cfg = {}
llm = cfg.setdefault("llm", {})
llm.update({
    "enabled": True,
    "provider": "llamacpp",
    "base_url": "http://127.0.0.1:8080",
    "model": mname,
    "auto_start": True,
    "shortlist": 10,
    "weight": 0.88,
    "timeout_ms": 700,
    "server_path": srv,
    "model_path": mod,
})
json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
PY

echo "✓ نصب کامل شد! اکنون naimer-fa را اجرا یا ری‌استارت کنید."

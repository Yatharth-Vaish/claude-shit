#!/usr/bin/env bash
# One-time setup. Safe to run again: it skips whatever is already there.
set -euo pipefail
cd "$(dirname "$0")"
say() { printf '\n\033[1m%s\033[0m\n' "$*"; }

if [[ "$(uname)" == "Darwin" ]]; then
  command -v brew >/dev/null || { echo "Install Homebrew first: https://brew.sh"; exit 1; }
  need=()
  command -v ffmpeg >/dev/null || need+=(ffmpeg)
  command -v yt-dlp >/dev/null || need+=(yt-dlp)
  # Reuse the whisper.cpp build Link Watcher already set up, if there is one.
  [[ -x "${WHISPER_DIR:-$HOME/whisper.cpp}/build/bin/whisper-cli" ]] || command -v whisper-cli >/dev/null || need+=(whisper-cpp)
  python3 -c 'import sys; sys.exit(sys.version_info < (3,10))' 2>/dev/null || need+=(python@3.12)
  if [[ ${#need[@]} -gt 0 ]]; then say "Installing: ${need[*]}"; brew install "${need[@]}"; fi
fi

py=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3,10))' 2>/dev/null; then py="$c"; break; fi
done
[[ -n "$py" ]] || { echo "Python 3.10 or newer is needed."; exit 1; }

say "Python packages"
[[ -x .venv/bin/python ]] || "$py" -m venv .venv
.venv/bin/python -m pip install -q --disable-pip-version-check -r engine/requirements.txt

models="${WHISPER_DIR:-$HOME/whisper.cpp}/models"
if [[ "${1:-}" != "--no-model" && -z "${AVE_MODEL:-}${WATCH_MODEL:-}" ]] && ! ls "$models"/ggml-{tiny,base,small,medium,large}*.bin >/dev/null 2>&1; then
  say "Speech model (1.6 GB, once)"
  mkdir -p "$models"
  curl -fL --progress-bar -o "$models/.part" https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin
  mv "$models/.part" "$models/ggml-large-v3-turbo.bin"
fi

say "Sound library"
./ave library
say "Check"
./ave doctor && say "Ready. Open this folder in Claude Code and say: edit raw-footage/<your clip>"

#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
PY=${FORGE_PYTHON:-/usr/bin/python3}
if ! "$PY" -c 'import tkinter, numpy, PIL.ImageTk, Xlib' 2>/dev/null; then
  echo 'Ubuntu dependencies missing. Run the following command in a terminal, then try again.'
  echo 'sudo apt install python3-tk python3-numpy python3-pil.imagetk python3-xlib xvfb xauth tesseract-ocr'
  exit 1
fi
if [[ ${1:-} == --isolated || ${XDG_SESSION_TYPE:-} == wayland || -n ${WAYLAND_DISPLAY:-} ]]; then
  if [[ ${1:-} == --isolated ]]; then shift; fi
  if ! command -v xvfb-run >/dev/null || [[ -z ${DISPLAY:-} ]]; then
    echo 'Isolated mode needs xvfb, xauth and an Ubuntu desktop with XWayland. Browser practice works independently.'
    exit 1
  fi
  export FORGE_GUI_DISPLAY="$DISPLAY" FORGE_GUI_AUTH="${XAUTHORITY:-$HOME/.Xauthority}"
  if [[ $# == 0 ]]; then set -- "$PY" "$PWD/practice.py"; fi
  exec xvfb-run -a -s "-screen 0 1024x720x24 -nolisten tcp" "$PY" forge.py --isolated "$@"
fi
if [[ $# -gt 0 ]]; then
  echo 'For a game command, use bash start.sh --isolated /absolute/path/to/game'
  exit 1
fi
exec "$PY" forge.py

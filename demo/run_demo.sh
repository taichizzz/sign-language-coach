#!/bin/bash
# Sign Practice Coach demo: first run installs everything (a few minutes), later runs start right away.
# Usage (in Terminal):   bash run_demo.sh            (extra options go after it, e.g. bash run_demo.sh --camera 1)
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  PY=""
  for c in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v $c >/dev/null 2>&1; then PY=$c; break; fi
  done
  if [ -z "$PY" ]; then
    echo "Python 3 not found. Install it from https://www.python.org/downloads/ and run this again."; exit 1
  fi
  echo "Setting up with $($PY --version) (one time, a few minutes)..."
  $PY -m venv .venv || exit 1
  .venv/bin/pip install --upgrade pip -q
  if ! .venv/bin/pip install -r requirements.txt; then
    rm -rf .venv
    echo ""
    echo "Install failed. Try:  brew install python@3.12   and then run  bash run_demo.sh  again."
    exit 1
  fi
fi
.venv/bin/python sign_coach_demo.py "$@"

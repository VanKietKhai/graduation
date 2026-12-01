#!/bin/zsh -l
cd "$(dirname "$0")"
echo "=== Web giam sat gian 608: http://127.0.0.1:8608 ==="
python3 -c "import serial, numpy, matplotlib, PIL" 2>/dev/null || python3 -m pip install --quiet pyserial numpy matplotlib pillow
cd python 2>/dev/null || true
python3 web_giam_sat.py
echo "Xong. Co the dong cua so nay."

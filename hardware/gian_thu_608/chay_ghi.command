#!/bin/zsh -l
cd "$(dirname "$0")"
echo "=== Gian thu 608: xem song va tu dong ghi ==="
python3 -c "import serial, numpy, matplotlib" 2>/dev/null || python3 -m pip install --quiet pyserial numpy matplotlib
python3 ghi_tu_dong.py --port /dev/cu.usbserial-10
echo "Xong. Co the dong cua so Terminal nay."

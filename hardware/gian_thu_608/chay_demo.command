#!/bin/zsh -l
cd "$(dirname "$0")"
echo "=== DEMO REALTIME gian thu 608 ==="
python3 -c "import serial, numpy, matplotlib, PIL" 2>/dev/null || python3 -m pip install --quiet pyserial numpy matplotlib pillow
# Neu co file mo hinh, dat ten model.pth trong thu muc nay (hoac sua dong duoi)
if [ -f model.pth ]; then
  python3 demo_realtime.py --port /dev/cu.usbserial-10 --model model.pth
else
  python3 demo_realtime.py --port /dev/cu.usbserial-10
fi
echo "Xong. Co the dong cua so nay."

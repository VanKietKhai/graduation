#!/bin/zsh -l
cd "$(dirname "$0")"
echo "=== Web giam sat + chan doan J2 gian 608: http://127.0.0.1:8608 ==="
python3 -c "import serial, numpy, matplotlib, PIL" 2>/dev/null || python3 -m pip install --quiet pyserial numpy matplotlib pillow
# Thu vien cho 15 model J2 (lan dau tai khoang 300-500 MB, mat vai phut)
python3 -c "import torch, torchvision, scipy, pywt" 2>/dev/null || {
  echo "Cai thu vien chan doan J2 (torch, torchvision, scipy, PyWavelets)..."
  python3 -m pip install --quiet torch torchvision scipy PyWavelets || echo "!! Khong cai duoc: web van chay, chi tat phan chan doan"
}
cd python 2>/dev/null || true
python3 web_giam_sat.py
echo "Xong. Co the dong cua so nay."

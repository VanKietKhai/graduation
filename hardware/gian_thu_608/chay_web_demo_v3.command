#!/bin/zsh -l
# Web demo Streamlit cua nhom (v3/web_demo.py): HUST, bo du lieu, ket qua tong hop. http://localhost:8501
cd "$(dirname "$0")"
for d in v3 ../v3 ../../v3; do [ -f "$d/web_demo.py" ] && cd "$d" && break; done
[ -f web_demo.py ] || { echo "Khong tim thay thu muc v3"; exit 1; }
python3 -c "import torch, torchvision, streamlit, plotly, scipy, pywt, serial" 2>/dev/null || \
  python3 -m pip install --quiet torch torchvision streamlit plotly scipy PyWavelets matplotlib Pillow pyserial
echo "Tat web giam sat (chay_web) truoc neu muon dung trang Truc tiep: moi cong chi mot chuong trinh."
python3 -m streamlit run web_demo.py

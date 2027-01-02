@echo off
cd /d "%~dp0"
set S=..\pipeline\store_v41
set N=..\code\noise_v8\noise_split.json
python train_v10.py --store %S% --noise-split %N% --round 0 --buoc 1 --thu
pause

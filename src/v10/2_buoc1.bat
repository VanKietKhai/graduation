@echo off
rem Buoc 1, r0 va r2. CHI chay sau khi da duyet. Khong cham HUST 6206-6208, khong cham fold test.
cd /d "%~dp0"
set S=..\pipeline\store_v41
set N=..\code\noise_v8\noise_split.json
set K=ket_qua_v10
echo === Ban A: du 3 thanh phan ===
python train_v10.py --store %S% --noise-split %N% --round 0 --buoc 1 || goto loi
python train_v10.py --store %S% --noise-split %N% --round 2 --buoc 1 || goto loi
python cham_dev_v10.py --store %S% --noise-split %N% --moc-v8 ..\code\result --ten buoc1_du --chay %K%\v10_b1_resnet18_tran45_la50_eq6-12p50_r0 %K%\v10_b1_resnet18_tran45_la50_eq6-12p50_r2 || goto loi
if /i "%1"=="chi_a" goto xong
echo === Ban B: nhu ban A nhung tat doi pho (phan da that bai 24/12) ===
python train_v10.py --store %S% --noise-split %N% --round 0 --buoc 1 --eq-p 0 || goto loi
python train_v10.py --store %S% --noise-split %N% --round 2 --buoc 1 --eq-p 0 || goto loi
python cham_dev_v10.py --store %S% --noise-split %N% --moc-v8 ..\code\result --ten buoc1_khong_eq --chay %K%\v10_b1_resnet18_tran45_la50_r0 %K%\v10_b1_resnet18_tran45_la50_r2 || goto loi
:xong
echo === XONG. Gui 2 file ket_qua_v10\dev_buoc1_*.json ===
pause
exit /b 0
:loi
echo === DUNG vi loi. Chup man hinh gui lai ===
pause
exit /b 1

@echo off
rem Cham dev (val trong mien + HUST 6204/6205) cho ket qua train tren Kaggle. Khong cham HUST 6206-6208.
cd /d "%~dp0"
set S=..\pipeline\store_v41
set N=..\code\noise_v8\noise_split.json
set K=ket_qua_kaggle\v10_b1_resnet18_tran45_la50
set Z=%~1
if "%Z%"=="" set Z=%~dp0ket_qua_V10_B1.zip
if not exist "%Z%" set Z=%USERPROFILE%\Downloads\ket_qua_V10_B1.zip
if exist ket_qua_kaggle goto cham
if not exist "%Z%" echo Khong thay ket_qua_V10_B1.zip trong thu muc nay hoac Downloads& goto loi
tar -xf "%Z%" || goto loi
:cham
python cham_dev_v10.py --store %S% --noise-split %N% --moc-v8 ..\code\result --ten buoc1_du --p3 ..\code\demo\demo_models --chay %K%_eq6-12p50_r0 %K%_eq6-12p50_r2 || goto loi
python cham_dev_v10.py --store %S% --noise-split %N% --moc-v8 ..\code\result --ten buoc1_khong_eq --p3 ..\code\demo\demo_models --chay %K%_r0 %K%_r2 || goto loi
echo === XONG. 2 file ket_qua_v10\dev_buoc1_*.json ===
pause
exit /b 0
:loi
echo === DUNG vi loi. Chup man hinh gui lai ===
pause
exit /b 1

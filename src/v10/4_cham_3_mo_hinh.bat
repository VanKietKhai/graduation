@echo off
rem Cham dev (val trong mien + HUST 6204/6205) Buoc 1 cho ca 3 mo hinh train tren Kaggle. Khong cham HUST 6206-6208.
cd /d "%~dp0"
set S=..\pipeline\store_v41
set N=..\code\noise_v8\noise_split.json
set K=ket_qua_kaggle\v10_b1_
set D=tran45_la50
call :mo V10_B1 resnet18 || goto loi
call :mo V10_B1_EFF efficientnet_b0 || goto loi
call :mo V10_B1_CNX convnext_tiny || goto loi
set A=
set B=
for %%m in (resnet18 efficientnet_b0 convnext_tiny) do for %%r in (0 2) do call :them %%m %%r
if exist ket_qua_v10\dev_buoc1_3mh_du.json goto b
python cham_dev_v10.py --store %S% --noise-split %N% --moc-v8 ..\code\result --ten buoc1_3mh_du --p3 ..\code\demo\demo_models --chay %A% || goto loi
:b
python cham_dev_v10.py --store %S% --noise-split %N% --moc-v8 ..\code\result --ten buoc1_3mh_khong_eq --p3 ..\code\demo\demo_models --chay %B% || goto loi
echo === XONG. 2 file ket_qua_v10\dev_buoc1_3mh_*.json ===
pause
exit /b 0
:mo
if exist %K%%2_%D%_r2\xong.json exit /b 0
set Z=%~dp0ket_qua_%1.zip
if not exist "%Z%" set Z=%USERPROFILE%\Downloads\ket_qua_%1.zip
if not exist "%Z%" echo Khong thay ket_qua_%1.zip trong thu muc nay hoac Downloads
if not exist "%Z%" exit /b 1
tar -xf "%Z%"
exit /b %errorlevel%
:them
set A=%A% %K%%1_%D%_eq6-12p50_r%2
set B=%B% %K%%1_%D%_r%2
exit /b 0
:loi
echo === DUNG vi loi. Chup man hinh gui lai. Chay lai file nay se tiep tuc, khong cham lai phan da xong ===
pause
exit /b 1

@echo off
REM ======================================================================
REM  PHIEN L1_TRANG (v4.2 phan a) - BANG PHU "dieu kien giong v3"
REM  Cham lai 15 lan chay v4.1 (3 mo hinh x 5 vong) tren fold test voi NHIEU TRANG.
REM  KHONG train lai, KHONG ghi de file chinh thuc: ghi preds_test_white.csv.gz + metrics_test_white.json.
REM  Chay trong thu muc chua evaluate.py (vd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code):
REM      cham_nhieu_trang.bat
REM  Chay lai sau khi bi ngat: tu bo qua lan chay da co metrics_test_white.json.
REM ======================================================================
setlocal
set STORE=..\pipeline\store_v41
set RUNS=result
set LOG=%RUNS%\L1_TRANG_log.txt
if not exist "%STORE%\manifest.csv" ( echo [LOI] khong thay kho %STORE% & exit /b 1 )
echo ===== PHIEN L1_TRANG bat dau %date% %time% >> "%LOG%"
for %%B in (resnet18 efficientnet_b0 convnext_tiny) do (
  for %%R in (0 1 2 3 4) do (
    if exist "%RUNS%\%%B_cbam1_pre1_bal1_r%%R\metrics_test_white.json" (
      echo [da cham] %%B r%%R
    ) else (
      if not exist "%RUNS%\%%B_cbam1_pre1_bal1_r%%R\best.pt" ( echo [LOI] thieu %RUNS%\%%B_cbam1_pre1_bal1_r%%R\best.pt & exit /b 1 )
      echo [%time%] cham %%B r%%R >> "%LOG%"
      python evaluate.py --store %STORE% --run "%RUNS%\%%B_cbam1_pre1_bal1_r%%R" --noise white || ( echo [LOI] %%B r%%R & exit /b 1 )
    )
  )
)
python chi_so_phu.py --runs %RUNS% --noise white --groups resnet18_cbam1_pre1_bal1,efficientnet_b0_cbam1_pre1_bal1,convnext_tiny_cbam1_pre1_bal1
echo ===== PHIEN L1_TRANG xong %date% %time% >> "%LOG%"
echo.
echo XONG PHIEN L1_TRANG. Gui file: %RUNS%\chi_so_phu_white.md va %RUNS%\chi_so_phu_white.json
endlocal

@echo off
REM Dot A: 3 mo hinh x 5 vong (15 lan chay), chay lan luot tren may nay.
REM Chay lai file nay bao nhieu lan cung duoc: lan chay da xong thi bo qua, lan chay dang do thi tiep tuc tu last.pt.
REM Thu tu theo vong (vong 0 cua ca 3 mo hinh truoc), de neu dung giua chung van co ket qua so sanh duoc.
setlocal enabledelayedexpansion
set STORE=..\pipeline\store_v41
set OUT=runs
for %%R in (0 1 2 3 4) do (
  for %%B in (resnet18 efficientnet_b0 convnext_tiny) do (
    set RUN=%OUT%\%%B_cbam1_pre1_bal1_r%%R
    if exist "!RUN!\metrics_test.json" (
      echo [bo qua] %%B vong %%R da xong
    ) else (
      set RES=
      if exist "!RUN!\last.pt" set RES=--resume "!RUN!\last.pt"
      echo ===== %%B vong %%R !RES!
      python train.py --store %STORE% --out %OUT% --backbone %%B --round %%R !RES!
      if errorlevel 1 (
        echo [LOI] %%B vong %%R bi loi, dung lai. Gui log cho Claude.
        exit /b 1
      )
    )
  )
)
echo ===== Xong ca 15 lan chay. Chay tiep: python summarize.py --runs %OUT% --preview

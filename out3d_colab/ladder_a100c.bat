@echo off
setlocal enabledelayedexpansion
rem 2001 ladder, THIRD-ALPHA draw on the A100 float64, 2026-12-06.
rem Only the two rungs that straddle the gate (180 and 200 m3/d) are repeated,
rem at 2048 scenarios each: pooled with draws 1-2 that is n = 4096 per rung,
rem the largest sample in the thesis, which is what the 0.9487 +- 0.0096
rem point estimate needs to be resolved either way.
rem --out uses forward slashes (backslash-in-path footgun, see certification.txt).
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE
set JOBS=c2001_uniform_180,c2001_capacity_200

for /l %%i in (1,1,8) do (
  echo === attempt %%i %DATE% !TIME! ===>> out3d_colab\ladder_a100c.driver.log
  "%COLAB%" --config out3d_colab\colab_a100.json --auth oauth2 run --gpu A100 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card a100 --seed0 608192 --scenarios 1024 ^
    --workers 2 --dtype float64 --jobs %JOBS% ^
    --out out3d_colab/certify_2001_ladder_a100c ^
    >> out3d_colab\ladder_a100c.driver.log 2>> out3d_colab\ladder_a100c.driver.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\ladder_a100c.retry.log
  if "!RC!"=="0" (
    echo === run finished rc=0 !TIME! ===>> out3d_colab\ladder_a100c.retry.log
    "%COLAB%" --config out3d_colab\colab_a100.json --auth oauth2 download ^
      "content/out3d_colab/certify_2001_ladder_a100c/certify_results.zip" out3d_colab\certify_2001_ladder_a100c\certify_results.zip >> out3d_colab\ladder_a100c.driver.log 2>> out3d_colab\ladder_a100c.driver.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\ladder_a100c.retry.log
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\ladder_a100c.retry.log
exit /b 1

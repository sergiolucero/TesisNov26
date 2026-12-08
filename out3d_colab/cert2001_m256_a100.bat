@echo off
setlocal enabledelayedexpansion
rem Certificate for the m_train=256 2001 policy, 2026-12-07.
rem Fresh held-out seeds 609216-611263, disjoint from every earlier certificate
rem (the 2001 capacity ladder ended at 609215).  2048 scenarios on T4 float32.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE

for /l %%i in (1,1,8) do (
  echo === attempt %%i %DATE% !TIME! ===>> out3d_colab\cert2001_m256_a100.log
  "%COLAB%" --config out3d_colab\colab_a100.json --auth oauth2 run --gpu A100 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card a100 --seed0 611328 --scenarios 2048 ^
    --workers 2 --dtype float64 --jobs c2001_m256_t4 ^
    --out out3d_colab/certify_2001_m256_a100 ^
    >> out3d_colab\cert2001_m256_a100.log 2>> out3d_colab\cert2001_m256_a100.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\cert2001_m256_a100.retry.log
  if "!RC!"=="0" (
    "%COLAB%" --config out3d_colab\colab_a100.json --auth oauth2 download ^
      "content/out3d_colab/certify_2001_m256_a100/certify_results.zip" out3d_colab\certify_2001_m256_a100\certify_results.zip >> out3d_colab\cert2001_m256_a100.log 2>> out3d_colab\cert2001_m256_a100.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\cert2001_m256_a100.retry.log
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\cert2001_m256_a100.retry.log
exit /b 1

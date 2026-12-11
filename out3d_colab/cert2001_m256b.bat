@echo off
setlocal enabledelayedexpansion
rem Certificate for the m_train=256 SAMPLING REPLICA (fresh scenario draws
rem 9000..9255 / 700000..700127), 2026-12-11.  Fresh held-out seeds
rem 614400-616447, disjoint from every earlier certificate.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE

for /l %%i in (1,1,3) do (
  echo === attempt %%i %DATE% !TIME! ===>> out3d_colab\cert2001_m256b.log
  "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 run --gpu T4 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card t4 --seed0 614400 --scenarios 2048 ^
    --workers 2 --dtype float32 --jobs c2001_m256b_t4 ^
    --out out3d_colab/certify_2001_m256b ^
    >> out3d_colab\cert2001_m256b.log 2>> out3d_colab\cert2001_m256b.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\cert2001_m256b.retry.log
  if "!RC!"=="0" (
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 download ^
      "content/out3d_colab/certify_2001_m256b/certify_results.zip" out3d_colab\certify_2001_m256b\certify_results.zip >> out3d_colab\cert2001_m256b.log 2>> out3d_colab\cert2001_m256b.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\cert2001_m256b.retry.log
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 stop >> out3d_colab\cert2001_m256b.log 2>&1
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\cert2001_m256b.retry.log
exit /b 1

@echo off
setlocal enabledelayedexpansion
rem L4 float64 twin of the 0.9844 certificate (A100 is quota-blocked).  Run on
rem the EXACT seeds of the local CPU float64 re-score (629760-612863) so the
rem pair is matched, then judge whether L4 float64 is fast enough for n=2048.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE

for /l %%i in (1,1,3) do (
  echo === attempt %%i !TIME! ===>> out3d_colab\cert2001_f64_gpu.log
  "%COLAB%" --config out3d_colab\colab_l4.json --auth oauth2 run --gpu T4 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card t4 --seed0 629760 --scenarios 2048 ^
    --workers 2 --dtype float64 --jobs c2001_m256_t4 ^
    --out out3d_colab/certify_f64_gpu ^
    >> out3d_colab\cert2001_f64_gpu.log 2>> out3d_colab\cert2001_f64_gpu.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\cert2001_f64_gpu.retry.log
  if "!RC!"=="0" (
    "%COLAB%" --config out3d_colab\colab_l4.json --auth oauth2 download ^
      "content/out3d_colab/certify_f64_gpu/certify_results.zip" out3d_colab\certify_f64_gpu\certify_results.zip >> out3d_colab\cert2001_f64_gpu.log 2>> out3d_colab\cert2001_f64_gpu.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\cert2001_f64_gpu.retry.log
    "%COLAB%" --config out3d_colab\colab_l4.json --auth oauth2 stop >> out3d_colab\cert2001_f64_gpu.log 2>&1
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\cert2001_f64_gpu.retry.log
exit /b 1

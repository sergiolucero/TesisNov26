@echo off
setlocal enabledelayedexpansion
rem Certificate for the policy RE-OPTIMISED on the shifted prior
rem (grad 0.001 -> 0.0005).  Fresh held-out seeds 619008-621055, n=2048.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE

for /l %%i in (1,1,3) do (
  echo === attempt %%i !TIME! ===>> out3d_colab\cert2001_gradlo.log
  "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 run --gpu T4 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card t4 --seed0 619008 --scenarios 2048 ^
    --workers 2 --dtype float32 --spec SCRIPTS/_shift_opt_spec.json ^
    --jobs gradlo_opt ^
    --out out3d_colab/certify_gradlo_opt ^
    >> out3d_colab\cert2001_gradlo.log 2>> out3d_colab\cert2001_gradlo.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\cert2001_gradlo.retry.log
  if "!RC!"=="0" (
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 download ^
      "content/out3d_colab/certify_gradlo_opt/certify_results.zip" out3d_colab\certify_gradlo_opt\certify_results.zip >> out3d_colab\cert2001_gradlo.log 2>> out3d_colab\cert2001_gradlo.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\cert2001_gradlo.retry.log
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 stop >> out3d_colab\cert2001_gradlo.log 2>&1
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\cert2001_gradlo.retry.log
exit /b 1

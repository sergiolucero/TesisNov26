@echo off
setlocal enabledelayedexpansion
rem Certificate for the policy re-optimised on the halved-gradient prior with
rem the NOMINAL well layout pinned (gradlo_ownw_opt).  Fresh seeds 623104-623103.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE

for /l %%i in (1,1,3) do (
  echo === attempt %%i !TIME! ===>> out3d_colab\cert2001_gradlo_ownw.log
  "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 run --gpu T4 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card t4 --seed0 623104 --scenarios 2048 ^
    --workers 2 --dtype float32 --spec SCRIPTS/_shift_opt_spec.json ^
    --jobs gradlo_ownw_opt ^
    --out out3d_colab/certify_gradlo_ownw ^
    >> out3d_colab\cert2001_gradlo_ownw.log 2>> out3d_colab\cert2001_gradlo_ownw.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\cert2001_gradlo_ownw.retry.log
  if "!RC!"=="0" (
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 download ^
      "content/out3d_colab/certify_gradlo_ownw/certify_results.zip" out3d_colab\certify_gradlo_ownw\certify_results.zip >> out3d_colab\cert2001_gradlo_ownw.log 2>> out3d_colab\cert2001_gradlo_ownw.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\cert2001_gradlo_ownw.retry.log
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 stop >> out3d_colab\cert2001_gradlo_ownw.log 2>&1
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\cert2001_gradlo_ownw.retry.log
exit /b 1

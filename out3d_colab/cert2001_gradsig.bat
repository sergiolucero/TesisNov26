@echo off
setlocal enabledelayedexpansion
rem Certify the grad_lo+sigma_hi re-optimised pinned-well policy
rem (q = [0,0,0,0,0,43.75,0,50,50], sum 143.75 m3/d, wells 6,8,9) on its own
rem shifted prior (grad=0.0005, sigma=0.65), n=2048, fresh seeds 632832+.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE

for /l %%i in (1,1,3) do (
  echo === attempt %%i !TIME! ===>> out3d_colab\cert2001_gradsig.log
  "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 run --gpu T4 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card t4 --seed0 632832 --scenarios 2048 ^
    --workers 2 --dtype float32 --spec SCRIPTS/_joint_opt_spec.json ^
    --jobs gradsig_pin_on_gradsig ^
    --out out3d_colab/certify_joint_opt ^
    >> out3d_colab\cert2001_gradsig.log 2>> out3d_colab\cert2001_gradsig.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\cert2001_gradsig.retry.log
  if "!RC!"=="0" (
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 download ^
      "content/out3d_colab/certify_joint_opt/certify_results.zip" out3d_colab\certify_joint_opt\certify_results.zip >> out3d_colab\cert2001_gradsig.log 2>> out3d_colab\cert2001_gradsig.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\cert2001_gradsig.retry.log
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 stop >> out3d_colab\cert2001_gradsig.log 2>&1
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\cert2001_gradsig.retry.log
exit /b 1

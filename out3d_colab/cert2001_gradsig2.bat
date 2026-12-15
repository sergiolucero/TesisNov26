@echo off
setlocal enabledelayedexpansion
rem Score the new gradsig policy on the other sigma pair, the triple and nominal.
rem (q = [0,0,0,0,0,43.75,0,50,50], sum 143.75 m3/d, wells 6,8,9) on its own
rem shifted prior (grad=0.0005, sigma=0.65), n=2048, fresh seeds 632832+.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE

for /l %%i in (1,1,3) do (
  echo === attempt %%i !TIME! ===>> out3d_colab\cert2001_gradsig2.log
  "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 run --gpu T4 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card t4 --seed0 634880 --scenarios 1024 ^
    --workers 2 --dtype float32 --spec SCRIPTS/_joint_opt_spec.json ^
    --jobs gradsig_pin_on_k0sig,gradsig_pin_on_triple,gradsig_pin_on_nominal ^
    --out out3d_colab/certify_joint_opt2 ^
    >> out3d_colab\cert2001_gradsig2.log 2>> out3d_colab\cert2001_gradsig2.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\cert2001_gradsig2.retry.log
  if "!RC!"=="0" (
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 download ^
      "content/out3d_colab/certify_joint_opt2/certify_results.zip" out3d_colab\certify_joint_opt2\certify_results.zip >> out3d_colab\cert2001_gradsig2.log 2>> out3d_colab\cert2001_gradsig2.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\cert2001_gradsig2.retry.log
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 stop >> out3d_colab\cert2001_gradsig2.log 2>&1
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\cert2001_gradsig2.retry.log
exit /b 1

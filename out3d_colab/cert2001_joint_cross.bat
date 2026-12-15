@echo off
setlocal enabledelayedexpansion
rem Does the cross-prior policy (gradlo_pin_opt, q sum 126.5625 m3/d) survive the
rem joint hydraulic shifts?  Four joint jobs, fixed q, n=1024, seeds 631808+.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE

for /l %%i in (1,1,3) do (
  echo === attempt %%i !TIME! ===>> out3d_colab\cert2001_joint_cross.log
  "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 run --gpu T4 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card t4 --seed0 631808 --scenarios 1024 ^
    --workers 2 --dtype float32 --spec SCRIPTS/_joint_cross_spec.json ^
    --jobs pinopt_joint_grad_k0,pinopt_joint_grad_sigma,pinopt_joint_k0_sigma,pinopt_joint_grad_k0_sigma ^
    --out out3d_colab/certify_joint_cross ^
    >> out3d_colab\cert2001_joint_cross.log 2>> out3d_colab\cert2001_joint_cross.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\cert2001_joint_cross.retry.log
  if "!RC!"=="0" (
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 download ^
      "content/out3d_colab/certify_joint_cross/certify_results.zip" out3d_colab\certify_joint_cross\certify_results.zip >> out3d_colab\cert2001_joint_cross.log 2>> out3d_colab\cert2001_joint_cross.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\cert2001_joint_cross.retry.log
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 stop >> out3d_colab\cert2001_joint_cross.log 2>&1
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\cert2001_joint_cross.retry.log
exit /b 1

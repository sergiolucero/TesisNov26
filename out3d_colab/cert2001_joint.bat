@echo off
setlocal enabledelayedexpansion
rem Refill the three hardest distribution shifts at n=2048 (fresh seeds
rem 625152+): shift_grad_lo, shift_k0_lo, shift_sigma_hi.  The n=512 sweep
rem left their Wilson lower bounds below 0.90.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE

for /l %%i in (1,1,3) do (
  echo === attempt %%i !TIME! ===>> out3d_colab\cert2001_joint.log
  "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 run --gpu T4 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card t4 --seed0 625152 --scenarios 512 ^
    --workers 2 --dtype float32 --spec SCRIPTS/_joint_spec.json ^
    --jobs joint_grad_k0,joint_grad_sigma,joint_k0_sigma,joint_grad_k0_sigma ^
    --out out3d_colab/certify_joint ^
    >> out3d_colab\cert2001_joint.log 2>> out3d_colab\cert2001_joint.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\cert2001_joint.retry.log
  if "!RC!"=="0" (
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 download ^
      "content/out3d_colab/certify_joint/certify_results.zip" out3d_colab\certify_joint\certify_results.zip >> out3d_colab\cert2001_joint.log 2>> out3d_colab\cert2001_joint.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\cert2001_joint.retry.log
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 stop >> out3d_colab\cert2001_joint.log 2>&1
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\cert2001_joint.retry.log
exit /b 1

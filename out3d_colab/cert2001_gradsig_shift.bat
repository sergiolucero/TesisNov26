@echo off
setlocal enabledelayedexpansion
rem Score the grad_lo+sigma_hi re-optimised policy (143.75 m3/d, wells 6,8,9)
rem on the ten one-knob distribution shifts plus the grad_lo+k0_lo joint pair,
rem n=512 each sharing seed0 635904.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE
set JOBS=gradsig_shift_sigma_hi,gradsig_shift_sigma_lo,gradsig_shift_ell_hi,gradsig_shift_ell_lo,gradsig_shift_source_hi,gradsig_shift_source_lo,gradsig_shift_days_hi,gradsig_shift_grad_hi,gradsig_shift_grad_lo,gradsig_shift_k0_lo,gradsig_pin_on_gradk0

for /l %%i in (1,1,3) do (
  echo === attempt %%i !TIME! ===>> out3d_colab\cert2001_gradsig_shift.log
  "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 run --gpu T4 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card t4 --seed0 635904 --scenarios 512 ^
    --workers 2 --dtype float32 --spec SCRIPTS/_gradsig_shift_spec.json --jobs %JOBS% ^
    --out out3d_colab/certify_gradsig_shift ^
    >> out3d_colab\cert2001_gradsig_shift.log 2>> out3d_colab\cert2001_gradsig_shift.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\cert2001_gradsig_shift.retry.log
  if "!RC!"=="0" (
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 download ^
      "content/out3d_colab/certify_gradsig_shift/certify_results.zip" out3d_colab\certify_gradsig_shift\certify_results.zip >> out3d_colab\cert2001_gradsig_shift.log 2>> out3d_colab\cert2001_gradsig_shift.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\cert2001_gradsig_shift.retry.log
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 stop >> out3d_colab\cert2001_gradsig_shift.log 2>&1
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\cert2001_gradsig_shift.retry.log
exit /b 1

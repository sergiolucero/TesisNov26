@echo off
setlocal enabledelayedexpansion
rem Distribution-shift sweep of the certified m_train=256 policy (c2001_m256_t4,
rem q sum 107.11 m3/d, certified 0.9844).  One knob moved per job; fresh seeds
rem 616448+, n=512 per job.  Gate O-6 robustness: reliability >= 0.90 and cost
rem degradation <= 20% under moderate shift.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE

for /l %%i in (1,1,3) do (
  echo === attempt %%i !TIME! ===>> out3d_colab\cert2001_shift.log
  "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 run --gpu T4 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card t4 --seed0 616448 --scenarios 512 ^
    --workers 2 --dtype float32 --spec SCRIPTS/_shift_spec.json ^
    --jobs shift_sigma_hi,shift_sigma_lo,shift_ell_hi,shift_ell_lo,shift_source_hi,shift_source_lo,shift_days_hi,shift_grad_hi,shift_grad_lo,shift_k0_lo ^
    --out out3d_colab/certify_shift ^
    >> out3d_colab\cert2001_shift.log 2>> out3d_colab\cert2001_shift.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\cert2001_shift.retry.log
  if "!RC!"=="0" (
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 download ^
      "content/out3d_colab/certify_shift/certify_results.zip" out3d_colab\certify_shift\certify_results.zip >> out3d_colab\cert2001_shift.log 2>> out3d_colab\cert2001_shift.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\cert2001_shift.retry.log
    "%COLAB%" --config out3d_colab\colab_t4e.json --auth oauth2 stop >> out3d_colab\cert2001_shift.log 2>&1
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\cert2001_shift.retry.log
exit /b 1

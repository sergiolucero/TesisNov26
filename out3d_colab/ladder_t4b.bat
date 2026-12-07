@echo off
setlocal enabledelayedexpansion
rem 2001 capacity ladder, SECOND independent draw on the T4 (float32), 2026-12-06.
rem Same five rungs, disjoint seed range 605120+ (the range reserved for the
rem A100, which is 503-limited tonight).  The report pools draws, not cards.
rem --out uses FORWARD SLASHES on purpose: a Windows-style "out3d_colab\x"
rem makes the Linux VM create one directory whose NAME contains a backslash,
rem and the default download path then misses it (third occurrence of the
rem footgun recorded in DOCS/certification.txt).
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE
set JOBS=c2001_uniform_90,c2001_uniform_1125,c2001_uniform_135,c2001_uniform_180,c2001_capacity_200

for /l %%i in (1,1,8) do (
  echo === attempt %%i %DATE% !TIME! ===>> out3d_colab\ladder_t4b.driver.log
  "%COLAB%" --config out3d_colab\colab_t4b.json --auth oauth2 run --gpu T4 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card t4 --seed0 605120 --scenarios 1024 ^
    --workers 2 --dtype float32 --jobs %JOBS% ^
    --out out3d_colab/certify_2001_ladder_t4b ^
    >> out3d_colab\ladder_t4b.driver.log 2>> out3d_colab\ladder_t4b.driver.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\ladder_t4b.retry.log
  if "!RC!"=="0" (
    echo === run finished rc=0 !TIME! ===>> out3d_colab\ladder_t4b.retry.log
    "%COLAB%" --config out3d_colab\colab_t4b.json --auth oauth2 download ^
      "content/out3d_colab/certify_2001_ladder_t4b/certify_results.zip" out3d_colab\certify_2001_ladder_t4b\certify_results.zip >> out3d_colab\ladder_t4b.driver.log 2>> out3d_colab\ladder_t4b.driver.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\ladder_t4b.retry.log
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\ladder_t4b.retry.log
exit /b 1

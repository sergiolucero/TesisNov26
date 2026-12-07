@echo off
setlocal enabledelayedexpansion
rem 2001 capacity ladder on the A100 card (float64), 2026-12-06.
rem Five uniform rungs (90/112.5/135/180/200 m3/d) on the certified 2001
rem problem, 1024 fresh held-out scenarios from seed 605120 (disjoint from
rem every earlier certifier range).  Own --config state file so the two cards
rem cannot clobber each other's session registry entry.
cd /d C:\Users\USER\Downloads\TESIS\TesisNov26
set COLAB=C:\Users\USER\AppData\Local\Programs\Python\Python314\Scripts\colab.EXE
set JOBS=c2001_uniform_90,c2001_uniform_1125,c2001_uniform_135,c2001_uniform_180,c2001_capacity_200

for /l %%i in (1,1,8) do (
  echo === attempt %%i %DATE% !TIME! ===>> out3d_colab\ladder_a100.driver.log
  "%COLAB%" --config out3d_colab\colab_a100.json --auth oauth2 run --gpu A100 --timeout 0 --keep ^
    SCRIPTS\certify_gpu.py --card a100 --seed0 605120 --scenarios 1024 ^
    --workers 2 --dtype float64 --jobs %JOBS% ^
    --out out3d_colab\certify_2001_ladder_a100 ^
    >> out3d_colab\ladder_a100.driver.log 2>> out3d_colab\ladder_a100.driver.err
  set RC=!ERRORLEVEL!
  echo rc=!RC! !TIME! >> out3d_colab\ladder_a100.retry.log
  if "!RC!"=="0" (
    echo === run finished rc=0 !TIME! ===>> out3d_colab\ladder_a100.retry.log
    "%COLAB%" --config out3d_colab\colab_a100.json --auth oauth2 download ^
      "content/out3d_colab\certify_2001_ladder_a100\certify_results.zip" out3d_colab\certify_2001_ladder_a100\certify_results.zip >> out3d_colab\ladder_a100.driver.log 2>> out3d_colab\ladder_a100.driver.err
    echo download rc=!ERRORLEVEL!>> out3d_colab\ladder_a100.retry.log
    exit /b 0
  )
  ping -n 121 127.0.0.1 > nul
)
echo === all attempts failed !TIME! ===>> out3d_colab\ladder_a100.retry.log
exit /b 1

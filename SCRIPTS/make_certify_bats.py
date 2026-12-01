"""Write the two detached launcher .bat files for the GPU certification runs.

One per card, each with its own colab state file (the CLI keeps only one session
per --config file), a retry loop for the transient A100 503s, and a download of
the results zip taken *while the session is still alive* -- a VM reclaimed after
completion loses its artifacts.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
bs = chr(92)
COL = "C:" + bs + "Users" + bs + "USER" + bs + "AppData" + bs + "Local" + bs + \
      "Programs" + bs + "Python" + bs + "Python314" + bs + "Scripts" + bs + "colab.EXE"
REPO = str(ROOT).replace("/", bs)

TEMPLATE = """@echo off
setlocal enabledelayedexpansion
cd /d {repo}
set COLAB={col}

for /l %%i in (1,1,{attempts}) do (
  echo === attempt %%i %DATE% %TIME% ===>> {log}
  "%COLAB%" --config {config} --auth oauth2 run --gpu {gpu} --timeout 0 --keep ^
    SCRIPTS{certify_gpu}.py --card {card} --seed0 {seed0} --scenarios {scen} ^
    --workers {workers} --dtype {dtype} --out out3d_colab{certify_out} ^
    >> {log} 2>> {err}
  set RC=!ERRORLEVEL!
  echo rc=!RC! %TIME%>> {retry}
  if "!RC!"=="0" (
    echo === run finished rc=0 %TIME% ===>> {retry}
    "%COLAB%" --config {config} --auth oauth2 download ^
      content/out3d_colab{certify_out}/certify_results.zip {zip} >> {log} 2>> {err}
    echo download rc=!ERRORLEVEL!>> {retry}
    exit /b 0
  )
  timeout /t {pause} /nobreak > nul
)
echo === gave up after {attempts} attempts ===>> {retry}
exit /b 1
"""

JOBS = [
    dict(name="cert_t4", gpu="T4", card="t4", seed0=600000, scen=1024,
         workers=2, dtype="float32", attempts=8,
         config="out3d_colab" + bs + "colab_t4.json"),
    dict(name="cert_a100", gpu="A100", card="a100", seed0=601024, scen=1024,
         workers=2, dtype="float64", attempts=12,
         config="out3d_colab" + bs + "colab_a100.json"),
]

for j in JOBS:
    n = j["name"]
    txt = TEMPLATE.format(
        repo=REPO, col=COL, attempts=j["attempts"],
        log=f"out3d_colab{bs}{n}.driver.log",
        err=f"out3d_colab{bs}{n}.driver.err",
        retry=f"out3d_colab{bs}{n}.retry.log",
        config=j["config"], gpu=j["gpu"], card=j["card"], seed0=j["seed0"],
        scen=j["scen"], workers=j["workers"], dtype=j["dtype"],
        certify_gpu=bs + "certify_gpu", certify_out=bs + f"certify_{j['card']}",
        zip=f"out3d_colab{bs}certify_{j['card']}{bs}certify_results.zip",
        pause=150)
    p = ROOT / "out3d_colab" / f"{n}.bat"
    p.write_bytes(txt.replace("\n", "\r\n").encode("ascii"))
    print("wrote", p, p.stat().st_size, "bytes")

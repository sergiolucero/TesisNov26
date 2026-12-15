#!/usr/bin/env python3
"""Hold the Windows host awake while a detached Colab job is running.

The remote VM is fine without us, but the local driver has to keep polling:
if the laptop sleeps, the driver freezes with it and the Colab assignment is
pruned server-side before it wakes (this killed the grad_lo+sigma_hi run at
14:06 on 2026-12-15 with the job still running in the VM).

Usage:  python SCRIPTS/keep_awake.py 4      # hours, then release the request
"""
import ctypes
import sys
import time

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def main() -> int:
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
    if hasattr(ctypes, "windll"):
        kernel = ctypes.windll.kernel32
        kernel.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        try:
            time.sleep(hours * 3600.0)
        finally:
            kernel.SetThreadExecutionState(ES_CONTINUOUS)
    else:                       # non-Windows: nothing to do, just wait
        time.sleep(hours * 3600.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())

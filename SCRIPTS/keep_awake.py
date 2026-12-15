#!/usr/bin/env python3
"""Hold the Windows host awake while a detached Colab job is running.

The remote VM is fine without us, but the local driver has to keep polling.
On a Modern Standby (S0 low-power idle) laptop, ES_SYSTEM_REQUIRED alone does
NOT prevent connectivity standby: the driver froze at 16:23 and the Colab
assignment was pruned before it woke at 16:46 (the grad_lo+sigma_hi run was
lost this way twice). Requesting the display as well blocks Modern Standby,
and the request is re-asserted every 30 s in case Windows drops it.

Usage:  python SCRIPTS/keep_awake.py 4      # hours, then release the request
"""
import ctypes
import sys
import time

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


def main() -> int:
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
    if hasattr(ctypes, "windll"):
        kernel = ctypes.windll.kernel32
        flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        deadline = time.time() + hours * 3600.0
        try:
            while time.time() < deadline:
                kernel.SetThreadExecutionState(flags)
                time.sleep(30.0)
        finally:
            kernel.SetThreadExecutionState(ES_CONTINUOUS)
    else:                       # non-Windows: nothing to do, just wait
        time.sleep(hours * 3600.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())

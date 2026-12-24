"""Temporary keep-awake guard for long GPU runs on a laptop.

Uses SetThreadExecutionState with ES_CONTINUOUS | ES_SYSTEM_REQUIRED so the
machine does not enter idle sleep while training.  It does not change any
persistent Windows power settings, and it exits with this process.  Stop the
background job when experiments finish.
"""
from __future__ import annotations

import ctypes
import sys
import time

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def main() -> None:
    kernel32 = ctypes.windll.kernel32
    result = kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    if not result:
        raise SystemExit("SetThreadExecutionState failed")
    print("keep-awake active", flush=True)
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        kernel32.SetThreadExecutionState(ES_CONTINUOUS)


if __name__ == "__main__":
    main()

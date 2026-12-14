"""Isolate the BAT's console so Ctrl+C reaches only this test launch."""
import ctypes
from pathlib import Path
import subprocess
import sys
import time

root = Path(sys.argv[1])
si = subprocess.STARTUPINFO()
si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
si.wShowWindow = 0
with (root / "console.log").open("wb") as log:
    cmd = subprocess.Popen(["cmd.exe", "/d", "/c", "start-webui.bat", *sys.argv[2:]],
                           cwd=root, stdin=subprocess.PIPE, stdout=log, stderr=log,
                           startupinfo=si, creationflags=subprocess.CREATE_NEW_CONSOLE)
    cmd.stdin.write(b"Y\r\nY\r\n")
    cmd.stdin.flush()
    end = time.monotonic() + 300
    while cmd.poll() is None and time.monotonic() < end:
        if (root / "stop").exists():
            break
        time.sleep(.1)
    if cmd.poll() is None:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.FreeConsole()
        if not k.AttachConsole(cmd.pid) or not k.SetConsoleCtrlHandler(None, True):
            raise ctypes.WinError(ctypes.get_last_error())
        if not k.GenerateConsoleCtrlEvent(0, 0):
            raise ctypes.WinError(ctypes.get_last_error())
        cmd.wait(timeout=15)
        k.FreeConsole()
        (root / "stopped").touch()

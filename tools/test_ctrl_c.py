"""Windows CPU smoke test. Send Ctrl+C only to a new, isolated console."""
import ctypes
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main(engine):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "Mock.gguf").touch()
        args = [engine, "router", "--models-dir", tmp, "--listen", "127.0.0.1:0"]
        child = subprocess.Popen(args, creationflags=subprocess.CREATE_NEW_CONSOLE,
                                 startupinfo=startup, stderr=subprocess.PIPE)
        try:
            for line in child.stderr:
                if line.startswith(b"Web UI: "):
                    port = int(line.strip().rstrip(b"/").split(b":")[-1])
                    break
            else:
                raise RuntimeError("No router URL")
            with socket.create_connection(("127.0.0.1", port), 5) as s:
                s.sendall(b"GET /v1/models HTTP/1.0\r\n\r\n")
                assert b"200 OK" in s.recv(1024)
            kernel.FreeConsole()
            if not kernel.AttachConsole(child.pid):
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                ids = (ctypes.c_ulong * 3)()
                assert kernel.GetConsoleProcessList(ids, 3) == 2 and child.pid in ids
                assert kernel.SetConsoleCtrlHandler(None, True)
                assert kernel.GenerateConsoleCtrlEvent(0, 0)
                assert child.wait(8) == 0
            finally:
                kernel.FreeConsole()
            with socket.socket() as s:
                s.bind(("127.0.0.1", port))
            print("Ctrl+C exit 0, reclaimed port", port)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main(sys.argv[1])

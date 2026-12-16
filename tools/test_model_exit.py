"""Driven by test-lifecycle.ps1 under the Windows GPU lock."""
import ctypes
import json
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request


def main(engine, models, runtime, mode):
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    args = [engine, "router", "--models-dir", models, "--listen", "127.0.0.1:0",
            "--runtime-bin", runtime]
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp, "router.log")
        with log.open("wb") as stream, subprocess.Popen(
                args, stderr=stream, startupinfo=startup, creationflags=subprocess.CREATE_NEW_CONSOLE) as server:
            try:
                for _ in range(200):
                    match = re.search(rb"Web UI: (http://127.0.0.1:(\d+)/)", log.read_bytes())
                    if match:
                        break
                    time.sleep(0.05)
                assert match and server.poll() is None
                url, port = match[1].decode(), int(match[2])
                client = build_opener(ProxyHandler({}))
                models = json.load(client.open(url+"v1/models", timeout=5))["data"]
                model = next(m["id"] for m in models if m["id"].startswith("Inkling-2-Mini"))
                print(server.pid, flush=True)
                assert input() == "load"
                request = Request(url+"api/models/load", json.dumps({"model":model}).encode(),
                                  {"Content-Type":"application/json"})
                assert json.load(client.open(request, timeout=245))["status"] == "ready"
                child = int(re.search(rb"action=start pid=(\d+)", log.read_bytes())[1])
                print(child, flush=True)
                assert input() == "exit"
                if mode == "cli":
                    subprocess.run([engine,"stop","--port",str(port)], check=True,
                                   stdout=subprocess.DEVNULL, timeout=15)
                else:
                    assert mode == "ctrl-c"
                    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                    kernel.FreeConsole()
                    if not kernel.AttachConsole(server.pid):
                        raise ctypes.WinError(ctypes.get_last_error())
                    try:
                        ids = (ctypes.c_ulong * 3)()
                        assert kernel.GetConsoleProcessList(ids, 3) == 2 and server.pid in ids
                        assert kernel.SetConsoleCtrlHandler(None, True)
                        assert kernel.GenerateConsoleCtrlEvent(0, 0)
                        assert server.wait(12) == 0
                    finally:
                        kernel.FreeConsole()
                assert server.wait(12) == 0
                with socket.socket() as s:
                    s.bind(("127.0.0.1",port))
                print(port,flush=True)
            finally:
                if server.poll() is None:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    main(*sys.argv[1:])

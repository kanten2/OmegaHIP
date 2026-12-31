"""CPU-only DOM smoke test. Use a local Chrome/Edge executable and a disposable profile."""
import argparse
import json
from contextlib import ExitStack
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import tempfile
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT/"web"
CSP = ("default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; "
       "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        """Local upstream for the router. No GPU configuration or model process."""
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or request["model"] != "mock":
            self.send_error(400)
            return
        data = {"model":"mock", "usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4},
                "timings":{"cache_n":2}}
        if request["stream"]:
            mime = "text/event-stream"
            data["choices"] = []
            payload = 'data: {"model":"mock","choices":[{"delta":{"content":"ok"}}]}\n\n'
            payload += "data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n"
        else:
            mime = "application/json"
            data["choices"] = [{"message":{"content":"ok"}}]
            payload = json.dumps(data)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.end_headers()
        self.wfile.write(payload.encode())

    def do_GET(self):
        resources = {
            "/": ("text/html", (WEB/"index.html").read_bytes()),
            "/assets/chat.css": ("text/css", (WEB/"chat.css").read_bytes()),
            "/assets/i18n.js": ("text/javascript", (WEB/"i18n.js").read_bytes()),
            "/assets/chat.js": ("text/javascript", (WEB/"chat.js").read_bytes()),
            "/test.js": ("text/javascript", (ROOT/"tools/test_web_ui.js").read_bytes()),
            "/v1/models": ("application/json", json.dumps({"data":[
                {"id":"Qwen4-35B-A3B"}, {"id":"Qwen3.8-27B-Dense"}]}).encode())
        }
        # Windows headless Chrome can clamp the outer window to 512 CSS px
        # even though --screenshot crops to 390. Give the page an exact viewport.
        policy = CSP
        if self.path.startswith(("/mobile/", "/desktop/")):
            _, layout, child = self.path.split("/",2)
            width,height = (390,844) if layout=="mobile" else (1280,850)
            if child not in ("home","settings","chat","test"):
                self.send_error(404)
                return
            policy = "default-src 'none'; frame-src 'self'; style-src 'unsafe-inline'"
            html = f'<style>body{{margin:0}}iframe{{border:none}}</style><iframe width="{width}" height="{height}" src="/test?{layout}#{child}"></iframe>'
            resources[self.path] = ("text/html",html.encode())
        if self.path in ("/test", "/test?mobile", "/test?desktop"):
            content = resources["/"][1].replace(b"</head>", b'<script defer src="/test.js"></script></head>')
            if "?" in self.path:
                policy = CSP.replace("frame-ancestors 'none'", "frame-ancestors 'self'")
            resources[self.path] = ("text/html",content)
        if self.path not in resources:
            self.send_error(404)
            return
        mime, content = resources[self.path]
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        if self.path == "/v1/models":
            self.send_header("X-Rocm-Model-Load", "1")
        self.send_header("Content-Security-Policy", policy)
        self.send_header("Content-Length",str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def test_router(engine, profile, upstream, flags):
    config = Path(profile) / "router-test.json"
    config.write_text(json.dumps({
        "listen":"127.0.0.1:0",
        "models":[{"id":name,"upstream_model":"mock","base_url":upstream+"v1"}
                  for name in ("local-a","local-b")]
    }))
    with subprocess.Popen([engine, config], stderr=subprocess.PIPE,
                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as router:
        try:
            line = router.stderr.readline()
            assert line.startswith(b"Listening on http://127.0.0.1:"), line
            base = line.decode().strip().split()[2].removesuffix("v1")
            assert router.stderr.readline().decode().strip() == "Web UI: " + base
            # Use the unmodified release page, including its actual CSP.
            dom = subprocess.run([*flags, "--dump-dom", base], timeout=45, check=True,
                                 capture_output=True, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).stdout
            assert b"<title>OmegaHIP</title>" in dom and b"</svg>OmegaHIP</div>" in dom, dom[:500]
            for name in ("local-a","local-b"):
                assert f'<option value="{name}">{name}</option>'.encode() in dom
            for stream in (True,False):
                conn = HTTPConnection("127.0.0.1", int(base.rstrip("/").split(":")[-1]), timeout=10)
                req = dict(model="local-b",messages=[],stream=stream,stream_options={"include_usage":True})
                conn.request("POST","/v1/chat/completions",json.dumps(req),{"Content-Type":"application/json"})
                response = conn.getresponse()
                content = response.read()
                assert response.status == 200, content
                if stream:
                    frames = [line[5:].strip() for line in content.splitlines() if line.startswith(b"data:")]
                    assert frames[-1]==b"[DONE]" and json.loads(frames[0])["choices"][0]["delta"]["content"]=="ok"
                    result = json.loads(frames[-2])
                else:
                    result = json.loads(content)
                    assert result["choices"][0]["message"]["content"]=="ok"
                assert result["model"]=="local-b" and result["timings"]["cache_n"]==2
                assert result["usage"]==dict(prompt_tokens=3, completion_tokens=1, total_tokens=4)
                conn.close()
            print("router DOM, JSON and SSE OK",flush=True)
        finally:
            router.terminate()


def test_discovery(engine, profile, flags):
    # Only discovery and static assets. A completion would launch a real GPU server.
    models = Path(profile) / "models with spaces"
    models.mkdir()
    command = [engine, "router", "--models-dir", models, "--listen", "127.0.0.1:0"]
    with subprocess.Popen(command, stderr=subprocess.PIPE,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as router:
        try:
            log = []
            for line in router.stderr:
                log.append(line)
                if line.startswith(b"Web UI: "):
                    break
            import urllib.request
            base = log[-1].decode().strip().split()[-1]
            http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            def catalog():
                return json.load(http.open(base+"v1/models",timeout=10))["catalog"]
            assert catalog()["models"]==[]
            for name in ("Qwen4-00001-of-00002", "Qwen4-00002-of-00002",
                         "Qwen3.8-27B", "Qwen3.8-27B-DFlash2-Q4_K_M", "missing-00001-of-00002"):
                (models / (name + ".gguf")).touch()
            request=urllib.request.Request(base+"api/models/rescan",b"{}",{"Content-Type":"application/json"})
            assert json.load(http.open(request,timeout=15))["revision"]==2
            data=catalog()
            assert data["models"][0]["paired"] and not data["models"][1]["paired"]
            assert data["missing"]==["missing-00002-of-00002.gguf"]
            dom = subprocess.run([*flags, "--dump-dom", base], timeout=45, check=True,
                                 capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
            assert b"<title>OmegaHIP</title>" in dom, dom[:500]
            model_options = dom.split(b'<select id="model"', 1)[1].split(b'</select>', 1)[0]
            assert b'<option value="Qwen3.8-27B">Qwen3.8-27B' in model_options and b'<option value="Qwen4">Qwen4' in model_options
            assert "OmegaHIP でモデルを選択してください".encode() in model_options and model_options.count(b"<option ") == 3, model_options
            print("auto router DOM and model list OK", flush=True)
        finally:
            router.terminate()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("browser",type=Path)
    cli.add_argument("--engine",type=Path,help="Check the embedded OmegaHIP UI and API using omega-hip.exe")
    cli.add_argument("--screenshots",action="store_true")
    args = cli.parse_args()
    if args.engine:
        engine = args.engine.resolve()
        help_text = subprocess.run([engine, "--help"], cwd=engine.parent, check=True,
                                   capture_output=True, timeout=10,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        assert all(label in help_text for label in
                   (b"OmegaHIP", b"omega-hip.exe serve", b"omega-hip.exe router", b"--open")), help_text
        print("OmegaHIP CLI help OK", flush=True)
    out = ROOT/"target"
    out.mkdir(exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1",0), Handler) as server, ExitStack() as stack:
        Thread(target=server.serve_forever,daemon=True).start()
        stack.callback(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}/"
        with tempfile.TemporaryDirectory(dir=out,ignore_cleanup_errors=True) as profile:
            for width,height in [(1280,850),(390,844)]:
                flags = [args.browser, "--headless","--disable-gpu","--disable-background-networking",
                         "--no-first-run","--no-default-browser-check","--disable-extensions",
                         "--user-data-dir="+str(Path(profile)/str(width)),f"--window-size={width},{height}",
                         "--virtual-time-budget=5000","--hide-scrollbars"]
                for case in (["home","settings","chat","test"] if args.screenshots else ["test"]):
                    mode = "--dump-dom" if case=="test" else "--screenshot="+str(out/f"ui-{case}-{width}.png")
                    url = base + ("mobile/"+case if width==390 else "desktop/"+case)
                    proc = subprocess.run([*flags,mode,url],timeout=45,capture_output=True,
                                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    if proc.returncode or (case=="test" and b'data-result="passed"' not in proc.stdout):
                        (out/"ui-failed.html").write_bytes(proc.stdout)
                        raise RuntimeError((proc.stderr[-600:]+proc.stdout[-800:]).decode(errors="replace"))
                    print(case,width,"OK",flush=True)
            if args.engine:
                test_router(engine, profile, base, flags)
                test_discovery(engine, profile, flags)


if __name__=="__main__":
    main()

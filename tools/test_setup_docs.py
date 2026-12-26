"""Check the packaged Windows guides without loading a model or opening a public listener."""
from pathlib import Path
import hashlib
import json
import posixpath
import re
import subprocess
import tempfile
import zipfile
from package_release import ZIP, VERSION, NOTES, check_paths, zip_readme

ROOT = Path(__file__).resolve().parents[1]


def verify_path_filter():
    partial = "/".join(("home", "Documents", "workspace", "project", "target", "vendor42", "lib.rs"))
    for sample in (partial, partial.replace("/", "\\"), partial.replace("/", "\\\\"),
                   "D:" + "/Users" + "/tester/src", "target/" + "vendor42/lib.rs"):
        for encoding in ("utf-8", "utf-16le", "utf-16be"):
            try:
                check_paths("fixture", b"MZ\0" + sample.encode(encoding))
            except ValueError:
                continue
            raise AssertionError((sample, encoding))
    check_paths("fixture", b"https://github.com/example/project deps/library/src/lib.rs")


def verify():
    verify_path_filter()
    digest = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    assert ZIP.with_suffix(".zip.sha256").read_text().split() == [digest, ZIP.name]
    with zipfile.ZipFile(ZIP) as archive, tempfile.TemporaryDirectory() as tmp:
        names = archive.namelist()
        assert not archive.testzip()
        for name in names:
            check_paths(name, archive.read(name))
        for name in ("LICENSE-MIT", "LICENSE-APACHE"):
            assert archive.read(name) == (ROOT / name).read_bytes()
        assert sorted(n for n in names if n.endswith((".exe", ".dll", ".gguf"))) == ["omega-hip.exe"]
        assert "AGENTS.md" not in names
        assert f"<small id=\"appVersion\">v{VERSION}</small>" in (ROOT / "web/index.html").read_text(encoding="utf8")
        assert f"<small id=\"appVersion\">v{VERSION}</small>".encode() in archive.read("omega-hip.exe")
        assert f"OmegaHIP v{VERSION}" in archive.read("NOTICE.ja.txt").decode()
        snippets = []
        for name in ("README.md", "README.ja.md", "docs/AGENT_SETUP.md"):
            raw = archive.read(name)
            source = (ROOT / name).read_bytes()
            assert raw == (zip_readme(source) if name.startswith("README") else source)
            doc = raw.decode("utf-8")
            for href in re.findall(r"\]\(([^)]+)\)", doc):
                if not href.startswith(("https://", "http://", "#")):
                    path = posixpath.normpath(posixpath.join(posixpath.dirname(name), href.split("#")[0]))
                    assert path in names, (name, path)
            if name.startswith("README"):
                snippets.append(re.findall(r"~~~powershell\s+(.*?)~~~", doc, re.S))
                layout = re.search(r"~~~text\s+(.*?)~~~", doc, re.S)[1]
                for line in layout.splitlines()[1:]:
                    item = line.split()[0]
                    if item.endswith("/"):
                        assert any(path.startswith(item) for path in names), item
                    else:
                        assert item in names, item
        assert snippets[0] == snippets[1] and len(snippets[0]) == 6
        checksum = snippets[0][0].strip()
        assert "Get-FileHash" in checksum and ZIP.name in checksum and "\n" not in checksum
        for guide in ("docs/AGENT_SETUP.md", *NOTES):
            assert checksum in archive.read(guide).decode()
        assert json.loads(archive.read("router.example.json"))["listen"] == "127.0.0.1:19486"
        archive.extractall(tmp)
        folder = Path(tmp)
        exe = folder / "omega-hip.exe"

        def run(*args):
            return subprocess.run([exe, *args], cwd=folder, capture_output=True, timeout=10,
                                  creationflags=subprocess.CREATE_NO_WINDOW)

        version = run("--version")
        assert version.returncode == 0 and version.stdout.strip() == VERSION.encode()
        help_result = run("--help")
        assert help_result.returncode == 0 and f"OmegaHIP v{VERSION}".encode() in help_result.stdout
        for command in ("setup", "doctor", "bench"):
            assert f"omega-hip.exe {command}".encode() in help_result.stdout
        preview = run("setup", "--dry-run", "--managed-only", "--skip-inkling")
        plan = json.loads(preview.stdout)
        assert preview.returncode == 0 and not plan["applied"]
        assert "llama.dll" in plan["files"] and "nvfp4_hip.dll" not in plan["files"]
        amd = json.loads(run("setup", "--download-hip", "--dry-run").stdout)
        assert amd["amd"]["bytes"] == 758050981 and len(amd["amd"]["files"]) == 3
        assert not amd["applied"] and len(amd["files"]) == 9
        assert run("setup", "--offline", "--download-hip", "--apply", "--yes").returncode != 0
        assert not list((folder / "runtime/bin").iterdir())
        for cmd, port in (("serve", 19488), ("router", 19486)):
            assert f"{cmd} 127.0.0.1:{port}".encode() in help_result.stdout
            source = "src/discovery.rs" if cmd == "router" else "src/inkling/server.rs"
            assert f'"127.0.0.1:{port}"' in (ROOT / source).read_text(encoding="utf8")
            # Empty models directory and absent base ensure no GPU or public listener.
            args = ["--models-dir", "models"] if cmd == "router" else ["missing.gguf"]
            result = run(cmd, *args, "--listen", "0.0.0.0:19488")
            assert result.returncode and b"requires a loopback address" in result.stderr
        import urllib.request
        with subprocess.Popen([exe,"router","--models-dir","models","--listen","127.0.0.1:0"],
                              cwd=folder, stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW) as proc:
            try:
                base = next(line.split()[2].decode().removesuffix("/v1") for line in proc.stderr
                            if line.startswith(b"Listening on "))
                http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                assert json.load(http.open(base+"/v1/models", timeout=5))["data"]==[]
                for action in ("models/rescan","system/shutdown"):
                    request=urllib.request.Request(base+"/api/"+action,b"{}",{"Content-Type":"application/json"})
                    assert http.open(request, timeout=10).status==200
                assert proc.wait(timeout=10)==0
            finally:
                if proc.poll() is None: proc.kill()
        invalid = run("serve", "missing.gguf", "--runtime-bin", "runtime/bin")
        assert invalid.returncode and b"amdhip64 DLL not found" in invalid.stderr
        print("Verified guide examples, ZIP paths, local links, default ports, loopback and missing inputs", digest)


if __name__ == "__main__":
    verify()

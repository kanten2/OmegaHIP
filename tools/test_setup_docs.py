"""Check the packaged Windows guides without loading a model or opening a public listener."""
from pathlib import Path
import hashlib
import json
import posixpath
import re
import subprocess
import tempfile
import zipfile
from package_release import check_paths, zip_readme

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "dist/omega-hip-v0.2.0-windows-x64.zip"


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
        assert snippets[0] == snippets[1] and len(snippets[0]) == 5
        assert json.loads(archive.read("router.example.json"))["listen"] == "127.0.0.1:19486"
        archive.extractall(tmp)
        folder = Path(tmp)
        exe = folder / "omega-hip.exe"

        def run(*args):
            return subprocess.run([exe, *args], cwd=folder, capture_output=True, timeout=10,
                                  creationflags=subprocess.CREATE_NO_WINDOW)

        help_result = run("--help")
        assert help_result.returncode == 0 and b"OmegaHIP v0.2.0" in help_result.stdout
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
        empty = run("router", "--models-dir", "models")
        assert empty.returncode and b"GGUF" in empty.stderr
        invalid = run("serve", "missing.gguf", "--runtime-bin", "runtime/bin")
        assert invalid.returncode and b"amdhip64 DLL not found" in invalid.stderr
        print("Verified guide examples, ZIP paths, local links, default ports, loopback and missing inputs", digest)


if __name__ == "__main__":
    verify()

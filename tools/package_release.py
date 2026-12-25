"""Build the Windows x64 release from locked dependencies and embedded HIP modules."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import zipfile

from prepare_release_body import LANGUAGES, note_name

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.search(r'(?m)^version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"', (ROOT / "Cargo.toml").read_text(encoding="utf8"))[1]
ZIP = ROOT / f"dist/omega-hip-v{VERSION}-windows-x64.zip"
ASSETS = ROOT / "release/v1"
IMAGES = tuple(f"docs/images/{chart}-{lang}.png"
               for lang in ("en", "ja") for chart in ("chat", "overview", "switch", "prefill", "decode",
                                                          "v016-chat", "v016-speed", "v016-switch"))
NOTE_IMAGES = tuple(f"docs/images/v015-launch-{kind}-{lang}.png"
                    for lang in ("en", "ja") for kind in ("decode", "prefill", "openwebui", "switch"))
NOTES = tuple("release/v1/" + note_name(locale) for locale, _ in LANGUAGES)
QUICK_GUIDES = tuple(f"README.{locale}.md" for locale, _ in LANGUAGES if locale not in ("", "ja"))


def release_flags(meta):
    # rustc uses the last matching prefix. Map nested source roots last.
    roots = {Path.home(): "home", ROOT: ".", Path(meta["target_directory"]): "build"}
    for p in meta["packages"]:
        if p["source"] and p["source"].startswith("registry+"):
            roots[Path(p["manifest_path"]).parent.parent] = "deps"
    flags = [f"--remap-path-prefix={path}={roots[path]}"
             for path in sorted(roots, key=lambda p: (len(p.parts), str(p)))]
    return flags + ["-C", "link-arg=/Brepro", "-C", "link-arg=/PDBALTPATH:omega_hip.pdb"]


# Cover paths left behind by partial remapping, including Windows wide strings.
LOCAL_PATH = re.compile(
    rb"(?i)[a-z]:/(?!/)(?:[a-z0-9_ .-]{3,}|(?:[\xc2-\xf4][\x80-\xbf]+){2,}/)"
    rb"|(?:home|users/[^/\x00\r\n]{1,100})/(?:documents|desktop|downloads|appdata|onedrive)/"
    rb"(?:(?:[^/\r\n]{1,150}/){0,3}target/vendor[0-9_.-]*/)?"
    rb"|(?:documents|desktop)/[^/\x00\r\n]{1,100}/[^/\x00\r\n]{1,150}/target/"
    rb"|target/vendor[0-9_.-]*/|/(?:users|home)/[^/ \r\n]{1,100}/"
)


WIDE_ASCII = re.compile(rb"(?:[\x20-\x7e]\x00){6,}")


def check_paths(name, data):
    norm_ascii = data.replace(b"\\\\", b"/").replace(b"\\", b"/")
    count = sum(1 for _ in LOCAL_PATH.finditer(norm_ascii))
    for m in WIDE_ASCII.finditer(data):
        wide_text = m.group(0)[::2].replace(b"\\\\", b"/").replace(b"\\", b"/")
        count += sum(1 for _ in LOCAL_PATH.finditer(wide_text))
    if count:
        raise ValueError(f"Local path in {name} ({count} matches)")


def notices(packages):
    parts = []
    for p in sorted(packages, key=lambda p: (p["name"], p["version"])):
        if not p["source"]:
            continue
        folder = Path(p["manifest_path"]).parent
        parts.append(f"{p['name']} {p['version']}  {p['license']}  {p['repository']}")
        files = sorted(f for f in folder.iterdir() if f.is_file() and
                       f.name.upper().startswith(("LICENSE", "COPYING", "NOTICE")))
        if not files:
            if p["name"] != "eventsource-stream" or p["version"] != "0.2.3":
                raise ValueError(f"Missing license for {p['name']}")
            parts.extend(p["authors"] + ["Apache-2.0 (see LICENSE-APACHE below)"])
        for f in files:
            parts.extend([f.name, f.read_text(encoding="utf-8")])
    return "\n\n".join(parts).encode()


def zip_readme(data):
    """Remove the repository banner and keep historical charts collapsed."""
    public, marker, _ = data.partition(b"<!-- source-only -->")
    if not marker or not public.strip():
        raise ValueError("Missing public README section")
    public = re.sub(rb"(?ms)^<!-- github-banner -->.*?^<!-- /github-banner -->\r?\n\r?\n", b"", public)
    return public


def package(meta):
    exe = Path(meta["target_directory"]) / "release/omega-hip.exe"
    sysroot = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    files = {"models/": b"", "runtime/bin/": b"", "omega-hip.exe": exe.read_bytes(),
             "openwebui/openwebui_omegahip_tool.py": (ROOT / "tools/openwebui_omegahip_tool.py").read_bytes(),
             "docs/AGENT_SETUP.md": (ROOT / "docs/AGENT_SETUP.md").read_bytes(),
             "licenses/ggml-MIT.txt": (ASSETS / "ggml-MIT.txt").read_bytes(),
             "licenses/Rust.html": (sysroot / "share/doc/rust/COPYRIGHT-library.html").read_bytes(),
             "licenses/crates.txt": notices(meta["packages"])}
    for name in ("LICENSE-MIT", "LICENSE-APACHE", *IMAGES, *NOTE_IMAGES, *NOTES, *QUICK_GUIDES):
        files[name] = (ROOT / name).read_bytes()
    for name in ("README.md", "README.ja.md"):
        files[name] = zip_readme((ROOT / name).read_bytes())
    for name in ["start-webui.bat", "start-webui.ps1", "router.example.json", "NOTICE.ja.txt"]:
        files[name] = (ASSETS / name).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if subprocess.check_output([exe, "--version"]).strip() != VERSION.encode():
        raise ValueError("Binary version does not match Cargo.toml")
    out = ZIP
    out.parent.mkdir(exist_ok=True)
    for name, data in files.items():
        if name.lower().endswith((".dll", ".gguf", ".pdb", ".exe")) and name != exe.name:
            raise ValueError(f"Unexpected binary in release: {name}")
        check_paths(name, data)
    with zipfile.ZipFile(out, "w") as z:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 0
            entry.external_attr = 16 if name.endswith("/") else 32
            z.writestr(entry, data, zipfile.ZIP_DEFLATED, compresslevel=9)
            print(name, len(data))
    with zipfile.ZipFile(out) as z:
        if sorted(z.namelist()) != sorted(files) or z.testzip() is not None:
            raise ValueError("ZIP verification failed")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".zip.sha256").write_bytes(f"{digest}  {out.name}\n".encode())
    print(out.name, out.stat().st_size, digest)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="optional Cargo config for vendored dependencies")
    args = parser.parse_args()
    cargo = ["cargo"] + (["--config", args.config] if args.config else [])
    for key in ("Q4_FIRST", "Q4_SECOND", "Q4_CASES"):
        if not Path(os.environ.get(key, "")).is_file():
            parser.error(f"Set {key} for the real model tests")
    if "x86_64-pc-windows-msvc" not in subprocess.check_output(["rustc", "-vV"], text=True):
        parser.error("Use x64 MSVC Rust")
    meta = json.loads(subprocess.check_output(cargo + ["metadata", "--locked", "--filter-platform", "x86_64-pc-windows-msvc", "--format-version", "1"]))
    os.environ["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(release_flags(meta))
    subprocess.run(cargo + ["test", "--release", "--locked", "--", "--include-ignored"], check=True)
    subprocess.run(cargo + ["build", "--release", "--locked"], check=True)
    package(meta)

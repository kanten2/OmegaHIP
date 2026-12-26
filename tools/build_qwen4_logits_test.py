"""Build a private gfx1100 verifier. Never overwrite shipped code objects."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def build(rocm, ggml, out):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(rocm), env.get("PYTHONPATH", "")])
    env["PATH"] = str(rocm / "bin") + os.pathsep + env["PATH"]
    modules = json.loads((ROOT / "tools/hip-modules.json").read_text())
    source, *flags = modules["qwen4-mtp"].split()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for directory in ("src", "web", "kernels"):
            shutil.copytree(ROOT / directory, stage / directory)
        for name in ("Cargo.toml", "Cargo.lock", "decode-d2-fallback-calibration.json",
                     "decode-qwen38-gemv-calibration.json", "decode-qwen38-calibration.json"):
            shutil.copy2(ROOT / name, stage / name)
        subprocess.run([
            rocm / "bin/amdclang++.exe", "-x", "hip", "--offload-device-only",
            "--offload-arch=gfx1100", "-O3", "-I" + str(ggml),
            *["-D" + d for d in flags], "-DQ4_LOGITS_TEST",
            "kernels/" + source + ".hip", "-o", "kernels/qwen4-mtp-gfx1100.co",
        ], cwd=stage, env=env, check=True)
        subprocess.run(["cargo", "build", "--release", "--locked", "--features",
                        "qwen4-logits-test", "--target-dir", out / "cargo"],
                       cwd=stage, env=env, check=True)
        shutil.copy2(out / "cargo/release/omega-hip.exe", out / "omega-hip.exe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("rocm", "ggml", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    build(args.rocm.resolve(), args.ggml.resolve(), args.out.resolve())

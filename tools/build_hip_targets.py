"""Build the complete HIP matrix with the Windows ROCm SDK (CPU only)."""
import argparse
import hashlib
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

TARGETS = ["gfx1100","gfx1101","gfx1102","gfx1200","gfx1201"]
ROOT = Path(__file__).resolve().parents[1]
ALLOWED_WMMA_OPS = {
    "v_wmma_f32_16x16x16_f16",
    "v_wmma_f32_16x16x16_bf16",
    "v_wmma_i32_16x16x16_iu8",
}
NON_WMMA_DEFAULT_PREFIXES = (
    "muse-glimmer-",
    "qwen35-",
)


def run(*args):
    proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = proc.stdout.decode(errors="replace")
    if proc.returncode:
        raise RuntimeError(out[-3000:])
    return out


def matches_isa(notes, arch):
    # Both HIP target spellings occur in the prebuilds. Match the entire
    # architecture (including the numeric prefix in the versioned spelling)
    # and require the independent ELF machine flag in either case.
    if arch not in TARGETS:
        return False
    isa = arch[3:]
    targets = {
        f"amdgcn-amd-amdhsa--{arch}",
        f"amdgpu{isa[:2]}.{isa[2:]}-amd-amdhsa-unknown-{arch}",
    }
    found = re.findall(r"^\s*amdhsa\.target:\s+(\S+)", notes, re.MULTILINE)
    return (bool(re.search(rf"\bEF_AMDGPU_MACH_AMDGCN_{arch.upper()}\b", notes))
            and len(found) == 1 and found[0] in targets)


def inspect(path, arch):
    notes = run(llvm/"llvm-readobj.exe","--notes","--file-headers",path)
    if not matches_isa(notes, arch):
        raise ValueError(f"ISA mismatch: {path} {notes[:800]}")
    scratch = max(map(int,re.findall(r"\.private_segment_fixed_size:\s+(\d+)",notes)))
    spills = max(map(int,re.findall(r"\.vgpr_spill_count:\s+(\d+)",notes)))
    sgpr = max(map(int,re.findall(r"\.sgpr_spill_count:\s+(\d+)",notes)))
    # SGPR moves to VGPRs are not scratch traffic. Only the existing O tile
    # has them. The 8-byte private frame is specific to Qwen4 GQA.
    limit = 8 if path.name.startswith(("qwen4-batch-","qwen4-forward-","qwen4-mtp-")) else 0
    if scratch>limit or spills or re.search(r"\.uses_dynamic_stack:\s+true",notes):
        raise ValueError(f"unexpected scratch or register spills: {path}, {scratch} bytes, {spills} spills")
    asm = run(llvm/"llvm-objdump.exe","-d",path)
    wmma_matches = re.findall(r"\b(v_wmma_[a-z0-9_]+)\b", asm)
    wmma = len(wmma_matches)
    wmma_ops = {}
    for op in wmma_matches:
        wmma_ops[op] = wmma_ops.get(op, 0) + 1
    bad_ops = sorted(set(wmma_ops) - ALLOWED_WMMA_OPS)
    if bad_ops:
        raise ValueError(f"disallowed WMMA opcode(s) in {path}: {bad_ops}")
    # Ensure no single GPU kernel mixes FP16 and BF16 WMMA paths in the same body.
    cur_fn = "<preamble>"
    fn_fp_modes = {}
    for line in asm.splitlines():
        m_fn = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            continue
        if "v_wmma_f32_16x16x16_f16" in line:
            fn_fp_modes.setdefault(cur_fn, set()).add("f16")
        elif "v_wmma_f32_16x16x16_bf16" in line:
            fn_fp_modes.setdefault(cur_fn, set()).add("bf16")
    for fn, modes in fn_fp_modes.items():
        if "f16" in modes and "bf16" in modes:
            raise ValueError(f"mixed FP16/BF16 WMMA in kernel {fn} of {path}")
    if arch.startswith("gfx12") and wmma:
        raise ValueError(f"WMMA detected in {path}")
    if path.name.startswith(NON_WMMA_DEFAULT_PREFIXES) and not path.name.startswith(("muse-glimmer-wmma-", "qwen35-q3k-prefill-")) and wmma:
        raise ValueError(f"unexpected WMMA in non-WMMA default module {path}: {wmma_ops}")
    if arch.startswith("gfx11") and path.name.startswith(("q-gate-wmma-","expert-gate-wmma-","qwen38-")) and not wmma:
        raise ValueError(f"missing RDNA3 WMMA: {path}")
    return dict(bytes=path.stat().st_size,isa=arch,max_private_bytes=scratch,
                vgpr_spills=spills,sgpr_spills=sgpr,wmma=wmma,wmma_ops=wmma_ops,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def build(name):
    src,*defines = modules[name].split()
    source = Path("kernels",src+".hip")
    if args.verify:
        return {a:inspect(dest/f"{name}-{a}.co",a) for a in TARGETS}
    flags = ["-D"+d for d in defines]
    if (not src.startswith("qwen") or src == "qwen35_embed_q3k") and src not in ("dflash","expert_gate_tile4","expand_expert_rows"):
        flags += ["-ffp-contract=off","-fno-unsafe-math-optimizations"]
    with tempfile.TemporaryDirectory(dir="target") as tmp:
        bundle = Path(tmp)/"hip.bundle"
        run(clang,"-x","hip","--offload-device-only",*["--offload-arch="+a for a in TARGETS],
            "-O3","-I"+args.ggml,"-I"+args.nvfp4,*flags,source,"-o",bundle)
        paths=[Path(tmp)/f"{name}-{a}.co" for a in TARGETS]
        run(bundler,"--unbundle","--type=o","--targets="+",".join(
            "hipv4-amdgcn-amd-amdhsa--"+a for a in TARGETS),"--input="+str(bundle),
            *["--output="+str(p) for p in paths])
        report={a:inspect(p,a) for a,p in zip(TARGETS,paths)}
        for p in paths:
            p.replace(dest/p.name)
        return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("rocm","ggml","nvfp4"):
        parser.add_argument("--"+flag,required=True,type=os.path.abspath)
    parser.add_argument("--jobs",type=int,default=6)
    parser.add_argument("--out",type=Path,default=Path("kernels"))
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--only",nargs="+")
    args=parser.parse_args()
    dest=args.out.resolve()
    dest.mkdir(exist_ok=True,parents=True)
    os.chdir(ROOT)
    Path("target").mkdir(exist_ok=True)
    os.environ["PYTHONPATH"]=os.pathsep.join([args.rocm,os.getenv("PYTHONPATH","")])
    clang=Path(args.rocm)/"bin/amdclang++.exe"
    bundler=Path(run(clang,"--print-prog-name=clang-offload-bundler").strip()).with_suffix(".exe")
    llvm=bundler.parent
    modules=json.loads(Path("tools/hip-modules.json").read_text())
    if {v.split()[0] for v in modules.values()}!={p.stem for p in Path("kernels").glob("*.hip")}:
        raise ValueError("Update hip-modules.json for all HIP sources")
    records={}
    failed=[]
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        jobs={pool.submit(build,k):k for k in (args.only or modules)}
        for job in concurrent.futures.as_completed(jobs):
            k=jobs[job]
            try:
                records[k]=job.result()
                print("OK",k,flush=True)
            except Exception as e:
                failed.append(k)
                print("FAIL",k,e,flush=True)
    if failed:
        raise SystemExit("Failed: "+", ".join(failed))
    if not args.only:
        Path("hip-targets.json").write_text(json.dumps(records,indent=2,sort_keys=True)+"\n")

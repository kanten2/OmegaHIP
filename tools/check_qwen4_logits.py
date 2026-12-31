"""Strict comparison of committed FP32 rows from test_qwen4_logits.ps1."""
import collections
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

VOCAB = 248320
PROMPTS = [1, 27, 47, 60, 19, 1293, 2047, 2048, 2049, 2501, 4081]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(a, b, ids, label):
    shape = (len(ids), VOCAB)
    require(a.shape == b.shape == shape and len(ids) > 0, f"{label}: row count")
    require(np.isfinite(a).all() and np.isfinite(b).all(), f"{label}: NaN/Inf")
    unequal = a.view("<u4") != b.view("<u4")
    if unequal.any():
        row, word = np.unravel_index(unequal.argmax(), unequal.shape)
        raise ValueError(f"{label}: {unequal.sum()} mismatches; first row={row}, "
                         f"id={word}: {a[row,word]!r} vs {b[row,word]!r}; "
                         f"max_abs={np.max(np.abs(a-b))}")
    require(a.argmax(axis=1).tolist() == ids, f"{label}: Top-1")
    return hashlib.sha256(a).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(root, quant, mode):
    path = root / f"{quant}-{mode}"
    log = (path / "stderr.txt").read_text(encoding="utf-8-sig")
    require("RX 7900 XTX gfx1100" in log, "XTX required")
    data = load(path / "report.json")["cases"]
    require([c["prompt"] for c in data] == PROMPTS, f"{mode}: prompts")
    return data, re.findall(r"AUD pos=(\d+) width=(\d+) keep=(\d+) graph=(\w+)", log)


def run(root, output):
    report = load(root / "meta.json")
    report.update(device="RX 7900 XTX gfx1100", vocab=VOCAB, temperature=0, ctx=4096,
                  test="tools/test_qwen4_logits.ps1", cases_sha256=hashlib.sha256(
                      (root / "cases.json").read_bytes()).hexdigest())
    report["results"] = {}
    for quant in ("IQ4_XS", "IQ3_XXS"):
        base, trace = check(root, quant, "m1")
        require(not trace and all("dflash" not in c and "mtp" not in c for c in base), "bad M1")
        for mode in ("df", "sync", "release", "rollback"):
            label = f"{quant}-{mode}"
            audit = mode in ("df", "sync")
            trials, trace = check(root, quant, mode)
            widths = collections.Counter()
            offset = restores = total = verified = total_rejected = 0
            mode_lazy = None
            cases = []
            for i, (m1, case) in enumerate(zip(base, trials, strict=True)):
                ids = m1["generated"]
                n = len(ids)
                total += n
                name = f"{label} prompt={case['prompt']}"
                require(n and ids == case["generated"] and case["finish_reason"] ==
                        m1["finish_reason"] in ("length", "eog"), name + ": tokens/finish")
                row = dict(prompt=case["prompt"], count=n, finish=case["finish_reason"],
                           id_sha256=hashlib.sha256(np.asarray(ids, dtype="<u4")).hexdigest())
                stats = case["dflash"]
                restores += stats["restores"]
                require(stats["rounds"] > 0, name + ": DFlash inactive")
                gdn_lazy = stats.get("gdn_lazy")
                if mode == "rollback":
                    require(gdn_lazy is False or gdn_lazy is None, name + ": rollback must disable gdn_lazy")
                    is_lazy = False
                else:
                    require(isinstance(gdn_lazy, bool), name + ": missing gdn_lazy flag")
                    is_lazy = gdn_lazy
                if mode_lazy is None:
                    mode_lazy = is_lazy
                else:
                    require(mode_lazy == is_lazy, name + ": inconsistent gdn_lazy mode")
                if is_lazy:
                    require(stats["restores"] == 0, name + ": lazy path must report 0 restores")
                if audit:
                    start = case["prompt"]
                    rejected = 0
                    for _ in range(stats["rounds"]):
                        pos, width, keep, graph = trace[offset]
                        offset += 1
                        w, k = int(width), int(keep)
                        require(int(pos) == start and 1 <= k <= w and w in (2, 3, 4, 8)
                                and graph == str(mode == "df").lower(), name + ": trace")
                        start += k
                        verified += k
                        widths[w] += 1
                        rejected += k < w
                    total_rejected += rejected
                    if is_lazy:
                        require(stats["restores"] == 0 and
                                n - (start - case["prompt"]) in (1, 2), name + ": prefix")
                    else:
                        require(rejected == stats["restores"] and
                                n - (start - case["prompt"]) in (1, 2), name + ": prefix")
                    a, b = [np.fromfile(root / f"{quant}-{suffix}/{i}.bin",
                                        dtype="<f4").reshape(-1, VOCAB) for suffix in ("m1", mode)]
                    row["equal_fp32_sha256"] = compare(a, b, ids, name)
                cases.append(row)
            require(offset == len(trace), label + ": trace count")
            if mode == "rollback" or not mode_lazy:
                require(restores > 0, label + ": eager rollback coverage")
            elif audit:
                require(total_rejected > 0 and restores == 0, label + ": lazy rejection coverage")
            result = dict(positions=total, restores=restores, gdn_lazy=bool(mode_lazy),
                          cases=cases, ids_and_finish_equal=True)
            if audit:
                require(set(widths) == {2, 3, 4, 8}, label + ": width coverage")
                result.update(verify_positions=verified, rounds=offset, widths=dict(widths),
                              fp32_elements=VOCAB * total, different_bits=0,
                              max_abs=0.0, finite=True, top1_equal=True)
            print(label, total, verified, widths, restores)
            report["results"][label] = result
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))

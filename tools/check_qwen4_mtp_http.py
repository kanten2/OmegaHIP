"""Paired local Qwen4 generation tests. Run via check-qwen4-mtp-http.ps1."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from check_qwen4_http import check
from check_qwen4_prefix import probe


def gate(label):
    print(label, flush=True)
    if input() != "go":
        raise RuntimeError("GPU not granted")


def run(exe, model, runtime, out, enabled, test_default=False):
    root = Path(out)/str(enabled)
    root.mkdir()
    env={k:v for k,v in os.environ.items() if not k.startswith("QWEN")}
    if not (enabled and test_default):
        env["QWEN4_MTP"]=str(enabled)
    if test_default:
        env.pop("INKLING_AUTOCONFIG",None)
    gate(f"start-{enabled}")
    worker=subprocess.Popen([exe,"serve",model,"--runtime-bin",runtime,"--model-id","qwen4",
                             "--listen","127.0.0.1:0","--ctx","4096"],env=env,stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
    records={}
    try:
        for line in worker.stderr:
            match=re.search(rb"listening on (http://127\.0\.0\.1:\d+)/v1",line)
            if match:
                url=match[1].decode()
                break
        else:
            raise RuntimeError("No listener")
        def call(path, body=None):
            req=urllib.request.Request(url+path, data=None if body is None else json.dumps(body).encode(),
                                       headers={"Content-Type":"application/json"})
            return urllib.request.urlopen(req, timeout=90)
        def get(path, body=None):
            with call(path,body) as response:
                return json.load(response)
        # Drain the worker continuously so diagnostic logs never block decoding.
        import threading
        log=[]
        drain=threading.Thread(target=lambda:log.extend(worker.stderr))
        drain.start()
        assert get("/api/status")["mtp"]==bool(enabled)
        for name in ("base","base_sse","stop","stop_sse","partial","partial_sse",
                     "limit","limit_sse","cut_prefill","after_prefill","cut_decode_sse",
                     "after_decode","think","think_sse","closing","closing_sse","after_think"):
            gate(name)
            r=check(url,root,name)
            (root/(name+".json")).write_text(json.dumps(r),encoding="utf8")
            if "reason" in r:
                records[name]=[r["sha256"],r["reason"],r["usage"]["completion_tokens"]]
        for name in ("first","repeat","second","third","edited","long","long_follow","long_third"):
            gate(name)
            r=probe(url,root,name)
            (root/(name+".json")).write_text(json.dumps(r),encoding="utf8")
            choice=r["response"]["choices"][0]
            records[name]=[hashlib.sha256(choice["message"]["content"].encode()).hexdigest(),
                           choice["finish_reason"],r["response"]["usage"]["completion_tokens"]]
        gate("sample")
        req=dict(model="qwen4",temperature=0.7,seed=42,max_tokens=32,
                 messages=[dict(role="user",content="日本の四季を短く説明してください。")],
                 chat_template_kwargs=dict(enable_thinking=False))
        choice=get("/v1/chat/completions",req)["choices"][0]
        records["sample"]=[hashlib.sha256(choice["message"]["content"].encode()).hexdigest(),
                           choice["finish_reason"]]
        gate("generation-stop")
        req.update(stream=True,temperature=0,max_tokens=1000,
                   messages=[dict(role="user",content="1から500まで順番に数えてください。")])
        with call("/v1/chat/completions",req) as stream:
            for line in stream:
                if b'"content"' in line:
                    get("/api/generation/stop",{})
                    break
            else:
                raise RuntimeError("No streamed reply")
            assert b"[DONE]" not in stream.read()
        gate("resume")
        assert check(url,root,"base")["sha256"]==records["base"][0]
        gate("bench")
        bench=get("/api/system/bench",{"model":"qwen4","tokens":64})
        assert bench["mtp"]==bool(enabled)
        (root/"bench.json").write_text(json.dumps(bench))
        gate("shutdown")
        get("/api/system/shutdown",{})
        assert worker.wait(20)==0
        drain.join()
        stats=[json.loads(line)["stats"] for line in log if b'"event":"qwen4_mtp"' in line]
        if enabled:
            assert any(not s["enabled"] for s in stats)
            assert any(s["rounds"]>0 for s in stats)
        (root/"stats.json").write_text(json.dumps(stats))
        (root/"summary.json").write_text(json.dumps(records))
        return records
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()


if __name__=="__main__":
    default=sys.argv[-1]=="--test-default"
    args=sys.argv[1:5]
    a,b=[run(*args,i,default) for i in (0,1)]
    assert a==b,[k for k in a if a[k]!=b[k]]
    Path(args[-1],"passed.json").write_text(json.dumps(a))

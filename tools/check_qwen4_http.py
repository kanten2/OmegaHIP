"""Run one HTTP regression probe under abba-qwen4-api.ps1 -Lifecycle."""
import hashlib
import http.client
import json
import socket
import struct
import sys
import time
from pathlib import Path
from urllib.parse import urlparse


def check(url, root, name):
    endpoint = urlparse(url)
    assert endpoint.hostname == "127.0.0.1"
    client = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=60)
    test = name.removesuffix("_sse")
    stream = name.endswith("_sse")
    thinking = test in ("think", "opening", "closing")
    question = "富士山の高さを、日本語の一文だけで簡潔に答えてください。"
    if thinking:
        question = "1+1は？答えは数字だけで。"
    if test == "cut_prefill":
        question = "あいうえお。" * 140
    if test == "cut_decode":
        question = "1から500まで順番に数えてください。"
    req = dict(model="qwen4", temperature=0, max_tokens=1500 if thinking or test=="cut_decode" else 128,
               stream=stream, stream_options=dict(include_usage=True),
               chat_template_kwargs=dict(enable_thinking=thinking),
               messages=[dict(role="user",content=question)])
    if test == "stop":
        req["stop"] = ["該当なし", "3,776メートル"]
    if test == "opening":
        req["stop"] = "<think>"
    if test == "closing":
        req["stop"] = "</think>"
    if test == "partial":
        req["stop"] = "です。続き"
    if test == "limit":
        req["max_tokens"] = 1
    if test == "bad":
        req["chat_template_kwargs"]["enable_thinking"] = "false"
    if test == "context":
        req["messages"][0]["content"] = "1234567890"*240
    if test == "temperature":
        req["temperature"] = -1
    start = time.perf_counter()
    client.request("POST", "/v1/chat/completions", json.dumps(req).encode(), {"Content-Type":"application/json"})
    sock = client.sock

    def abort():
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack("HH",1,0))
        client.close()

    if test == "cut_prefill":
        time.sleep(0.18)
        abort()
        return dict(abort_ms=1000*(time.perf_counter()-start))
    response = client.getresponse()
    if test in ("bad","temperature","context"):
        assert response.status==400, response.status
        return dict(status=response.status,message=json.loads(response.read())["error"]["message"])
    assert response.status == 200, response.status
    chunks = []
    if stream:
        finish = []
        usage = timings = None
        done = False
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data==b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if "usage" in event:
                assert not event["choices"] and usage is None and len(finish)==1
                usage, timings = event["usage"], event["timings"]
            for item in event["choices"]:
                if item["finish_reason"]:
                    finish.append(item["finish_reason"])
                if content := item["delta"].get("content"):
                    assert not finish
                    chunks.append(content)
                    if test=="cut_decode" and len(chunks)==5:
                        response.close()
                        abort()
                        return dict(abort_ms=1000*(time.perf_counter()-start), chunks=len(chunks))
        assert done and usage and len(finish)==1 and test!="cut_decode"
        text,reason="".join(chunks),finish[0]
    else:
        body=json.loads(response.read())
        result=body["choices"][0]
        text,reason=result["message"]["content"],result["finish_reason"]
        usage,timings=body["usage"],body["timings"]
    elapsed=1000*(time.perf_counter()-start)
    client.close()
    count=usage["completion_tokens"]
    assert usage["total_tokens"]==usage["prompt_tokens"]+count
    assert timings["predicted_n"]==max(0,count-1)
    assert reason==("length" if test=="limit" else "stop"), (test,reason,count)
    assert "\ufffd" not in text
    record=dict(http_ms=elapsed,reason=reason,usage=usage,timings=timings,
                sha256=hashlib.sha256(text.encode()).hexdigest(),chunks=len(chunks))
    if test=="think":
        assert text.startswith("<think>") and text.count("</think>")==1
        assert text.count("<think>")==1 and text.split("</think>")[1].strip()=="2"
    elif test=="closing":
        assert text.startswith("<think>") and "</think>" not in text
    elif test=="opening":
        assert text=="" and count==0
    elif test=="stop":
        assert text=="富士山の高さは" and 1<count<13
    elif test=="limit":
        assert count==1
    else:
        assert text=="富士山の高さは3,776メートルです。" and count==13
    if not thinking:
        record["text"]=text
    if stream:
        base=json.loads((root/(test+".json")).read_text(encoding="utf-8"))
        for key in ("sha256","reason","usage"):
            assert record[key]==base[key],(key,name)
    return record


if __name__=="__main__":
    url,root,name=sys.argv[1:]
    result=check(url,Path(root),name)
    (Path(root)/(name+".json")).write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")

"""Qwen4 conversation probes. Run under abba-qwen4-api.ps1 -Prefix."""
import os
import json
import sys
import time
import http.client
from pathlib import Path
from urllib.parse import urlparse

from check_qwen4_http import check


def probe(url, root, name):
    def user(text):
        return dict(role="user", content=text)

    def history(previous):
        prior = json.loads((root/(previous+".json")).read_text(encoding="utf-8"))
        return prior["messages"] + [prior["response"]["choices"][0]["message"]]

    if name in ("cut_prefill", "cut_decode_sse"):
        return check(url, root, name)
    short = user("富士山の高さを、日本語の一文だけで簡潔に答えてください。")
    messages = [short]
    limit = 64
    follow = user("その山は何県にありますか？日本語の一文だけで簡潔に答えてください。")
    if name=="second":
        messages=history("first")+[follow]
    elif name=="third":
        messages=history("second")+[user("その山と日本の四季の関係について日本語で詳しく説明してください。")]
        limit=128
    elif name=="edited":
        messages=history("third")+[follow]
        messages[-2]["content"]="日本で一番高い山です。"
    elif name=="long":
        messages=[user("資料番号："+"1"*1248+"\nこの番号は無視して、富士山の高さを日本語の一文だけで答えてください。")]
    elif name=="long_follow":
        messages=history("long")+[follow]
    elif name=="long_third":
        messages=history("long_follow")+[user("続けて、富士山を訪れる旅行者向けに日本語で四季の特色を説明してください。")]
        limit=128
    elif name=="partial":
        limit=4
    elif name=="partial_follow":
        messages=history("partial")+[follow]
    elif name=="stop":
        messages=[short]
    elif name=="stop_follow":
        messages=history("stop")+[follow]
    elif name not in ("first","repeat","after_prefill","after_decode"):
        raise ValueError(name)

    endpoint=urlparse(url)
    assert endpoint.hostname=="127.0.0.1"
    client=http.client.HTTPConnection(endpoint.hostname,endpoint.port,timeout=90)
    req=dict(model=os.getenv("QWEN_PROBE_MODEL","qwen4"),messages=messages,temperature=0,max_tokens=limit,
             chat_template_kwargs=dict(enable_thinking=False))
    if name=="stop":
        req["stop"]="3,776メートル"
    if os.getenv("QWEN_PROBE_STREAM")=="1":
        req.update(stream=True,stream_options=dict(include_usage=True))
    data=json.dumps(req).encode()
    start=time.perf_counter()
    client.request("POST","/v1/chat/completions",data,{"Content-Type":"application/json"})
    response=client.getresponse()
    if req.get("stream"):
        assert response.status==200, response.read()
        parts,finish=[],[]
        first=usage=timings=None
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload=line[5:].strip()
            if payload==b"[DONE]":
                break
            event=json.loads(payload)
            if "usage" in event:
                usage,timings=event["usage"],event["timings"]
            for item in event["choices"]:
                if item["finish_reason"]:
                    finish.append(item["finish_reason"])
                if text:=item["delta"].get("content"):
                    if first is None:
                        first=(time.perf_counter()-start)*1000
                    parts.append(text)
        else:
            raise AssertionError("missing DONE")
        ms=(time.perf_counter()-start)*1000
        assert first and usage and timings and len(finish)==1
        msg=dict(role="assistant",content="".join(parts))
        choice=dict(index=0,message=msg,finish_reason=finish[0])
        result=dict(model=event["model"],choices=[choice],usage=usage,timings=timings)
        return dict(messages=messages,response=result,http_ms=ms,ttft_ms=first)
    body=response.read()
    ms=(time.perf_counter()-start)*1000
    assert response.status==200,body
    r=json.loads(body)
    return dict(messages=messages,response=r,http_ms=ms)


if __name__=="__main__":
    url,folder,name=sys.argv[1:]
    path=Path(folder)
    result=probe(url,path,name)
    (path/(name+".json")).write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")

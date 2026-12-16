// Injected only into the browser test fixture. No model or GPU is required.
(async () => {
  const byId = id => document.getElementById(id);
  const click = id => byId(id).click();
  const check = (ok, what) => { if (!ok) throw new Error(what); };
  const wait = ms => new Promise(resolve => setTimeout(resolve,ms));
  const until = async condition => {
    for (let i=0; i<120; i++) {
      if (condition()) return;
      await wait(10);
    }
    throw new Error("timeout: " + condition);
  };
  await until(() => !byId("model").disabled);
  check(innerWidth === (location.search === "?mobile" ? 390 : 1280), "viewport " + innerWidth);
  check(document.title==="OmegaHIP" && document.querySelector(".identity").textContent.trim()==="OmegaHIP","brand");
  const picker = byId("model");
  check(picker.options.length===3 && !picker.value && picker.options[0].text==="OmegaHIP でモデルを選択してください","models");
  check(byId("submit").disabled,"no model");
  check(document.documentElement.scrollWidth <= innerWidth, "width");
  check(byId("submit").getBoundingClientRect().right <= innerWidth,"submit");
  if (location.hash==="#home") return;
  const load = async (path,options) => {
    const id=JSON.parse(options.body).model;
    check(path==="/api/models/load" && id===picker.value && options.method==="POST","load request");
    return Response.json({model:id,status:"ready"});
  };
  const choose = index => {
    picker.selectedIndex=index;
    picker.dispatchEvent(new Event("change"));
    check(!picker.disabled && byId("loadState").textContent.includes("読み込み中"),"loading");
  };
  window.fetch=async () => Response.json({error:{message:"failed"}},{status:503});
  choose(1);
  await until(()=>!byId('submit').classList.contains('running'));
  check(!picker.value && byId("loadState").textContent.includes("失敗"),"retry load");
  window.fetch=async (path,options)=>path==='/api/models/cancel' ? Response.json({status:'cancelled'}) : new Promise((_,reject)=>options.signal.addEventListener("abort",()=>reject(options.signal.reason)));
  choose(1);
  click("submit");
  await until(()=>!byId('submit').classList.contains('running'));
  check(!picker.value && byId("loadState").textContent.includes("停止"),"cancel load");
  window.fetch=load;
  choose(1);
  await until(()=>!byId('submit').classList.contains('running'));
  check(byId("loadState").textContent.includes("ロード完了"),"loaded");
  click("settings");
  check(byId("drawer").scrollWidth <= byId("drawer").clientWidth,"drawer width");
  if (location.hash==="#settings") return;
  check(byId("limit").value==="" && byId("limit").placeholder.includes("自動"),"automatic limit");
  for (const bad of ["0","-1","1.5"]) {
    byId("limit").value=bad;
    check(!byId("limit").checkValidity(),"invalid limit");
  }
  byId("limit").value="";
  byId("seed").value="9223372036854775807";
  byId("system").value="テスト";
  byId("stops").value="A\nB";
  byId("options").requestSubmit();
  click("think");
  let capture, req, push, mode = "chat";
  // --dump-dom advances virtual timers without guaranteeing animation frames.
  if (location.hash==="#test") {
    window.requestAnimationFrame = cb => setTimeout(() => cb(performance.now()),16);
    window.cancelAnimationFrame = clearTimeout;
  }
  const frames = [
    {choices:[{delta:{role:"assistant"}}]},
    ...["<thi","nk>これは思考です。</th","ink>","\n","## 計算の手順\n",
        "**合計**は次のように求められます。\n- 最初に値を確認します。\n- 次に `sum` を使います。\n",
        "```python\nprint(sum([1,2]))\n```\n<img src=x onerror=alert(1)>"
    ].map(content => ({choices:[{delta:{content}}]})),
    {choices:[{finish_reason:"stop",delta:{}}]},
    {choices:[],usage:{prompt_tokens:27,completion_tokens:35},timings:{cache_n:11,predicted_per_second:102.38}}
  ];
  window.fetch = async (path,options) => {
    if (path==="/api/models/load") return load(path,options);
    check(path==="/v1/chat/completions","endpoint");
    capture = options;
    req = JSON.parse(options.body);
    if (mode==="waiting") return new Promise((_,reject) => options.signal.addEventListener("abort",()=>reject(options.signal.reason)));
    if (mode==="400") return Response.json({error:{message:"context exceeded"}},{status:400});
    const stream = new ReadableStream({
      start(c) {
        const write = value => c.enqueue(new TextEncoder().encode(value));
        if (mode==="hang" || mode==="slow") {
          push = content => write("data: "+JSON.stringify({choices:[{delta:{content}}]})+"\n\n");
          push(mode==="hang" ? "途中" : "<think>進行中");
          options.signal.addEventListener("abort",() => c.error(options.signal.reason));
          return;
        }
        if (mode==="drop") {c.close();return;}
        const payload = mode==="missing" ? frames.slice(0,-1) : frames;
        for (const frame of payload) {
          const chunk = ": heartbeat\r\n\r\ndata: " + JSON.stringify(frame) + "\r\n\r\n";
          for (const b of new TextEncoder().encode(chunk)) c.enqueue(Uint8Array.of(b));
        }
        write("data: [DONE]\n\n");
        c.close();
      }
    });
    return new Response(stream,{headers:{"Content-Type":"text/event-stream; charset=utf-8"}});
  };
  function send(text) {
    byId("input").value=text;
    byId("input").dispatchEvent(new Event("input"));
    click("submit");
  }
  const idle = () => until(() => !byId("submit").classList.contains("running"));
  send("Python で合計を求める方法を教えてください。");
  await idle();
  check(req.temperature===0.7 && req.top_p===0.9 && !("max_tokens" in req) && req.stream_options.include_usage,"defaults");
  check(req.chat_template_kwargs.enable_thinking && capture.body.includes("9223372036854775807"),"settings");
  check(req.stop.join()==="A,B" && req.messages[0].role==="system","messages");
  check(document.querySelector("details div").textContent==="これは思考です。","think");
  check(!document.querySelector("details").open && !document.querySelector(".answer").textContent.includes("思考"),"separation");
  check(document.querySelector("pre code").textContent==="print(sum([1,2]))","code");
  check(document.querySelector(".answer strong") && document.querySelectorAll(".answer li").length===2,"markdown");
  check(!document.querySelector("img"),"injection");
  const stats=document.querySelector(".metrics").textContent;
  check(["102.4 tok/s","再利用 11","TTFT","E2E","生成 35","入力 27"].every(x=>stats.includes(x)),stats);
  if (location.hash==="#chat") return;
  let copied;
  Object.defineProperty(navigator,"clipboard",{value:{writeText:async text => {copied=text;}}});
  document.querySelector(".codebar button").click();
  check(copied==="print(sum([1,2]))","copy");
  click("settings");byId("limit").value="777";click("greedy");byId("options").requestSubmit();
  choose(2);
  await until(()=>!byId('submit').classList.contains('running'));
  check(byId("think").getAttribute("aria-pressed")==="false","thinking per model");
  send("<img src=x onerror=alert(1)>");
  check(byId("history").textContent.includes("応答を待っています"),"already loaded");
  await idle();
  check(!document.querySelector("img") && req.messages[2].reasoning_content==="これは思考です。","history");
  check(req.max_tokens===777,"explicit limit");
  check(req.temperature===0 && req.model.includes("27B"),"greedy and model");
  document.querySelector(".user-actions button").click();
  byId("revision").value="変更後";
  byId("editForm").requestSubmit();
  await idle();
  check(req.messages.at(-1).content==="変更後" && req.messages.length===4,"edit");
  document.querySelector('[aria-label="回答を編集"]').click();
  byId("revision").value="回答を編集済み";
  byId("editForm").requestSubmit();
  check(document.querySelectorAll(".answer")[1].textContent==="回答を編集済み","answer edit");
  mode="waiting";send("待機停止");
  click("submit");await idle();
  check(capture.signal.aborted,"abort before headers");
  mode="hang";send("停止試験");
  await until(() => byId("history").innerText.includes("途中"));
  click("submit");await idle();
  check(capture.signal.aborted && byId("history").textContent.includes("停止しました"),"abort");
  mode="400";document.querySelector('[aria-label="再生成"]').click();await idle();
  check(byId("history").textContent.includes("400") && req.messages.length===6,"retry");
  mode="drop";send("切断");await idle();
  check(byId("history").textContent.includes("途中で切れました"),"disconnect");
  mode="missing";send("再接続");await idle();
  check(req.messages.length===6 && document.querySelector(".turn:last-child .metrics").textContent.includes("TTFT"),"fallback");
  click("newChat");
  check(!byId("welcome").hidden && !byId("history").childElementCount,"reset");
  mode="slow";send("長文");
  await until(() => document.querySelector("details[open] summary.busy"));
  const area=byId("scroll");
  push("</think>\n"+"日本語の本文\n".repeat(150));
  await until(() => area.scrollTop>100);
  check(area.scrollHeight-area.clientHeight-area.scrollTop<2,"autoscroll");
  area.scrollTop=0;
  area.dispatchEvent(new Event("scroll"));
  push("追記");
  await until(() => document.querySelector(".answer").textContent.includes("追記"));
  check(area.scrollTop===0 && !byId("latest").hidden,"manual scroll");
  click("latest");
  check(area.scrollTop>100 && byId("latest").hidden,"latest");
  click("newChat");
  check(capture.signal.aborted && !byId("history").childElementCount,"reset during stream");
  window.parent.document.body.dataset.result="passed";
})().catch(error => {
  window.parent.document.body.append(String(error.stack || error));
  window.parent.document.body.dataset.result="failed";
});

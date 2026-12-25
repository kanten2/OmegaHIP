// Node + Playwright + Chrome. Serve the embedded UI with empty test GGUFs.
// Only GET requests reach the router. No model is loaded.
const { chromium } = require("playwright");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");

async function test(url) {
  const browser = await chromium.launch({channel:"chrome",args:["--disable-gpu"]});
  try {
    const context=await browser.newContext({locale:"en-US"});
    let live={state:"idle",model:""}, posts=0;
    await context.route("**/api/**",async route=>{
      const path=new URL(route.request().url()).pathname;
      if(path==="/api/status")return route.fulfill({json:live});
      posts++;
      if(path==="/api/models/load"){
        live={state:"ready",model:"Qwen4",context:4096,dflash2:false};
        return route.fulfill({json:{model:live.model,status:"ready"}});
      }
      if(path==="/api/models/unload"){
        live={state:"idle",model:""};
        return route.fulfill({json:{status:"unloaded"}});
      }
      return route.abort();
    });
    const a=await context.newPage(),b=await context.newPage();
    await b.setViewportSize({width:390,height:800});
    await Promise.all([a.goto(url),b.goto(url)]);
    await a.selectOption("#model","Qwen4");
    await b.waitForFunction(()=>document.querySelector("#model").value==="Qwen4");
    await b.click("#settings");
    b.on("dialog",dialog=>dialog.accept());
    await b.click("#unload");
    await a.waitForFunction(()=>document.querySelector("#model").value==="");
    for (const state of ["starting","loading","idle","error","ready","idle"]) {
      live={state,model:state==="idle"?"":"Qwen4"};
      await Promise.all([a,b].map(page=>page.waitForFunction(state=>
        document.querySelector("#runtimeState").dataset.state===state &&
        document.querySelector("#model").value===(["idle","error"].includes(state)?"":"Qwen4"),state)));
    }
    assert.equal(posts,2);
    await context.route("**/v1/models",async route=>{
      const response=await route.fetch(), json=await response.json();
      json.catalog.gpu={gfx:"gfx1100",verified_xtx:true};
      json.catalog.models=json.data=["Qwen4","IQ4","Muse","Other"].map(id=>({
        id,fitness:{status:"recommended",architecture:id==="Muse"?"muse-glimmer":id==="Other"?"qwen35":"qwen4exp"}
      }));
      await route.fulfill({response,json});
    });
    const modes=[];
    await context.route("**/api/models/load",async route=>{
      const {model,prefill_mode}=route.request().postDataJSON();
      modes.push([model,prefill_mode]);
      live={state:"ready",model,prefill_mode:prefill_mode||"standard"};
      await route.fulfill({json:{...live,status:"ready"}});
    });
    await context.route("**/api/system/bench",route=>route.fulfill({
      json:{prefill_mode:live.prefill_mode,markdown:"| prefill_mode | "+live.prefill_mode+" |"}
    }));
    await Promise.all([a.reload(),b.reload()]);
    const select=async id=>{
      await a.selectOption("#model",id);
      await a.waitForSelector("#loadState.ready");
    };
    async function applyMode(mode) {
      await a.click("#prefillMode");
      await a.waitForSelector("#loadState.ready");
      assert.equal(await a.getAttribute("#prefillMode","aria-pressed"),String(mode==="fast"));
      await a.mouse.move(0,0);
      await a.waitForFunction(expected =>
        getComputedStyle(document.querySelector("#prefillMode")).backgroundColor === expected,
        mode==="fast" ? "rgb(85, 227, 172)" : "rgb(36, 37, 44)", {timeout:3000});
    }
    await select("Qwen4");
    assert.equal(await a.textContent("#modeValue"),"Standard");
    await a.fill("#input","keep this draft");
    await a.click("#think");
    await applyMode("fast");
    assert.equal(await a.inputValue("#input"),"keep this draft");
    assert.equal(await a.getAttribute("#think","aria-pressed"),"true");
    assert.equal(await a.textContent("#modeValue"),"Fast");
    await b.waitForSelector("#fastBadge");
    assert.equal(await a.textContent("#fastBadge"),"Fast prefill");
    await a.click("#settings");
    await a.click("#openDiagnostics");
    await a.click("#bench");
    await a.waitForSelector("#benchReport");
    assert.match(await a.textContent("#benchReport"),/Prompt processing · Fast/);
    await a.keyboard.press("Escape");
    await a.keyboard.press("Escape");
    // A saved preference must never light the badge when a worker falls back.
    live.prefill_mode="standard";
    await a.waitForSelector("#fastBadge",{state:"hidden"});
    await select("IQ4");
    assert.equal(await a.isVisible("#fastBadge"),false);
    await select("Muse");
    await a.selectOption("#language","ja");
    assert.equal(await a.textContent("#modeValue"),"標準");
    for(const width of [320,390,461,741,1280]){
      await a.setViewportSize({width,height:800});
      assert.ok(await a.evaluate(()=>{
        const [think,mode,send]=["think","prefillMode","submit"].map(id=>document.getElementById(id).getBoundingClientRect());
        return think.right<=mode.left && mode.right<=send.left && send.right<=innerWidth &&
          Math.abs(think.y-mode.y)<2 && !!document.querySelector("#think + #prefillMode");
      }),"button layout at "+width);
    }
    await applyMode("fast");
    assert.equal(await a.textContent("#modeValue"),"高速");
    await a.reload();
    await select("Other");
    assert.equal(await a.isVisible("#prefillMode"),false);
    await select("Muse");
    await select("Qwen4");
    await applyMode("standard");
    await b.waitForSelector("#fastBadge",{state:"hidden"});
    await a.click("#settings");
    await a.click("#openDiagnostics");
    await a.waitForSelector("#bench:enabled");
    await a.click("#bench");
    await a.waitForFunction(()=>document.querySelector("#benchReport").textContent.includes("入力処理 · 標準"));
    assert.deepEqual(modes,[["Qwen4",undefined],["Qwen4","fast"],["IQ4",undefined],
      ["Muse",undefined],["Muse","fast"],["Other",undefined],["Muse","fast"],
      ["Qwen4","fast"],["Qwen4","standard"]]);
    console.log("Per-model prefill, badges and benchmark OK");
    await context.close();
    console.log("Two tabs: load/unload without duplicate requests OK");
    for (const [locale,width] of [["ja-JP",1280],["en-US",390],["fr-FR",320],["en-GB",1280]]) {
      const ja = locale.startsWith("ja");
      const page = await browser.newPage({locale,viewport:{width,height:800}});
      page.setDefaultTimeout(6000);
      const errors = [];
      page.on("pageerror", e => errors.push(e.message));
      if (width===320) await page.addInitScript(() => {
        Object.defineProperty(window,"localStorage",{get(){ throw new Error("blocked"); }});
      });
      let loads=0, request, releaseLoad, releaseChat;
      const actions=[];
      const loading=new Promise(resolve => releaseLoad=resolve);
      const streaming=new Promise(resolve => releaseChat=resolve);
      await page.route("**/*", async route => {
        const req=route.request();
        // The zero-byte fixture cannot supply a valid GGUF header. Pair the
        // simulated successful load below with a matching capacity assessment.
        if(req.url()===url+"v1/models"){
          const response=await route.fetch();
          const json=await response.json();
          assert.equal(json.catalog.models[0].fitness.status,"unknown");
          json.catalog.models[0].fitness=json.data[0].fitness={status:"recommended",architecture:"qwen4exp"};
          for(const [id,status,paired,ram_warning] of [
            ["Base","recommended"],["Muse","recommended",true],["Small","fits_reduced"],
            ["Large","insufficient_vram"],["RAM","recommended",false,true]
          ]){
            const fitness={status,ram_warning};
            json.catalog.models.push({id,paired,fitness});
            json.data.push({id,fitness});
          }
          return route.fulfill({response,json});
        }
        if (req.method()==="GET") return route.continue();
        if (req.url()===url+"api/models/load") {
          loads++;
          if (loads===2) return route.fulfill({status:503,json:{error:{message:"offline"}}});
          await loading;
          return route.fulfill({json:{status:"ready",model:req.postDataJSON().model}});
        }
        if (req.url()===url+"v1/chat/completions") {
          request=req.postDataJSON();
          await streaming;
          const frame={choices:[{delta:{content:"送信"},finish_reason:"stop"}],usage:{completion_tokens:1}};
          return route.fulfill({contentType:"text/event-stream",body:"data: "+JSON.stringify(frame)+"\n\ndata: [DONE]\n\n"});
        }
        if (["api/models/unload","api/system/shutdown"].some(p=>req.url()===url+p)) {
          actions.push(req.url().slice(url.length));
          return route.fulfill({json:{status:"ok"}});
        }
        return route.abort();
      });
      const lang=()=>page.getAttribute("html","lang");
      const toggle=async()=>page.selectOption("#language",await lang()==="ja"?"en":"ja");
      const ready=()=>page.waitForSelector("#model:enabled");
      await page.goto(url);
      await ready();
      const initial=locale==="fr-FR"?"fr":ja?"ja":"en";
      assert.equal(await lang(),initial);
      assert.equal(await page.locator("#language option").count(),10);
      if (initial!=="en") await page.selectOption("#language","en");
      const labels=()=>page.locator("#model option:not(:disabled)").allTextContents();
      assert.deepEqual(await labels(),["Qwen4 · Built-in MTP supported","Base","Muse · DFlash 2 paired",
        "Small · Reduced","Large · Insufficient VRAM","RAM · RAM warning"]);
      await page.click("#help");
      assert.equal(await page.innerText("#getDll"),"Get verified DLLs");
      assert(await page.evaluate(()=>document.querySelector("#diagnostics").scrollWidth<=document.querySelector("#diagnostics").clientWidth));
      await page.click("#closeDiagnostics");
      assert.equal(await page.textContent("#welcome h1"),"How can I help?");
      assert.equal(await page.textContent("#model option:first-child"),"Select a model in OmegaHIP");
      const untranslated=await page.evaluate(()=>Array.from(document.body.querySelectorAll("*"))
        .filter(e=>!e.closest("#language"))
        .flatMap(e=>[...Array.from(e.childNodes).filter(n=>n.nodeType===3).map(n=>n.data),
          e.title,e.placeholder,e.dataset.prompt,e.getAttribute("aria-label")])
        .filter(s=>typeof s==="string" && /[ぁ-龥]/.test(s)));
      assert.deepEqual(untranslated,[]);
      await page.click("[data-prompt]");
      assert.match(await page.inputValue("#input"),/revise/);
      await page.click("#settings");
      assert.equal(await page.textContent("#settingsTitle"),"Generation settings");
      assert.equal(await page.evaluate(()=>document.querySelector("dialog").scrollWidth<=document.querySelector("dialog").clientWidth),true);
      await page.fill("#system","Keep my prompt");
      await page.fill("#limit","17");
      await page.click("#options .primary");
      await page.selectOption("#model","Qwen4");
      await toggle();
      assert.deepEqual(await labels(),["Qwen4 · 内蔵 MTP 対応","Base","Muse · DFlash 2 認識済み",
        "Small · 省メモリ","Large · VRAM 不足","RAM · RAM 注意"]);
      assert.match(await page.textContent("#loadState"),/読み込み中/);
      releaseLoad();
      await page.waitForSelector("#loadState.ready");
      assert.equal(await page.textContent("#loadState"),"GPU へのロード完了");
      await page.click("#think");
      await page.fill("#input","新規チャット");
      await page.click("#submit");
      await toggle();
      assert.equal(await page.getAttribute("#submit","title"),"Stop generation");
      releaseChat();
      await page.waitForSelector(".metrics span");
      assert.equal(await page.textContent("#loadState"),"GPU load complete");
      assert.deepEqual(request.messages,[{role:"system",content:"Keep my prompt"},{role:"user",content:"新規チャット"}]);
      assert.equal(request.max_tokens,17);
      assert.equal(request.chat_template_kwargs.enable_thinking,true);
      await page.fill("#input","draft");
      await toggle();
      assert.equal(await page.inputValue("#input"),"draft");
      assert.equal(await page.inputValue("#model"),"Qwen4");
      assert.equal(await page.getAttribute("#think","aria-pressed"),"true");
      assert.equal(await page.textContent(".answer"),"送信");
      assert.match(await page.textContent(".metrics"),/生成 1/);
      await toggle();
      assert.equal(await page.textContent(".answer"),"送信");
      assert.equal(await page.textContent(".user"),"新規チャット");
      assert.match(await page.textContent(".metrics"),/Output 1/);
      assert.equal(loads,1);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
      await page.selectOption("#model","Qwen4");
      await page.waitForSelector("#loadState.error");
      assert.match(await page.textContent("#loadState"),/Load failed.*offline/);
      if (!ja) await toggle();
      await page.reload();
      await ready();
      assert.equal(await lang(),width===320?initial:ja?"en":"ja");
      assert.deepEqual(errors,[]);
      page.on("dialog",dialog=>dialog.accept());
      for (const button of ["unload","shutdown"]) {
        await page.click("#settings");
        await page.click("#"+button);
        await page.waitForSelector("#loadState.note");
      }
      await page.waitForSelector("#model:disabled");
      assert.deepEqual(actions,["api/models/unload","api/system/shutdown"]);
      console.log(locale,width,"OK");
      await page.close();
    }
  } finally { await browser.close(); }
}

async function main() {
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"omega-ui-"));
  fs.writeFileSync(path.join(dir,"Qwen4.gguf"),"");
  const router=spawn(process.argv[2],["router","--models-dir",dir,"--listen","127.0.0.1:0"],{windowsHide:true});
  try {
    for await (const line of require("node:readline").createInterface({input:router.stderr})) {
      if (line.startsWith("Web UI: ")) return await test(line.slice(8).trim());
    }
    throw Error("No Web UI URL");
  } finally {
    if (router.exitCode===null && router.kill()) await once(router,"exit");
    fs.unlinkSync(path.join(dir,"Qwen4.gguf"));
    fs.rmdirSync(dir);
  }
}
main().catch(e=>{console.error(e);process.exitCode=1;});

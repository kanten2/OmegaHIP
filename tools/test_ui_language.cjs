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
      const toggle=()=>page.click("#language");
      const ready=()=>page.waitForSelector("#model:enabled");
      await page.goto(url);
      await ready();
      assert.equal(await lang(),ja?"ja":"en");
      if (ja) await toggle();
      assert.equal(await page.textContent("#welcome h1"),"How can I help?");
      assert.equal(await page.textContent("#model option:first-child"),"Select a model in OmegaHIP");
      const untranslated=await page.evaluate(()=>Array.from(document.body.querySelectorAll("*"))
        .filter(e=>e.id!=="language")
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
      assert.equal(await lang(),width===320 || ja?"en":"ja");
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

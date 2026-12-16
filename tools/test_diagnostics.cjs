// Drive only from test-diagnostics.ps1 which owns the GPU mutex and grants each step.
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const {spawn,execFile}=require("node:child_process");
const {promisify}=require("node:util");
const {once}=require("node:events");
const fs=require("node:fs");
const path=require("node:path");
const readline=require("node:readline");
const [exe,models,runtime,output,mode]=process.argv.slice(2);
const grants=readline.createInterface({input:process.stdin})[Symbol.asyncIterator]();
const portable=process.env.OMEGA_TEST_PORTABLE==="1";
const runtimeArgs=portable?[]:["--runtime-bin",runtime];
const env={...process.env};
if(portable){
  for(const key of Object.keys(env)) if(/^(hip_path|rocm_path|path|programfiles)$/i.test(key)) delete env[key];
  env.ProgramFiles=require("node:path").dirname(exe);
  env.PATH=require("node:path").join(env.SystemRoot,"System32");
}
async function gate(step) {
  console.log(step);
  const {value}=await grants.next();
  assert.equal(value,"go");
}
const save=(file,text)=>fs.writeFileSync(path.join(output,file),text);
function safe(text) {
  assert(!/[a-z]:[\\/]|\\\\|\/(?:home|users)\//i.test(text),"path in report");
  for (const key of ["USERNAME","COMPUTERNAME"]) {
    const name=process.env[key];
    if(name && name.length>2) assert(!text.toLowerCase().includes(name.toLowerCase()),"identity in report");
  }
}
async function cli(args) {
  const {stdout,stderr}=await promisify(execFile)(exe,args,{env,windowsHide:true,timeout:300000});
  safe(stdout); safe(stderr);
  return stdout;
}
async function run() {
  let browser,router;
  const times=[];
  try{
    if(mode==="on"){
      await gate("CLI-doctor");
      const text=await cli(["doctor","--models-dir",models,...runtimeArgs,"--report"]);
      assert.match(text,/gfx1100/);
      save("doctor.md",text);
    }
    await gate("router");
    router=spawn(exe,["router","--models-dir",models,...runtimeArgs,"--listen","127.0.0.1:0"],{env,windowsHide:true});
    const lines=readline.createInterface({input:router.stderr});
    let url;
    lines.on("line",line=>{
      if(line.startsWith("Web UI: ") && !url)url=line.slice(8).trim();
      if(line.startsWith("{") && line.includes('"model_ready"')){
        times.push(JSON.parse(line));save("times.json",JSON.stringify(times,null,2));
      }
    });
    for(let i=0;i<150&&!url;i++)await new Promise(r=>setTimeout(r,100));
    assert(url);
    browser=await chromium.launch({channel:"chrome",args:["--disable-gpu"]});
    const context=await browser.newContext({locale:"ja-JP",permissions:["clipboard-read","clipboard-write"]});
    const page=await context.newPage();
    page.setDefaultTimeout(45000);
    page.on("pageerror",e=>console.error(e.message));
    await page.goto(url);
    await page.waitForSelector("#model:enabled");
    const other=await page.context().newPage();
    await other.setViewportSize({width:390,height:844});
    await other.goto(url);
    await other.click("#language");
    assert.equal(await other.getAttribute("html","lang"),"en");
    const ids=await page.locator("#model option").allTextContents();
    const ink=ids.find(s=>s.startsWith("Inkling-2-Mini")),qwen=ids.find(s=>s.startsWith("Qwen3.8"));
    assert(ink&&qwen);
    const open=async()=>{await page.click("#settings");await page.click("#openDiagnostics")};
    const copy=async(kind)=>{
      await page.click("#copy"+kind);
      await page.waitForFunction(k=>document.querySelector("#"+k+"Report").textContent.length>0,kind.toLowerCase());
      const contents=await page.locator("#"+kind.toLowerCase()+"Report").textContent();
      await page.waitForFunction(async text=>await navigator.clipboard.readText()===text,contents,{timeout:5000});
      safe(contents); save("ui-"+kind+".md",contents);
    };
    if(mode==="on"){
      await open();
      await gate("UI-setup-preview");
      const preview=page.waitForResponse(r=>r.url().endsWith("/system/setup"));
      await page.click("#detectHip");
      assert.equal((await preview).status(),200);
      await page.waitForSelector("#bench:enabled");
      await page.click("#bench");
      assert.match(await page.innerText("#diagnosticStatus"),/選択/);
      await gate("UI-doctor");
      const result=page.waitForResponse(r=>r.url().endsWith("/system/doctor"));
      await page.click("#doctor");
      const data=await (await result).json();
      safe(JSON.stringify(data));save("doctor.json",JSON.stringify(data,null,2));
      assert(Object.values(data.matrix).every(v=>v.ready));
      assert.equal(data.low_vram,false);
      await copy("Doctor");
      await page.click("#closeDiagnostics");
    }
    for(const id of [ink,qwen,ink,qwen,ink]){
      await gate("load-"+id);
      const loaded=page.waitForResponse(r=>r.url().endsWith("/models/load"),{timeout:245000});
      await page.selectOption("#model",id);
      const response=await loaded;
      if(!response.ok())throw Error("load failed: "+(await response.text()).slice(0,400));
      await page.waitForSelector("#loadState.ready");
      await other.waitForFunction(id=>document.querySelector("#model").value===id &&
        document.querySelector("#runtimeState").dataset.state==="ready",id);
      const t=times.at(-1);
      assert.equal(t.model,id);
      for(const name of ["hip_init_ms","gguf_open_ms","weight_transfer_ms","draft_load_ms","startup_total_ms"])assert(Number.isFinite(t.startup[name]));
      assert.equal(t.startup.dflash2,mode==="on");
      if(mode==="off")assert.equal(t.startup.draft_load_ms,0);
    }
    if(mode==="on"){
      await gate("UI-generation");
      await page.click("#settings");
      await page.fill("#limit","24");
      await page.click("#options .primary");
      await page.fill("#input","Count from 1 to 50.");
      await page.click("#submit");
      await page.waitForSelector(".metrics span");
      await other.waitForFunction(()=>/Decode [0-9]/.test(document.querySelector("#rates").textContent));
      const bar=await other.innerText("#runtimeBar");
      for(const pattern of [/7900 XTX/,/VRAM [1-9]/,/RAM [1-9]/,/DFlash 2 on/,/Prefill [0-9]/,/TTFT [0-9]/,/Context [1-9]/])assert.match(bar,pattern);
      save("bar.txt",bar);
      await gate("CLI-bench");
      const md=await cli(["bench","--url",url,"--model",ink,"--tokens","64","--markdown"]);
      assert.match(md,/decode_tok_s/); save("bench.md",md);
      await open();
      await gate("UI-bench");
      const result=page.waitForResponse(r=>r.url().endsWith("/system/bench"));
      await page.click("#bench");
      const data=await (await result).json();
      safe(JSON.stringify(data));save("bench.json",JSON.stringify(data,null,2));
      assert(data.decode_tok_s>0 && data.ttft_ms>0 && data.e2e_seconds>0);
      assert(data.prefill_tokens>0 && data.prefill_tok_s>0 && data.cache_n===0);
      await copy("Bench");
      await gate("UI-cancel");
      await page.bringToFront();
      const cancelled=page.waitForResponse(r=>r.url().endsWith("/system/bench"));
      await page.click("#bench");
      // A short warm worker can finish before Playwright's two animation-frame
      // stability check, particularly with a second tab on top.
      await page.locator("#cancelBench").evaluate(button=>{
        if(!button.getClientRects().length || button.disabled)throw Error("Cancel not available");
        button.click();
      });
      assert.equal((await cancelled).status(),409);
      await page.getByText("ベンチマークを中断しました。",{exact:true}).waitFor();
    }
    const external=mode==="on" && process.env.OMEGA_VERIFY_EXTERNAL==="1";
    if(external){
      await gate("External-client-switch");
      const reply=await fetch(url+"v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({model:qwen,messages:[{role:"user",content:"List integers from one to ten."}],
          temperature:0,max_tokens:20,chat_template_kwargs:{enable_thinking:false}})});
      assert.equal(reply.status,200);
      const body=await reply.json();
      assert.equal(body.model,qwen);
      assert(body.choices[0].message.content.trim());
      for(const tab of [page,other]){
        await tab.waitForFunction(id=>document.querySelector("#model").value===id &&
          document.querySelector("#runtimeState").dataset.state==="ready" &&
          /Decode [0-9]/.test(document.querySelector("#rates").textContent),qwen);
      }
      save("external.txt",await other.innerText("#runtimeBar"));
    }
    await gate("UI-unload");
    await other.bringToFront();
    other.on("dialog",dialog=>dialog.accept());
    await other.click("#settings");
    await other.click("#unload");
    await page.waitForFunction(()=>document.querySelector("#model").value==="" &&
      document.querySelector("#runtimeState").dataset.state==="idle");
    await gate("shutdown");
    const exited=once(router,"exit");
    assert((await fetch(url+"api/system/shutdown",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"})).ok);
    assert.equal((await exited)[0],0);
    await other.waitForSelector('#runtimeState[data-state="offline"]');
    assert.equal(times.length,external?6:5);
    save("passed.json",JSON.stringify({mode,port:new URL(url).port,steps:times.length,uiBench:mode==="on"}));
  }finally{
    if(router && router.exitCode===null)router.kill();
    if(browser)await browser.close();
    process.stdin.destroy();
  }
}
run().catch(e=>{console.error(e);process.exitCode=1});

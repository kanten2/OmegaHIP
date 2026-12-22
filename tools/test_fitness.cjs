// Run under the GPU guard. Optional fourth argument points to the four reference GGUFs.
const {chromium}=require("playwright"), assert=require("node:assert/strict");
const fs=require("node:fs"),os=require("node:os"),path=require("node:path");
const {spawn}=require("node:child_process"),{once}=require("node:events");
const [exe,runtime,models,tier="24"]=process.argv.slice(2);
async function test(){
  const dir=models||fs.mkdtempSync(path.join(os.tmpdir(),"omega-fit-"));
  const env={...process.env};
  const expected=env.OMEGA_TEST_SMALL_GGUF?env.OMEGA_VRAM_LIMIT_GIB:tier;
  if(tier!=="24")Object.assign(env,{OMEGA_VRAM_LIMIT_GIB:tier,OMEGA_RAM_LIMIT_GIB:"32"});
  const args=["--models-dir",dir,"--runtime-bin",runtime];
  const proc=spawn(exe,["router",...args,"--listen","127.0.0.1:0"],{env,windowsHide:true});
  let browser;
  try{
    let url;
    for await(const line of require("node:readline").createInterface({input:proc.stderr})){
      if(line.startsWith("Web UI: ")){url=line.slice(8).trim();break}
    }
    assert(url);
    const post=(p,b={})=>fetch(url+"api/"+p,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(b)});
    browser=await chromium.launch({channel:"chrome",args:["--disable-gpu"]});
    const context=await browser.newContext({locale:"en-US",permissions:["clipboard-read","clipboard-write"]});
    const a=await context.newPage(),b=await context.newPage();
    const errors=[];
    for(const page of [a,b]){
      page.on("pageerror",e=>errors.push(e.message));
      await page.goto(url);
      await page.waitForSelector("#scanModels:visible");
    }
    const cat=async()=> (await (await fetch(url+"api/status")).json()).catalog;
    const data=await cat();
    assert.equal(data.gpu.tier,expected==="24"?"24+":expected);
    if(!models && env.OMEGA_TEST_SMALL_GGUF){
      await a.waitForSelector("#liteCard:visible");
      assert.equal(data.models.length,0);
      assert.match(await a.innerText("#fitAdvice"),/simulated/);
      assert.equal(await a.getAttribute("#liteCard a","href"),"https://huggingface.co/unsloth/Qwen3.5-9B-GGUF");
      await a.setViewportSize({width:375,height:760});
      await a.click("#language");
      assert.match(await a.innerText("#fitAdvice"),/未検証/);
      await a.click("#liteCard button");
      assert.match(await a.evaluate(()=>navigator.clipboard.readText()),/^hf download unsloth\/Qwen3\.5-9B-GGUF Qwen3\.5-9B-Q4_K_M\.gguf --revision [a-f0-9]{40} --local-dir models$/);
      fs.linkSync(env.OMEGA_TEST_SMALL_GGUF,path.join(dir,"Qwen3.5-9B-Q4_K_M.gguf"));
      await a.click("#scanAgain");
      for(const page of [a,b])await page.waitForFunction(()=>document.querySelector("#model").options.length===2 && document.querySelector("#onboarding").hidden);
      for(const page of [a,b]){
        assert.match(await page.textContent("#model"),/Qwen3\.5-9B/);
        assert.doesNotMatch(await page.textContent("#model"),/推奨|Recommended/);
      }
      assert.equal((await cat()).models[0].fitness.variant,"Qwen3.5-9B");
    }else if(!models){
      await a.waitForSelector("#onboarding:visible");
      assert.equal(data.models.length,0);
      assert.equal(await a.locator("#sources a").count(),6);
      await a.setViewportSize({width:375,height:760});
      await a.click("#language");
      assert.match(await a.innerText("#onboarding"),/モデル/);
      assert(await a.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      await a.locator("#sources button").first().click();
      assert.match(await a.evaluate(()=>navigator.clipboard.readText()),/^hf download unsloth\/Qwen4.*--local-dir models$/);
      const put=name=>fs.writeFileSync(path.join(dir,name+".gguf"),"");
      put("Qwen4-00002-of-00002");
      await a.click("#scanAgain");
      await b.waitForFunction(()=>document.querySelector("#missingFiles").textContent.includes("00001-of-00002.gguf"));
      put("Qwen4-00001-of-00002");put("Qwen3.8-27B-X");put("Qwen3.8-27B-DFlash2");
      await a.click("#scanModels");
      for(const page of [a,b])await page.waitForFunction(()=>document.querySelector("#model").options.length===3 && document.querySelector("#missingFiles").hidden);
      assert((await cat()).models.some(m=>m.paired));
    }else{
      assert.equal(data.models.length,4);
      if(tier==="24"){
        assert(data.models.every(r=>r.fitness.status==="recommended"));
        assert(await a.isHidden("#onboarding"));
        assert.doesNotMatch(await a.textContent("#model"),/Recommended/);
        assert.match(await a.textContent("#model"),/Built-in MTP supported/);
      }else{
        await a.waitForSelector("#onboarding:visible");
        assert.equal(await a.locator("#sources button").count(),0);
        assert(await a.isVisible("#liteCard button"));
        assert.equal(data.system.ram_bytes,32*2**30);
        for(const row of data.models){
          assert(row.fitness.ram_warning);
          assert.equal(row.fitness.status,"insufficient_vram");
          await a.selectOption("#model",row.id);
          assert.match(await a.innerText("#fitNote"),/Insufficient VRAM.*RAM warning/);
          const r=await post("models/load",{model:row.id});
          assert(!r.ok && (await r.text()).includes("insufficient_vram"));
          assert.equal((await (await fetch(url+"api/status")).json()).state,"idle");
        }
      }
    }
    assert.deepEqual(errors,[]);
    const done=once(proc,"exit");
    assert((await post("system/shutdown")).ok);
    assert.equal((await done)[0],0);
    console.log(JSON.stringify(data));
  }finally{
    if(browser)await browser.close();
    if(proc.exitCode===null)proc.kill();
    if(!models)fs.rmSync(dir,{recursive:true,force:true});
  }
}
test().catch(e=>{console.error(e);process.exitCode=1});

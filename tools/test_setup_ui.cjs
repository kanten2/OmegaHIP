// Explicit online smoke test: downloads the pinned asset to a fresh portable copy.
// Pass the packaged binary. Use --amd for official HIP download, otherwise provide a trusted HIP_PATH.
const {chromium}=require("playwright");
const {spawn}=require("node:child_process");
const {once}=require("node:events");
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
async function run(){
  const root=fs.mkdtempSync(path.resolve("target/setup-ui-"));
  const exe=path.join(root,"omega-hip.exe");
  fs.copyFileSync(process.argv[2],exe);
  fs.writeFileSync(path.join(root,"Qwen4.gguf"),"");
  const amd=process.argv.includes("--amd");
  const env={...process.env};
  if(amd){
    for(const key of Object.keys(env)) if(/^(hip_path|rocm_path|path|programfiles)$/i.test(key)) delete env[key];
    env.ProgramFiles=root;
    env.PATH=path.join(env.SystemRoot,"System32");
  }
  const child=spawn(exe,["router","--models-dir",root,"--listen","127.0.0.1:0"],{windowsHide:true,env});
  let browser;
  try{
    let url;
    for await(const line of require("node:readline").createInterface({input:child.stderr})){
      if(line.startsWith("Web UI: ")){url=line.slice(8).trim();break}
    }
    assert(url);
    browser=await chromium.launch({channel:"chrome",args:["--disable-gpu"]});
    const page=await browser.newPage({locale:"en-US"});
    const stages=new Set();
    page.on("response",async r=>{
      if(r.url().endsWith("/setup/progress")) stages.add((await r.json()).stage);
    });
    await page.goto(url);
    await page.click("#help");
    const bin=path.join(root,"runtime","bin");
    const ready=()=>page.waitForSelector("#getDll:enabled",{timeout:270000});
    const hip=amd?"downloadHip":"copyHip";
    let prompt;
    page.once("dialog",d=>{prompt=d.message();return d.dismiss()});
    await page.click("#"+hip);
    await ready();
    assert(!fs.existsSync(bin));
    if(amd)for(const key of ["https://stable.repo.amd.com/","759 MB","amdhip64_7.dll","amd_comgr.dll","rocm_kpack.dll"])assert(prompt.includes(key),prompt);
    for(const id of [hip,"getDll"]){
      page.once("dialog",d=>d.accept());
      await page.click("#"+id);
      await ready();
      assert.match(await page.innerText("#setupState"),/Files ready/);
    }
    if(amd){
      console.log([...stages]);
      assert(stages.has("download") && stages.has("verify") && stages.has("extract"));
    }
    assert.equal(fs.readdirSync(bin).length,9);
    const stopped=once(child,"exit");
    assert((await fetch(url+"api/system/shutdown",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"})).ok);
    assert.equal((await stopped)[0],0);
    console.log("Preview, decline, confirmed HIP and managed setup OK");
  }finally{
    if(child.exitCode===null)child.kill();
    if(browser)await browser.close();
  }
}
run().catch(e=>{console.error(e);process.exitCode=1});

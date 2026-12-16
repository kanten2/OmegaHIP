// Explicit online smoke test: downloads the pinned asset to a fresh portable copy.
// Pass the packaged binary. HIP_PATH must point to an existing trusted local HIP SDK.
const {chromium}=require("playwright");
const {spawn}=require("node:child_process");
const {once}=require("node:events");
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
async function run(){
  const root=fs.mkdtempSync(path.resolve("target/setup-ui-"));
  const exe=path.join(root,"omega-hip.exe");
  fs.copyFileSync(process.argv[2],exe);
  fs.writeFileSync(path.join(root,"Qwen4.gguf"),"");
  const child=spawn(exe,["router","--models-dir",root,"--listen","127.0.0.1:0"],{windowsHide:true});
  let browser;
  try{
    let url;
    for await(const line of require("node:readline").createInterface({input:child.stderr})){
      if(line.startsWith("Web UI: ")){url=line.slice(8).trim();break}
    }
    assert(url);
    browser=await chromium.launch({channel:"chrome",args:["--disable-gpu"]});
    const page=await browser.newPage({locale:"en-US"});
    await page.goto(url);
    await page.click("#help");
    const bin=path.join(root,"runtime","bin");
    const ready=()=>page.waitForSelector("#getDll:enabled",{timeout:270000});
    page.once("dialog",d=>d.dismiss());
    await page.click("#getDll");
    await ready();
    assert(!fs.existsSync(bin));
    for(const id of ["copyHip","getDll"]){
      page.once("dialog",d=>d.accept());
      await page.click("#"+id);
      await ready();
      assert.match(await page.innerText("#setupState"),/Files ready/);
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

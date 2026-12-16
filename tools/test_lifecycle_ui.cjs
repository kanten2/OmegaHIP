// Called by test-lifecycle.ps1 while it owns the GPU mutex.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const readline = require("node:readline");
async function main() {
  const browser = await chromium.launch({channel:"chrome",args:["--disable-gpu"]});
  try {
    const page = await browser.newPage({locale:"ja-JP"});
    page.setDefaultTimeout(250000);
    page.on("dialog", d => d.accept());
    await page.goto(process.argv[2]);
    await page.waitForSelector("#model:enabled");
    const models = await page.locator("#model option").allTextContents();
    const select = async prefix => {
      const model = models.find(m=>m.startsWith(prefix));
      assert(model, prefix);
      await page.selectOption("#model",model);
      await page.waitForSelector("#loadState.ready, #loadState.error");
      assert.equal(await page.getAttribute("#loadState","class"),"ready");
    };
    const action = async (button,path) => {
      await page.click("#settings");
      const response = page.waitForResponse(r=>r.url().endsWith(path));
      await page.click("#"+button);
      assert((await response).ok());
    };
    console.log("ready");
    for await (const op of readline.createInterface({input:process.stdin})) {
      if (op==="inkling") await select("Inkling-2-Mini");
      else if(op==="generate") {
        await page.click("#settings");
        await page.fill("#limit","32");
        await page.click("#options button.primary");
        await page.fill("#input","2+2 は？ 数字だけで答えてください。");
        await page.click("#submit");
        await page.waitForSelector("#submit:not(.running)");
        assert.match(await page.innerText(".answer"),/4/);
      } else if(op==="stop") {
        await page.click("#newChat");
        await page.click("#settings");
        await page.fill("#limit","1024");
        await page.click("#options button.primary");
        await page.fill("#input","1から500までの整数を省略せず、各行に1つずつ列挙してください。");
        await page.click("#submit");
        await page.waitForFunction(()=>document.querySelector(".answer")?.textContent.trim());
        await page.click("#submit.running",{timeout:5000});
        await page.getByText("生成を停止しました",{exact:true}).waitFor({timeout:5000});
      } else if(op==="unload") await action(op,"/api/models/unload");
      else if(op==="qwen") await select("Qwen3.8");
      else if(op==="shutdown") await action(op,"/api/system/shutdown");
      else throw Error(op);
      console.log(op);
      if(op==="shutdown") break;
    }
  } finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});

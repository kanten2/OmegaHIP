// No browser, model, or network required.
const fs=require("node:fs"), path=require("node:path"), assert=require("node:assert/strict");
const read=file=>fs.readFileSync(path.join(__dirname,"../web",file),"utf8");
const messages=JSON.parse(read("i18n.js").replace(/^const messages = /,"").trim().slice(0,-1));
const expectedLocales=["en","ja","zh-Hans","zh-Hant","ko","es","pt-BR","de","fr","en-AU"];
assert.deepEqual(Object.keys(messages),expectedLocales);
const keys=obj=>Object.keys(obj).sort();
const baseKeys=keys(messages.en);
const variables=s=>[...s.matchAll(/\{(\w+)\}/g)].map(m=>m[1]).sort();
for(const loc of expectedLocales){
  assert.deepEqual(keys(messages[loc]),baseKeys,"Key mismatch in "+loc);
  for(const key of baseKeys){
    assert(typeof messages[loc][key]==="string" && messages[loc][key].trim(),`${loc}.${key} empty`);
    assert.deepEqual(variables(messages[loc][key]),variables(messages.en[key]),`${loc}.${key} placeholders`);
  }
}
const ui=read("index.html")+"\n"+read("chat.js");
assert(!/[ぁ-龥]/.test(ui));
for(const [,k] of ui.matchAll(/@(\w+)/g))assert(Object.hasOwn(messages.en,k),"Missing "+k);
for(const k of baseKeys)assert(ui.includes("@"+k)||ui.includes("."+k),"Unused "+k);
console.log(`${baseKeys.length} keys x ${expectedLocales.length} locales (${baseKeys.length*expectedLocales.length} entries), placeholders and references OK`);

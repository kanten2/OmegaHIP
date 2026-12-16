// No browser, model, or network required.
const fs=require("node:fs"), path=require("node:path"), assert=require("node:assert/strict");
const read=file=>fs.readFileSync(path.join(__dirname,"../web",file),"utf8");
const {en,ja}=JSON.parse(read("i18n.js").replace(/^const messages = /,"").trim().slice(0,-1));
const keys=obj=>Object.keys(obj).sort();
assert.deepEqual(keys(en),keys(ja));
const variables=s=>[...s.matchAll(/\{(\w+)\}/g)].map(m=>m[1]).sort();
for(const key of keys(en)){
  assert(en[key].trim() && ja[key].trim(),key);
  assert.deepEqual(variables(en[key]),variables(ja[key]),key);
}
const ui=read("index.html")+"\n"+read("chat.js");
assert(!/[ぁ-龥]/.test(ui));
for(const [,k] of ui.matchAll(/@(\w+)/g))assert(Object.hasOwn(en,k),"Missing "+k);
for(const k of keys(en))assert(ui.includes("@"+k)||ui.includes("."+k),"Unused "+k);
console.log(keys(en).length,"EN/JA keys, placeholders and references OK");

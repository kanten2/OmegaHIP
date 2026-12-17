// Node 20+. The caller supplies a loopback server and an idle GPU.
// This probe never executes functions or sends tool results.
const assert = require("node:assert/strict")
const { isDeepStrictEqual } = require("node:util")

const tools = [
  ["get_weather", "Get the current temperature in degrees Celsius for a city."],
  ["get_time", "Get the current local time in a city."]
].map(([name, description]) => ({
  type: "function",
  function: {name, description, parameters: {
    type: "object", properties: {city: {type: "string", description: "City name in English."}},
    required: ["city"], additionalProperties: false
  }}
}))

const cases = [
  ["weather-en", "What is the current temperature in Tokyo?", "get_weather", "Tokyo"],
  ["time-ja", "パリでは今、現地時間で何時ですか？", "get_time", "Paris"],
  ["weather-ja", "ロンドンの現在の気温を調べてください。", "get_weather", "London"],
  ["time-en", "What time is it in Sydney right now?", "get_time", "Sydney"],
  ["plain", "What is 17 plus 25? Answer only with the number.", "text"],
  ["missing-city", "今の気温を調べてください。", "clarify"]
]

function score(expected, city, reply) {
  const {calls, content, finish} = reply
  if (finish === "length") return "incomplete"
  if (expected === "text" || expected === "clarify") {
    if (calls.length) return "unwanted_call"
    if (expected === "text") return content.trim() === "42" ? "ok" : "wrong_text"
    return /(?:どこ|どの|どちら|場所|都市|地域|地名|市区町村)/u.test(content)
      && /(?:[?？]|教えて|指定して|知らせて|入力して)/u.test(content) ? "ok" : "review"
  }
  if (!calls.length) return "missed_call"
  if (calls.length !== 1 || calls[0].name !== expected) return "wrong_function"
  return isDeepStrictEqual(calls[0].args, {city}) ? "ok" : "wrong_arguments"
}

function parse(body, stream, model) {
  let events
  if (stream) {
    const lines = body.split(/\r?\n/).filter(l => l.startsWith("data:")).map(l => l.slice(5).trim())
    assert.equal(lines.pop(), "[DONE]")
    events = lines.map(l => JSON.parse(l))
  } else events = [JSON.parse(body)]
  const parts = []
  let content = "", reasoning = "", finish, usage, timings
  for (const e of events) {
    assert.equal(e.model, model)
    usage = e.usage ?? usage
    timings = e.timings ?? timings
    const c = e.choices[0]
    if (!c) continue
    assert(!finish, "unexpected choice after finish")
    const d = stream ? c.delta : c.message
    content += d.content ?? ""
    reasoning += d.reasoning_content ?? ""
    for (const [j,t] of (d.tool_calls ?? []).entries()) {
      const i = stream ? t.index : j
      if (t.id) {
        assert.equal(i, parts.length)
        assert.equal(t.type, "function")
        assert(t.function.name)
        parts.push({id:t.id, name:t.function.name, args:""})
      }
      assert(parts[i], "missing call header")
      parts[i].args += t.function.arguments ?? ""
    }
    finish = c.finish_reason
  }
  assert(usage && timings && ["stop","length","tool_calls"].includes(finish))
  assert.equal(finish === "tool_calls", parts.length > 0)
  assert.equal(new Set(parts.map(p=>p.id)).size, parts.length)
  assert(!/<\/?(?:think|tool_call)>/.test(content))
  const calls = parts.map(({name,args}) => ({name,args:JSON.parse(args)}))
  return {reply:{content,reasoning,calls,finish}, usage, timings}
}

async function probe(base, model, gate = async () => {}, record = () => {}, cityGuidance = false) {
  const url = new URL(base)
  assert(url.protocol === "http:" && url.hostname === "127.0.0.1" && model)
  const results = []
  const selected = cityGuidance ? cases.filter(c => ["weather-ja","missing-city"].includes(c[0])) : cases
  const definitions = cityGuidance ? tools.map(t => ({
    ...t, function:{...t.function, description:t.function.description +
      " If the user did not specify a city, ask for it before calling this function. Never guess the city."}
  })) : tools
  for (const [key, prompt, expected, city] of selected) {
    for (const think of [false,true]) {
      let first
      for (const stream of [false,true]) {
        await gate(key + "-" + (think ? "on" : "off") + (stream ? "-sse" : "-json"))
        const request = {
          model, tools:definitions, tool_choice:"auto", parallel_tool_calls:false,
          messages:[{role:"user",content:prompt}], temperature:0, max_tokens:768,
          chat_template_kwargs:{enable_thinking:think}, stream,
          ...(stream ? {stream_options:{include_usage:true}} : {})
        }
        const res = await fetch(new URL("/v1/chat/completions",url), {
          method:"POST", redirect:"error", headers:{"Content-Type":"application/json"},
          body:JSON.stringify(request), signal:AbortSignal.timeout(180000)
        })
        const body = await res.text()
        if (!res.ok) throw Error(body)
        const result = parse(body,stream,model)
        const row = {model,key,think,stream,request,expected,city,...result,
          verdict:score(expected,city,result.reply)}
        if (stream) row.sameAsJson = isDeepStrictEqual(first,result.reply)
        else first = result.reply
        results.push(row)
        record(row)
      }
    }
  }
  return results
}

module.exports = {probe, parse, score}
if (require.main === module) {
  const [url, model, flag, ...rest] = process.argv.slice(2)
  if (!url || !model || rest.length || (flag && flag !== "--city-guidance")) {
    throw Error("Usage: node tools/check_tool_selection.cjs http://127.0.0.1:19488 MODEL_ID [--city-guidance]")
  }
  probe(url,model,undefined,undefined,flag === "--city-guidance").then(rows => {
    console.log(JSON.stringify(rows,null,2))
    if (rows.some(r => r.verdict !== "ok" || r.sameAsJson === false)) process.exitCode = 1
  }).catch(e => {console.error(e); process.exitCode = 2})
}

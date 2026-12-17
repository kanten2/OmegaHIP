const test = require("node:test")
const assert = require("node:assert/strict")
const { parse, score, probe } = require("./check_tool_selection.cjs")

const model = "mock"
const args = '{"city":"Tokyo"}'
const call = {id:"call_mock",type:"function",function:{name:"get_weather",arguments:args}}
const stats = {usage:{completion_tokens:3},timings:{cache_n:0}}
const body = JSON.stringify({model,...stats,choices:[{
  message:{role:"assistant",content:null,tool_calls:[call]},finish_reason:"tool_calls"
}]})
const delta = d => ({model,choices:[{delta:d,finish_reason:null}]})
const sse = [
  delta({role:"assistant"}),
  delta({tool_calls:[{...call,index:0,function:{name:"get_weather",arguments:args.slice(0,4)}}]}),
  delta({tool_calls:[{index:0,function:{arguments:args.slice(4)}}]}),
  {model,choices:[{delta:{},finish_reason:"tool_calls"}]},
  {model,choices:[],...stats}
].map(v=>"data: "+JSON.stringify(v)+"\r\n\r\n").join("")+"data: [DONE]\r\n\r\n"

test("split arguments and separate usage reconstruct the JSON reply",()=>{
  const result = parse(sse,true,model)
  assert.deepEqual(result,parse(body,false,model))
  assert.equal(score("get_weather","Tokyo",result.reply),"ok")
  assert.equal(score("get_weather","Paris",result.reply),"wrong_arguments")
  assert.equal(score("get_time","Tokyo",result.reply),"wrong_function")
  assert.equal(score("clarify",null,result.reply),"unwanted_call")
})

test("incomplete streams and inconsistent finish reasons are rejected",()=>{
  assert.throws(()=>parse(sse.replace("data: [DONE]",""),true,model))
  assert.throws(()=>parse(body.replace('"finish_reason":"tool_calls"','"finish_reason":"stop"'),false,model))
  assert.throws(()=>parse(body,false,"different"))
})

test("text, missing information, truncation and missed calls are distinct",()=>{
  const reply = {calls:[],finish:"stop",content:"42"}
  assert.equal(score("text",null,reply),"ok")
  assert.equal(score("get_time","Paris",reply),"missed_call")
  assert.equal(score("clarify",null,reply),"review")
  assert.equal(score("clarify",null,{...reply,content:"どの都市ですか？"}),"ok")
  assert.equal(score("text",null,{...reply,finish:"length"}),"incomplete")
})

test("only a local endpoint can be probed",async()=>{
  await assert.rejects(probe("https://example.invalid",model))
})

test("probe sends all 24 combinations and reports differences",async t=>{
  const http = require("node:http")
  const requests = []
  const server = http.createServer(async (req,res)=>{
    let raw = ""
    for await (const chunk of req) raw += chunk
    const request = JSON.parse(raw)
    requests.push({path:req.url,method:req.method,request})
    res.setHeader("content-type",request.stream ? "text/event-stream" : "application/json")
    res.end(request.stream && requests.length === 2 ? sse.replace("Tokyo","Paris")
      : request.stream ? sse : body)
  })
  await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve))
  t.after(()=>server.close())
  const rows = await probe("http://127.0.0.1:"+server.address().port,model)
  assert.equal(requests.length,24)
  assert.equal(new Set(rows.map(r=>[r.key,r.think,r.stream].join("/"))).size,24)
  for(const {path,method,request} of requests){
    assert.equal(path,"/v1/chat/completions")
    assert.equal(method,"POST")
    assert.equal(request.tool_choice,"auto")
    assert.equal(request.parallel_tool_calls,false)
    assert.equal(request.temperature,0)
    assert.equal(request.tools.length,2)
    assert.equal(request.messages.length,1)
    assert.doesNotMatch(request.messages[0].content,/get_weather|get_time/)
  }
  assert.equal(rows[0].verdict,"ok")
  assert.equal(rows[1].verdict,"wrong_arguments")
  assert.equal(rows.filter(r=>r.sameAsJson===false).length,1)
  const guided = await probe("http://127.0.0.1:"+server.address().port,model,undefined,undefined,true)
  assert.equal(guided.length,8)
  for(const row of guided){
    assert(["weather-ja","missing-city"].includes(row.key))
    assert(row.request.tools.every(t=>t.function.description.endsWith("Never guess the city.")))
  }
  assert(rows[0].request.tools.every(t=>!t.function.description.includes("Never guess")))
})

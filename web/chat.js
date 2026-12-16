"use strict";

const $ = id => document.getElementById(id);
const input = $("input"), model = $("model"), scrollBox = $("scroll");
const historyView = $("history"), submit = $("submit");
const turns = [];
let active = null, follow = true, editing = null;
let settings = {temperature: 0.7, topP: 0.9, limit: "", seed: "", system: "", stops: ""};

// Only UI-owned strings are registered. Never translate model IDs or chat content.
const english = new Map(Object.entries({
  "コピーしました":"Copied",
  "環境診断・ベンチマーク":"Diagnostics & benchmark", "環境診断":"Run diagnostics",
  "診断レポートをコピー":"Copy diagnostic report", "簡易ベンチマーク実行":"Run benchmark",
  "結果を Markdown でコピー":"Copy result as Markdown", "中断":"Cancel",
  "診断中…":"Running diagnostics…", "先にモデルを選択してください。":"Select a model first.",
  "モデル準備・ウォームアップ・計測中…":"Preparing model, warming up and measuring…",
  "ベンチマークを中断しました。":"Benchmark cancelled.", "完了":"Complete",
  "実行に失敗しました。":"Operation failed.", "コピーできませんでした。":"Could not copy.",
  "生成またはロードが終わるまでお待ちください。":"Wait for loading or generation to finish.",
  "モデルを選択":"Select a model", "接続中…":"Connecting…", "接続中":"Connecting",
  "新規チャット":"New chat", "生成設定":"Generation settings", "チャット":"Chat",
  "何をお手伝いしましょうか？":"How can I help?",
  "文章を整える":"Polish text", "コードを書く":"Write code", "アイデアを出す":"Brainstorm",
  "次の文章を、読みやすく自然な日本語に整えてください。":"Please revise the following text for clarity and flow.",
  "Python で CSV ファイルを読み込んで集計するコードを書いてください。":"Write Python code to read a CSV file and summarize the data.",
  "週末に気軽に始められる、新しい趣味のアイデアを5つ提案してください。":"Suggest five easy hobbies I could try this weekend.",
  "会話履歴":"Chat history", "最新のメッセージへ":"Jump to latest message",
  "再接続":"Reconnect", "メッセージを入力…":"Type a message…", "メッセージ":"Message",
  "対応モデルの思考モードを切り替え":"Toggle thinking on supported models",
  "思考モード":"Thinking", "生成設定を開く":"Open generation settings", "送信":"Send",
  "履歴はこのページ内でのみ保持":"History stays on this page",
  "Enter で送信 · Shift + Enter で改行":"Enter to send · Shift + Enter for a new line",
  "閉じる":"Close", "サンプリング":"Sampling", "Greedy · 温度 0":"Greedy · Temp 0",
  "温度":"Temperature", "温度スライダー":"Temperature slider", "Top P スライダー":"Top P slider",
  "最大生成トークン":"Max output tokens", "自動（残り上限まで）":"Auto (remaining limit)",
  "シード":"Seed", "ランダム":"Random", "システムプロンプト":"System prompt",
  "モデルへの指示を入力":"Enter instructions for the model", "停止文字列":"Stop sequences",
  "1行に1つずつ入力":"One per line", "初期値に戻す":"Reset defaults", "適用":"Apply",
  "メッセージを編集":"Edit message", "編集内容":"Edited text", "キャンセル":"Cancel",
  "編集して送信":"Edit and send", "保存":"Save", "質問を編集":"Edit prompt",
  "回答を編集":"Edit response", "再生成":"Regenerate", "編集済み":"Edited",
  "コピー":"Copy", "コピー済み":"Copied", "手動でコピーしてください":"Please copy manually",
  "コード":"Code", "符号付き64ビット整数を指定してください。":"Enter a signed 64-bit integer.",
  "GPU にモデルを読み込み中…":"Loading model onto GPU…", "GPU へのロード完了":"GPU load complete",
  "読み込みを停止しました。":"Loading stopped.",
  "モデル解放":"Unload model", "OmegaHIP 終了":"Exit OmegaHIP",
  "モデルを解放しました。":"Model unloaded.", "終了要求を受け付けました。":"Shutdown requested.",
  "外部クライアントの処理も停止します。続行しますか？":"This also stops external requests. Continue?",
  "読み込み失敗。モデルを選び直してください。":"Load failed. Select the model again.",
  "起動を確認できませんでした。":"Could not confirm model startup.",
  "読み込みを停止":"Cancel loading", "生成を停止":"Stop generation",
  "応答を待っています":"Waiting for a response", "モデルを読み込み／切り替え中…":"Loading or switching models…",
  "思考中":"Thinking", "思考過程":"Reasoning", "約 ":"≈ ",
  "生成数 ÷ E2E の概算":"Estimated output tokens per second over the full request",
  "サーバーで計測したデコード速度":"Server-measured decode speed",
  "思考を除く最初の本文まで":"Time to first visible text, excluding reasoning",
  "入力":"Input", "生成":"Output", "再利用":"Reused",
  "OmegaHIP でモデルを選択してください":"Select a model in OmegaHIP",
  "サーバー接続済み":"Connected", "未接続":"Disconnected",
  "モデル一覧を取得できません。サーバーの起動を確認してください。":"Cannot fetch the model list. Check that the server is running.",
  "生成を停止しました":"Generation stopped", "生成上限に達しました。":"Output limit reached.",
  "本文がありません。":"No response text.", "生成に失敗しました。":"Generation failed.",
  "サーバーとの通信が切れました。接続を確認して再生成してください。":"Connection lost. Check the server and regenerate.",
  "応答を読み取れませんでした。再生成してください。":"Could not read the response. Try regenerating.",
  "コンテキスト上限を超えました。入力か最大生成トークンを短くしてください。":"Context limit exceeded. Shorten the prompt or reduce max output tokens.",
  "リクエストに失敗しました。":"Request failed.",
  "ストリーム形式の応答を受信できませんでした。":"Expected a streaming response.",
  "通信が途中で切れました。再生成してください。":"Stream interrupted. Try regenerating."
}));
const languageKey = "omegahip.ui.language";
let language = /^ja(?:-|$)/i.test(navigator.language) ? "ja" : "en";
try {
  const saved = localStorage.getItem(languageKey);
  if (saved === "en" || saved === "ja") language = saved;
} catch { /* Storage may be blocked. */ }
function tr(key) {
  return language === "en" ? english.get(key) ?? key : key;
}

// Keep bindings on their owners so removing a turn also releases its translations.
const bindings = new WeakMap();
function bind(node, field, key, suffix = "") {
  if (!bindings.has(node)) bindings.set(node, new Map());
  const render = () => {
    const value = tr(key) + suffix;
    if (field === "text") node.data = value;
    else node.setAttribute(field, value);
  };
  bindings.get(node).set(field,render);
  render();
}
function uiText(key, suffix = "") {
  const node = document.createTextNode("");
  bind(node, "text", key, suffix);
  return node;
}
function setLabel(node, key, suffix = "") {
  node.replaceChildren(uiText(key,suffix));
}
function labelButton(button, key) {
  bind(button,"title",key);
  bind(button,"aria-label",key);
}
// Register the initial template before any user or server data enters the DOM.
for (const node of document.body.querySelectorAll("*")) {
  for (const field of ["title","aria-label","placeholder","data-prompt"]) {
    const key = node.getAttribute(field);
    if (english.has(key)) bind(node,field,key);
  }
  for (const child of node.childNodes) {
    if (child.nodeType !== Node.TEXT_NODE) continue;
    const key = child.data.trimEnd();
    if (english.has(key)) bind(child,"text",key,child.data.slice(key.length));
  }
}
function languageControl() {
  document.documentElement.lang = language;
  const next = language === "ja" ? "en" : "ja";
  const button = $("language");
  button.lang = next;
  button.textContent = next === "en" ? "English" : "日本語";
  button.title = next === "en" ? "Switch to English" : "日本語に切り替え";
}
$("language").onclick = () => {
  language = language === "ja" ? "en" : "ja";
  try { localStorage.setItem(languageKey, language); } catch { /* Session only. */ }
  languageControl();
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) bindings.get(walker.currentNode)?.forEach(render => render());
  parameters();
  if (follow) scrollEnd();
};
languageControl();

function el(tag, cls = "", text = "") {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.textContent = text;
  return node;
}
function icon(id) {
  const svg = $("icon").content.firstElementChild.cloneNode(true);
  svg.firstElementChild.setAttribute("href", "#" + id);
  return svg;
}
function action(id, label, fn, showLabel = false) {
  const button = el("button", "quiet");
  button.type = "button";
  labelButton(button,label);
  button.append(icon(id));
  if (showLabel) button.append(uiText(label));
  button.onclick = fn;
  return button;
}

// Decorative contour lines, generated once without external graphics.
for (let i = 0; i < 54; i++) {
  const path = document.createElementNS($("wave").namespaceURI, "path");
  const t = i / 53;
  path.setAttribute("d", [
    "M0", 101 + 20*t, "C 105", 122 - t*14, 133, 13 + 102*t, 240, 73 + 48*t,
    "S", 346, 198 - 235*t, 444, 83 - 44*t,
    "S", 568, 131 + 84*t, 760, 86 + 24*t
  ].join(" "));
  path.setAttribute("opacity", 0.28 + 0.48 * (1 - t));
  $("threads").append(path);
}

function copyButton(text) {
  const button = action("copy", "コピー", async () => {
    try {
      await navigator.clipboard.writeText(text);
      setLabel(button,"コピー済み");
    } catch {
      setLabel(button,"手動でコピーしてください");
    }
    setTimeout(() => button.replaceChildren(icon("copy")), 1800);
  });
  return button;
}

// Deliberately small Markdown subset. All untrusted strings become text nodes.
function inline(node, text) {
  let cursor = 0;
  for (const m of text.matchAll(/\x60([^\x60\n]+)\x60|\*\*([^*\n]+)\*\*/g)) {
    node.append(text.slice(cursor, m.index), el(m[1] ? "code" : "strong", "", m[1] || m[2]));
    cursor = m.index + m[0].length;
  }
  node.append(text.slice(cursor));
}
function markdown(root, source) {
  const fragment = document.createDocumentFragment();
  const lines = source.replace(/\r\n?/g, "\n").split("\n");
  let block = null;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = /^\s*\x60{3}(.*)$/.exec(line);
    const heading = /^(#{1,6})\s+(.+)/.exec(line);
    const item = /^\s*([-*+]|\d+\.)\s+(.+)/.exec(line);
    if (fence) {
      const start = ++i;
      while (i < lines.length && !/^\s*\x60{3}\s*$/.test(lines[i])) i++;
      const code = lines.slice(start,i).join("\n");
      const box = el("div","code"), bar = el("div","codebar"), pre = el("pre");
      bar.append(fence[1].trim().slice(0,40) || uiText("コード"), copyButton(code));
      pre.append(el("code","",code));
      box.append(bar,pre);
      fragment.append(box);
      block = null;
    } else if (heading) {
      const h = el("h" + Math.min(4, heading[1].length + 1));
      inline(h,heading[2]);
      fragment.append(h);
      block = null;
    } else if (item) {
      const tag = item[1].endsWith(".") ? "ol" : "ul";
      if (block?.localName !== tag) fragment.append(block = el(tag));
      const li = el("li");
      inline(li,item[2]);
      block.append(li);
    } else if (!line.trim()) {
      block = null;
    } else {
      if (block?.localName !== "p") fragment.append(block = el("p"));
      else block.append("\n");
      inline(block,line);
    }
  }
  root.replaceChildren(fragment);
}

// Keep a possible tag prefix hidden until its next chunk arrives. A literal
// <think> in an answer (e.g. in a code sample) must not start a new panel.
function splitAnswer(raw, done) {
  const open = "<think>", close = "</think>";
  const text = raw.trimStart();
  if (!done && open.startsWith(text) && text !== open) return {body:""};
  if (!text.startsWith(open)) return {body:raw};
  const end = text.indexOf(close,open.length);
  if (end >= 0) return {thought:text.slice(open.length,end),body:text.slice(end+close.length).trimStart()};
  let thought = text.slice(open.length);
  for (let i = close.length - 1; i > 0; i--) {
    if (thought.endsWith(close.slice(0,i))) {
      thought = thought.slice(0,-i);
      break;
    }
  }
  return {thought,body:"",thinking:!done};
}

// Only completed SSE events are parsed. TextDecoderStream retains partial UTF-8.
async function receive(response, handle) {
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    const message = detail?.error?.message || response.statusText;
    const hint = response.status === 400 && /context|tokens available/i.test(message)
      ? "コンテキスト上限を超えました。入力か最大生成トークンを短くしてください。" : "リクエストに失敗しました。";
    throw Object.assign(new Error(hint), {detail:" (" + response.status + ") " + message});
  }
  if (!response.body || !response.headers.get("content-type")?.includes("text/event-stream"))
    throw new Error("ストリーム形式の応答を受信できませんでした。");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "", data = [];
  try {
    while (true) {
      const {done,value} = await reader.read();
      if (done) throw new Error("通信が途中で切れました。再生成してください。");
      buffer += value;
      let n;
      while ((n = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0,n).replace(/\r$/, "");
        buffer = buffer.slice(n+1);
        if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /,""));
        if (line || !data.length) continue;
        const payload = data.join("\n");
        data = [];
        if (payload.trim() === "[DONE]") return;
        const frame = JSON.parse(payload);
        if (frame.error) throw new Error(frame.error.message || "生成に失敗しました。");
        handle(frame);
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

function parameters() {
  $("parameters").replaceChildren(
    el("span","",tr("温度") + " " + settings.temperature), el("span","","Top P " + settings.topP)
  );
}
function openSettings() {
  for (const [key,value] of Object.entries(settings)) $(key).value = value;
  $("tempRange").value = settings.temperature;
  $("pRange").value = settings.topP;
  $("seed").setCustomValidity("");
  $("drawer").showModal();
}
for (const [key,slider] of [["temperature","tempRange"],["topP","pRange"]]) {
  $(key).oninput = () => $(slider).value = $(key).value;
  $(slider).oninput = () => $(key).value = $(slider).value;
}
$("settings").onclick = $("parameters").onclick = openSettings;
$("close").onclick = () => $("drawer").close();
$("greedy").onclick = () => $("temperature").value = $("tempRange").value = 0;
$("seed").oninput = $("options").onreset = () => $("seed").setCustomValidity("");
$("options").onsubmit = event => {
  event.preventDefault();
  const seed = $("seed").value;
  if (seed && (BigInt(seed) < -(2n**63n) || BigInt(seed) >= 2n**63n)) {
    $("seed").setCustomValidity(tr("符号付き64ビット整数を指定してください。"));
    $("seed").reportValidity();
    return;
  }
  settings = {
    temperature: Number($("temperature").value), topP: Number($("topP").value),
    limit: $("limit").value, seed, system:$("system").value, stops:$("stops").value
  };
  parameters();
  $("drawer").close();
};
const thinkingByModel = new Map();
let respondingModel, preload = false, loading = false;
const loadState = $("loadState");
model.onchange = async () => {
  $("think").setAttribute("aria-pressed", String(thinkingByModel.get(model.value) ?? false));
  if (!preload || !model.value || (active && !loading)) return;
  active?.abort();
  const id = model.value;
  const controller = new AbortController();
  active = controller;
  loading = true;
  respondingModel = null;
  loadState.hidden = false;
  loadState.className = "busy";
  setLabel(loadState,"GPU にモデルを読み込み中…");
  syncControls();
  lastActions();
  try {
    const response = await fetch("/api/models/load", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({model:id}), signal:controller.signal
    });
    const result = await response.json();
    if (controller !== active) return;
    if (!response.ok || result.model !== id || result.status !== "ready")
      throw new Error(result.error?.message || "起動を確認できませんでした。");
    respondingModel = id;
    loadState.className = "ready";
    setLabel(loadState,"GPU へのロード完了");
  } catch (error) {
    if (controller !== active) return;
    model.value = "";
    loadState.className = controller.signal.aborted ? "note" : "error";
    if (controller.signal.aborted) {
      setLabel(loadState,"読み込みを停止しました。");
    } else {
      setLabel(loadState,"読み込み失敗。モデルを選び直してください。");
      loadState.append(" ",uiText(error.message));
    }
  } finally {
    if (controller !== active) return;
    loading = false;
    active = null;
    syncControls();
    lastActions();
  }
};
$("think").onclick = () => {
  const enabled = $("think").getAttribute("aria-pressed") === "true";
  thinkingByModel.set(model.value, !enabled);
  $("think").setAttribute("aria-pressed", String(!enabled));
};

function requestFor(question) {
  const messages = [];
  if (settings.system.trim()) messages.push({role:"system",content:settings.system});
  for (const turn of turns) {
    if (!turn.complete || !turn.body.trim()) continue;
    messages.push({role:"user",content:turn.question});
    const answer = {role:"assistant",content:turn.body};
    if (turn.thought) answer.reasoning_content = turn.thought;
    messages.push(answer);
  }
  messages.push({role:"user",content:question});
  const request = {
    model:model.value, messages, stream:true, stream_options:{include_usage:true},
    chat_template_kwargs:{enable_thinking:$("think").getAttribute("aria-pressed") === "true"},
    temperature:settings.temperature, top_p:settings.topP
  };
  if (settings.limit) request.max_tokens = Number(settings.limit);
  const stop = settings.stops.split("\n").filter(s => s.length);
  if (stop.length) request.stop = stop;
  const json = JSON.stringify(request);
  // Keep every bit of the signed i64 seed, even outside Number's safe range.
  return settings.seed ? json.slice(0,-1) + ',"seed":' + BigInt(settings.seed) + '}' : json;
}

function scrollEnd() {
  scrollBox.scrollTop = scrollBox.scrollHeight;
  follow = true;
  $("latest").hidden = true;
}
scrollBox.onscroll = () => {
  follow = scrollBox.scrollHeight - scrollBox.scrollTop - scrollBox.clientHeight < 24;
  $("latest").hidden = follow || !turns.length;
};
$("latest").onclick = scrollEnd;
function syncControls() {
  submit.disabled = !active && (!input.value.trim() || !model.value);
  submit.classList.toggle("running", !!active);
  submit.replaceChildren(icon(active ? "square" : "send"));
  labelButton(submit,loading ? "読み込みを停止" : active ? "生成を停止" : "送信");
  model.disabled = (!!active && !loading) || (!preload && !model.value);
  $("newChat").disabled = loading;
  $("think").disabled = !!active || !model.value;
  $("welcome").hidden = !!turns.length;
  historyView.hidden = !turns.length;
}
function resizeInput() {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
  syncControls();
  if (follow) scrollEnd();
}
input.oninput = resizeInput;
input.onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!active) $("composer").requestSubmit();
  }
};
for (const suggestion of document.querySelectorAll("[data-prompt]")) {
  suggestion.onclick = () => {
    input.value = suggestion.dataset.prompt + "\n";
    resizeInput();
    input.focus();
  };
}

function addTurn(question) {
  const card = el("article","turn");
  const author = el("div","author",""), controls = el("div","buttons");
  const userActions = el("div","user-actions");
  const details = el("details"), summary = el("summary"), reasoning = el("div");
  const status = el("div","busy");
  setLabel(status,respondingModel === model.value ? "応答を待っています" : "モデルを読み込み／切り替え中…");
  status.setAttribute("role","status");
  const answer = el("div","answer"), metrics = el("div","metrics"), meta = el("div","meta");
  author.append(icon("brand"),"OmegaHIP",el("span","",model.value));
  details.append(summary,reasoning);
  details.hidden = meta.hidden = true;
  meta.append(metrics,controls);
  card.append(el("div","user",question),userActions,author,details,answer,status,meta);
  historyView.append(card);
  const turn = {card,question,body:"",complete:false,controls,userActions,answer,metrics,status};
  turns.push(turn);
  let lastBody = "", open = false;
  turn.render = () => {
    details.hidden = !turn.thought && !turn.thinking;
    if (!details.hidden) {
      setLabel(summary,turn.thinking ? "思考中" : "思考過程");
      summary.classList.toggle("busy", !!turn.thinking);
      reasoning.textContent = turn.thought.trim();
      if (open !== !!turn.thinking) details.open = open = !!turn.thinking;
    }
    if (lastBody !== turn.body) {
      markdown(answer,turn.body);
      lastBody = turn.body;
    }
    status.hidden = !!turn.thinking || !!turn.body.trim();
    meta.hidden = !turn.ended;
    if (follow) scrollEnd();
  };
  return turn;
}

function lastActions() {
  const t = turns.at(-1);
  if (!t) return;
  t.controls.replaceChildren();
  t.userActions.replaceChildren();
  if (t.body) t.controls.append(copyButton(t.body));
  if (active) return;
  t.userActions.append(action("pen","質問を編集",() => edit(t,false),true));
  if (t.complete && t.body) t.controls.append(action("pen","回答を編集",() => edit(t,true)));
  t.controls.append(action("redo","再生成",() => generate(t.question,true),true));
}

function edit(turn, answer) {
  editing = {turn,answer};
  setLabel($("editTitle"),answer ? "回答を編集" : "質問を編集");
  $("revision").value = answer ? turn.body : turn.question;
  setLabel($("saveEdit"),answer ? "保存" : "編集して送信");
  $("editor").showModal();
}
$("cancelEdit").onclick = () => $("editor").close();
$("editForm").onsubmit = event => {
  event.preventDefault();
  const {turn,answer} = editing;
  const value = $("revision").value.trim();
  if (!value) return;
  $("editor").close();
  if (!answer) return generate(value,true);
  turn.body = value;
  turn.thought = "";
  turn.render();
  turn.status.hidden = true;
  setLabel(turn.metrics,"編集済み");
  lastActions();
};

function showMetrics(turn) {
  const t = turn.timings || {}, u = turn.usage || {};
  const n = u.completion_tokens ?? t.predicted_n;
  const cached = t.cache_n ?? u.prompt_tokens_details?.cached_tokens;
  const prompt = u.prompt_tokens ?? (t.prompt_n == null ? null : t.prompt_n + (cached ?? 0));
  const seconds = turn.elapsed / 1000;
  const rate = t.predicted_per_second ?? (t.predicted_ms > 0 && t.predicted_n != null
    ? t.predicted_n * 1000 / t.predicted_ms : null);
  const items = turn.metrics;
  if (rate != null || (n && seconds > 0)) {
    const speed = el("b");
    speed.append(icon("speed"),uiText(rate == null ? "約 " : "", (rate ?? n/seconds).toFixed(1) + " tok/s"));
    bind(speed,"title",rate == null ? "生成数 ÷ E2E の概算" : "サーバーで計測したデコード速度");
    items.append(speed);
  }
  const ttft = el("span","","TTFT " + (turn.first == null ? "—" : Math.round(turn.first) + " ms"));
  bind(ttft,"title","思考を除く最初の本文まで");
  items.append(ttft,el("span","","E2E " + seconds.toFixed(2) + " s"));
  for (const [key,value] of [["入力",prompt],["生成",n],["再利用",cached]]) {
    if (value != null) {
      const item = el("span");
      setLabel(item,key," " + value);
      items.append(item);
    }
  }
}

async function generate(question, replace = false) {
  if (active || !model.value || !question.trim()) return;
  const controller = new AbortController();
  active = controller;
  if (replace) turns.pop().card.remove();
  lastActions();
  const request = requestFor(question);
  const turn = addTurn(question);
  follow = true;
  resizeInput();
  let raw = "", separate = "", failure = "", detail = "", frameId = 0;
  const start = performance.now();
  function update(done) {
    const parts = splitAnswer(raw,done);
    turn.body = parts.body;
    turn.thought = separate + (parts.thought || "");
    turn.thinking = !done && (parts.thinking || (!!separate && !turn.body.trim()));
    if (turn.first == null && turn.body.trim()) turn.first = performance.now() - start;
  }
  try {
    respondingModel = null;
    const response = await fetch("/v1/chat/completions", {
      method:"POST", headers:{"Content-Type":"application/json"}, body:request, signal:controller.signal
    });
    await receive(response, frame => {
      if (respondingModel !== model.value) {
        respondingModel = model.value;
        setLabel(turn.status,"応答を待っています");
      }
      if (frame.usage) turn.usage = frame.usage;
      if (frame.timings) turn.timings = frame.timings;
      const choice = frame.choices?.[0];
      if (choice?.finish_reason) turn.finish = choice.finish_reason;
      const delta = choice?.delta;
      if (!delta) return;
      separate += delta.reasoning_content || delta.reasoning || "";
      raw += delta.content || "";
      update(false);
      if (!frameId) frameId = requestAnimationFrame(() => { frameId = 0; turn.render(); });
    });
    turn.complete = !controller.signal.aborted;
  } catch (error) {
    detail = error.detail || "";
    failure = error instanceof TypeError ? "サーバーとの通信が切れました。接続を確認して再生成してください。"
      : error instanceof SyntaxError ? "応答を読み取れませんでした。再生成してください。" : error.message;
  } finally {
    cancelAnimationFrame(frameId);
    if (active !== controller) return;
    active = null;
    turn.ended = true;
    turn.elapsed = performance.now() - start;
    update(true);
    turn.render();
    const stopped = controller.signal.aborted;
    const note = stopped ? "生成を停止しました" : failure || (turn.finish === "length"
      ? "生成上限に達しました。" : !turn.body.trim() ? "本文がありません。" : "");
    turn.status.hidden = !note;
    turn.status.className = failure && !stopped ? "error" : "note";
    setLabel(turn.status,note,stopped ? "" : detail);
    showMetrics(turn);
    lastActions();
    syncControls();
    if (follow) scrollEnd();
  }
}

async function manage(path) {
  const response = await fetch("/api/"+path, {
    method:"POST", headers:{"Content-Type":"application/json"}, body:"{}"
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error?.message || response.statusText);
}
function managementError(error) {
  loadState.hidden = false;
  loadState.className = "error";
  loadState.textContent = error.message;
}
for (const [button,path] of [["unload","models/unload"],["shutdown","system/shutdown"]]) {
  $(button).onclick = async () => {
    if (!confirm(tr($(button).textContent)+"\n"+tr("外部クライアントの処理も停止します。続行しますか？"))) return;
    $("drawer").close();
    try {
      await manage(path);
      if (loading) {
        active?.abort();
        active = null;
        loading = false;
      } else active?.abort();
      respondingModel = null;
      if (preload || button==="shutdown") model.value = "";
      loadState.hidden = false;
      loadState.className = "note";
      setLabel(loadState,button==="shutdown" ? "終了要求を受け付けました。" : "モデルを解放しました。");
      if (button==="shutdown") {
        preload = false;
        $("status").className = "";
        setLabel($("connection"),"未接続");
      }
      syncControls();
    } catch (error) { managementError(error); }
  };
}
$("composer").onsubmit = event => {
  event.preventDefault();
  if (active) {
    if (loading) manage("models/cancel").catch(managementError);
    active.abort();
    return;
  }
  if (input.value.trim() && model.value) {
    const question = input.value;
    input.value = "";
    generate(question);
  }
};
submit.formNoValidate = true;
$("newChat").onclick = () => {
  active?.abort();
  active = null;
  turns.length = 0;
  editing = null;
  historyView.replaceChildren();
  input.value = "";
  follow = true;
  resizeInput();
  input.focus();
};

async function loadModels() {
  $("notice").hidden = true;
  $("status").className = "";
  setLabel($("connection"),"接続中");
  try {
    const response = await fetch("/v1/models",{cache:"no-store"});
    if (!response.ok) throw new Error();
    const {data} = await response.json();
    const ids = data.map(m => m.id).filter(id => typeof id === "string" && id);
    if (!ids.length) throw new Error();
    preload = response.headers.get("x-rocm-model-load") === "1";
    const options = ids.map(id => new Option(id,id));
    if (preload) {
      const placeholder = new Option("", "", true, true);
      setLabel(placeholder,"OmegaHIP でモデルを選択してください");
      placeholder.disabled = true;
      options.unshift(placeholder);
    }
    model.replaceChildren(...options);
    $("status").className = "ready";
    setLabel($("connection"),"サーバー接続済み");
  } catch {
    model.replaceChildren(new Option("",""));
    setLabel(model.options[0],"未接続");
    setLabel($("connection"),"未接続");
    setLabel($("notice").firstElementChild,"モデル一覧を取得できません。サーバーの起動を確認してください。");
    $("notice").hidden = false;
  }
  syncControls();
}
$("retry").onclick = loadModels;
const diag=$("diagnostics"), diagStatus=$("diagnosticStatus");
let runningBench=false;
$("openDiagnostics").onclick=()=>{
  $("drawer").close();
  diag.showModal();
  setLabel(diagStatus,model.value ? "" : "先にモデルを選択してください。");
};
diag.oncancel=event=>{if(runningBench)event.preventDefault()};
async function runCheck(bench){
  if(bench && !model.value)return setLabel(diagStatus,"先にモデルを選択してください。");
  if(active)return setLabel(diagStatus,"生成またはロードが終わるまでお待ちください。");
  const report=$(bench?"benchReport":"doctorReport"), copy=$(bench?"copyBench":"copyDoctor");
  runningBench=bench;
  $("doctor").disabled=$("bench").disabled=$("closeDiagnostics").disabled=true;
  $("cancelBench").hidden=!bench;
  report.hidden=copy.disabled=true;
  setLabel(diagStatus,bench?"モデル準備・ウォームアップ・計測中…":"診断中…");
  try{
    const r=await fetch(bench?"/api/system/bench":"/api/system/doctor",bench?{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model:model.value,tokens:64})
    }:{cache:"no-store"});
    const result=await r.json();
    if(!r.ok || !result.markdown)throw new Error(result.error?.message||r.statusText);
    report.textContent=result.markdown;
    report.hidden=copy.disabled=copy.hidden=false;
    setLabel(diagStatus,"完了");
  }catch(e){
    if(e.message==="Benchmark cancelled")setLabel(diagStatus,"ベンチマークを中断しました。");
    else setLabel(diagStatus,"実行に失敗しました。"," "+e.message);
  }finally{
    runningBench=false;
    $("cancelBench").hidden=true;
    $("doctor").disabled=$("bench").disabled=$("closeDiagnostics").disabled=false;
  }
}
$("doctor").onclick=()=>runCheck(false);
$("bench").onclick=()=>runCheck(true);
$("cancelBench").onclick=()=>manage("system/bench/cancel").catch(()=>setLabel(diagStatus,"実行に失敗しました。"));
for(const [button,report] of [["copyBench","benchReport"],["copyDoctor","doctorReport"]]){
  $(button).onclick=async()=>{
    try{await navigator.clipboard.writeText($(report).textContent);setLabel(diagStatus,"コピーしました");}
    catch{setLabel(diagStatus,"コピーできませんでした。");}
  };
}
parameters();
loadModels();


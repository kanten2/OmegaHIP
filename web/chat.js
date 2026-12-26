"use strict";

const $ = id => document.getElementById(id);
const input = $("input"), model = $("model"), scrollBox = $("scroll");
const historyView = $("history"), submit = $("submit");
const turns = [];
let active = null, follow = true, editing = null;
const defaultSettings = {temperature: 0.7, topP: 0.9, limit: "", seed: "", system: "", stops: ""};
const settingsKey = "omegahip.settings.v1";
let settings = {...defaultSettings};
try {
  const saved = JSON.parse(localStorage.getItem(settingsKey) || "null");
  if (saved && typeof saved === "object") {
    if (Number.isFinite(saved.temperature) && saved.temperature >= 0 && saved.temperature <= 2) settings.temperature = saved.temperature;
    if (Number.isFinite(saved.topP) && saved.topP >= 0 && saved.topP <= 1) settings.topP = saved.topP;
    if (typeof saved.system === "string") settings.system = saved.system;
    if (typeof saved.stops === "string") settings.stops = saved.stops;
  }
} catch { /* Storage may be blocked. */ }

const languageKey = "omegahip.ui.language";
const supportedLanguages = Object.keys(messages);
function resolveLanguage(list) {
  for (const item of list || []) {
    if (!item || typeof item !== "string") continue;
    const raw = item.trim();
    if (Object.hasOwn(messages, raw)) return raw;
    const low = raw.toLowerCase().replace(/_/g, "-");
    if (low === "en-au" || low.startsWith("en-au-")) return "en-AU";
    if (low.startsWith("ja")) return "ja";
    if (low.startsWith("zh-hant") || low.startsWith("zh-tw") || low.startsWith("zh-hk") || low.startsWith("zh-mo")) return "zh-Hant";
    if (low.startsWith("zh")) return "zh-Hans";
    if (low.startsWith("ko")) return "ko";
    if (low.startsWith("es")) return "es";
    if (low.startsWith("pt")) return "pt-BR";
    if (low.startsWith("de")) return "de";
    if (low.startsWith("fr")) return "fr";
    if (low.startsWith("en")) return "en";
  }
  return "en";
}
let language = resolveLanguage(navigator.languages?.length ? navigator.languages : [navigator.language]);
try {
  const saved = localStorage.getItem(languageKey);
  if (saved && Object.hasOwn(messages, saved)) language = saved;
} catch { /* Storage may be blocked. */ }
function tr(key,params={}) {
  if (!key?.startsWith("@")) return key ?? "";
  const id = key.slice(1);
  const text = messages[language]?.[id] ?? messages.en[id];
  if (text == null) throw new Error(key);
  return text.replace(/\{(\w+)\}/g, (_,name)=>params[name] ?? "—");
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
    if (key?.startsWith("@")) bind(node,field,key);
  }
  for (const child of node.childNodes) {
    if (child.nodeType !== Node.TEXT_NODE) continue;
    const key = child.data.trimEnd();
    if (key?.startsWith("@")) bind(child,"text",key,child.data.slice(key.length));
  }
}
function languageControl() {
  document.documentElement.lang = language;
  const select = $("language");
  if (!select.options.length) {
    for (const loc of supportedLanguages) {
      const opt = document.createElement("option");
      opt.value = loc;
      opt.lang = loc;
      opt.textContent = messages[loc].languageName;
      select.append(opt);
    }
  }
  select.value = language;
  select.title = messages[language].switchLanguage;
}
$("language").onchange = () => {
  const chosen = $("language").value;
  if (!Object.hasOwn(messages, chosen)) return;
  language = chosen;
  try { localStorage.setItem(languageKey, language); } catch { /* Session only. */ }
  languageControl();
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) bindings.get(walker.currentNode)?.forEach(render => render());
  parameters();
  if (snapshot) drawStatus(snapshot);
  renderCatalog();
  renderChatList();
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
  const button = action("copy", "@copy", async () => {
    try {
      await navigator.clipboard.writeText(text);
      setLabel(button,"@copied_alt");
    } catch {
      setLabel(button,"@please_copy_manually");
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
      bar.append(fence[1].trim().slice(0,40) || uiText("@code"), copyButton(code));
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
      ? "@context_limit_exceeded_shorten_the_prompt_or" : "@request_failed";
    throw Object.assign(new Error(hint), {detail:" (" + response.status + ") " + message});
  }
  if (!response.body || !response.headers.get("content-type")?.includes("text/event-stream"))
    throw new Error("@expected_a_streaming_response");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "", data = [];
  try {
    while (true) {
      const {done,value} = await reader.read();
      if (done) throw new Error("@stream_interrupted_try_regenerating");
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
        if (frame.error) throw new Error(frame.error.message || "@generation_failed");
        handle(frame);
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

function parameters() {
  $("parameters").replaceChildren(
    el("span","",tr("@temperature") + " " + settings.temperature), el("span","",tr("@topP")+" " + settings.topP)
  );
}
const modeKey = id => "omegahip.prefill." + id;
const ctxKey = id => "omegahip.ctx." + id;
const sessionModes = new Map();
const sessionCtx = new Map();
function canSetMode(id) {
  const arch = fitness(id)?.architecture;
  const g = catalog?.gpu;
  const wmmaGpu = g?.has_wmma === true || g?.verified_xtx === true || String(g?.gfx || "").startsWith("gfx11");
  return preload && wmmaGpu && (arch === "qwen4exp" || arch === "muse-glimmer");
}
function savedCtx(id) {
  let v = sessionCtx.get(id);
  try { v = localStorage.getItem(ctxKey(id)) ?? v; } catch {}
  return ["4096","16384","32768","65536","131072"].includes(v) ? v : "auto";
}
function savedMode(id) {
  if (!canSetMode(id)) return;
  let mode = sessionModes.get(id);
  try { mode = localStorage.getItem(modeKey(id)) ?? mode; } catch {}
  return ["fast","standard"].includes(mode) ? mode : undefined;
}
let loadedMode;
function updateModeButton() {
  const button = $("prefillMode");
  button.hidden = !canSetMode(model.value);
  button.disabled = !!active || loadedMode?.id !== model.value || !loadedMode?.mode;
  const fast = loadedMode?.id === model.value && loadedMode.mode === "fast";
  if (button.getAttribute("aria-pressed") !== String(fast)) {
    button.setAttribute("aria-pressed", String(fast));
    setLabel($("modeValue"),fast ? "@prefillFast" : "@prefillStandard");
  }
}
function showMode(id, mode) {
  loadedMode = {id, mode};
  $("fastBadge").hidden = mode !== "fast";
  updateModeButton();
}
$("prefillMode").onclick = () => {
  const id = model.value;
  if (active || !canSetMode(id) || loadedMode?.id !== id || !loadedMode.mode) return;
  const mode = loadedMode.mode === "fast" ? "standard" : "fast";
  sessionModes.set(id, mode);
  try { localStorage.setItem(modeKey(id), mode); } catch {}
  model.onchange();
};
function openSettings() {
  for (const [key,value] of Object.entries(settings)) $(key).value = value;
  $("tempRange").value = settings.temperature;
  $("pRange").value = settings.topP;
  if ($("ctxSelect")) $("ctxSelect").value = model.value ? savedCtx(model.value) : "auto";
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
$("seed").oninput = () => $("seed").setCustomValidity("");
$("options").onreset = () => {
  $("seed").setCustomValidity("");
  try { localStorage.removeItem(settingsKey); } catch {}
};
$("options").onsubmit = event => {
  event.preventDefault();
  const seed = $("seed").value;
  if (seed && (BigInt(seed) < -(2n**63n) || BigInt(seed) >= 2n**63n)) {
    $("seed").setCustomValidity(tr("@enter_a_signed_64_bit_integer"));
    $("seed").reportValidity();
    return;
  }
  settings = {
    temperature: Number($("temperature").value), topP: Number($("topP").value),
    limit: $("limit").value, seed, system:$("system").value, stops:$("stops").value
  };
  try {
    localStorage.setItem(settingsKey, JSON.stringify({
      temperature: settings.temperature, topP: settings.topP,
      system: settings.system, stops: settings.stops
    }));
  } catch {}
  const nextCtx = $("ctxSelect") ? $("ctxSelect").value : "auto";
  const prevCtx = model.value ? savedCtx(model.value) : "auto";
  if (model.value && $("ctxSelect")) {
    sessionCtx.set(model.value, nextCtx);
    try { localStorage.setItem(ctxKey(model.value), nextCtx); } catch {}
  }
  parameters();
  $("drawer").close();
  if (model.value && preload && nextCtx !== prevCtx && !active) model.onchange();
};
const thinkingByModel = new Map();
let respondingModel, preload = false, loading = false;
const loadState = $("loadState");
model.onchange = async () => {
  $("think").setAttribute("aria-pressed", String(thinkingByModel.get(model.value) ?? false));
  if (!preload || !model.value || (active && !loading)) return;
  const plan=fitness(model.value);
  if(plan?.status==="insufficient_vram"){
    model.value=respondingModel||"";
    syncControls();
    describe(plan);
    return;
  }
  active?.abort();
  const id = model.value;
  describe(plan);
  const mode = savedMode(id);
  showMode(null, null);
  const controller = new AbortController();
  active = controller;
  loading = true;
  respondingModel = null;
  loadState.hidden = false;
  loadState.className = "busy";
  setLabel(loadState,"@loading_model_onto_gpu");
  syncControls();
  lastActions();
  try {
    const ctxVal = savedCtx(id);
    const loadPayload = {model:id, prefill_mode:mode};
    if (ctxVal !== "auto") loadPayload.context = Number(ctxVal);
    const response = await fetch("/api/models/load", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(loadPayload), signal:controller.signal
    });
    const result = await response.json();
    if (controller !== active) return;
    if (!response.ok || result.model !== id || result.status !== "ready")
      throw new Error(result.error?.message || "@could_not_confirm_model_startup");
    respondingModel = id;
    loadState.className = "ready";
    showMode(id, result.prefill_mode);
    setLabel(loadState,mode === "fast" && result.prefill_mode !== "fast" ? "@fastUnavailable" : "@gpu_load_complete");
  } catch (error) {
    if (controller !== active) return;
    model.value = "";
    loadState.className = controller.signal.aborted ? "note" : "error";
    if (controller.signal.aborted) {
      setLabel(loadState,"@loading_stopped");
    } else {
      setLabel(loadState,"@load_failed_select_the_model_again");
      loadState.append(" ",uiText(guide(error.message))," ",error.message);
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

function userContent(text, images) {
  if (!images || !images.length) return text;
  const parts = [];
  for (const img of images) parts.push({ type: "image_url", image_url: { url: img.dataUrl } });
  if (text) parts.push({ type: "text", text });
  return parts;
}
function requestFor(question, images = []) {
  const messages = [];
  if (settings.system.trim()) messages.push({role:"system",content:settings.system});
  for (const turn of turns) {
    if (!turn.complete || !turn.body.trim()) continue;
    messages.push({role:"user",content:userContent(turn.question, turn.images)});
    const answer = {role:"assistant",content:turn.body};
    if (turn.thought) answer.reasoning_content = turn.thought;
    messages.push(answer);
  }
  messages.push({role:"user",content:userContent(question, images)});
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
  if(!$("onboarding").hidden && !turns.length)return;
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
  updateModeButton();
  updateVisionBadge();
  submit.disabled = !active && ((!input.value.trim() && !pendingAttachments.length) || !model.value);
  submit.classList.toggle("running", !!active);
  submit.replaceChildren(icon(active ? "square" : "send"));
  labelButton(submit,loading ? "@cancel_loading" : active ? "@stop_generation" : "@send");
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

function addTurn(question, images = []) {
  const card = el("article","turn");
  const author = el("div","author",""), controls = el("div","buttons");
  const userActions = el("div","user-actions");
  const details = el("details"), summary = el("summary"), reasoning = el("div");
  const status = el("div","busy");
  setLabel(status,respondingModel === model.value ? "@waiting_for_a_response" : "@loading_or_switching_models");
  status.setAttribute("role","status");
  const answer = el("div","answer"), metrics = el("div","metrics"), meta = el("div","meta");
  author.append(icon("brand"),"OmegaHIP",el("span","",model.value));
  details.append(summary,reasoning);
  details.hidden = meta.hidden = true;
  meta.append(metrics,controls);
  const userBubble = el("div","user");
  if (images && images.length) {
    const gallery = el("div","user-images");
    for (const img of images) {
      const pic = document.createElement("img");
      pic.className = "user-thumb";
      pic.src = img.dataUrl;
      pic.alt = img.name || "image";
      pic.title = img.name || "";
      pic.onclick = () => pic.classList.toggle("expanded");
      gallery.append(pic);
    }
    userBubble.append(gallery);
  }
  if (question) {
    userBubble.append(el("div","user-text",question));
  }
  card.append(userBubble,userActions,author,details,answer,status,meta);
  historyView.append(card);
  const turn = {card,question,images:images || [],body:"",complete:false,controls,userActions,answer,metrics,status};
  turns.push(turn);
  let lastBody = "", open = false;
  turn.render = () => {
    details.hidden = !turn.thought && !turn.thinking;
    if (!details.hidden) {
      setLabel(summary,turn.thinking ? "@thinking_alt" : "@reasoning");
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
  t.userActions.append(action("pen","@edit_prompt",() => edit(t,false),true));
  if (t.complete && t.body) t.controls.append(action("pen","@edit_response",() => edit(t,true)));
  t.controls.append(action("redo","@regenerate",() => generate(t.question,true,t.images || []),true));
}

function edit(turn, answer) {
  editing = {turn,answer};
  setLabel($("editTitle"),answer ? "@edit_response" : "@edit_prompt");
  $("revision").value = answer ? turn.body : turn.question;
  setLabel($("saveEdit"),answer ? "@save" : "@edit_and_send");
  $("editor").showModal();
}
$("cancelEdit").onclick = () => $("editor").close();
$("editForm").onsubmit = event => {
  event.preventDefault();
  const {turn,answer} = editing;
  const value = $("revision").value.trim();
  if (!value) return;
  $("editor").close();
  if (!answer) return generate(value,true,turn.images || []);
  turn.body = value;
  turn.thought = "";
  turn.render();
  turn.status.hidden = true;
  setLabel(turn.metrics,"@edited");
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
    speed.append(icon("speed"),uiText(rate == null ? "@approx" : "", (rate ?? n/seconds).toFixed(1) + " tok/s"));
    bind(speed,"title",rate == null ? "@estimated_output_tokens_per_second_over_the" : "@server_measured_decode_speed");
    items.append(speed);
  }
  const ttft = el("span","","TTFT " + (turn.first == null ? "—" : Math.round(turn.first) + " ms"));
  bind(ttft,"title","@time_to_first_visible_text_excluding_reasoning");
  items.append(ttft,el("span","","E2E " + seconds.toFixed(2) + " s"));
  for (const [key,value] of [["@input",prompt],["@output",n],["@reused",cached]]) {
    if (value != null) {
      const item = el("span");
      setLabel(item,key," " + value);
      items.append(item);
    }
  }
}

async function generate(question, replace = false, images = []) {
  if (active || !model.value || (!question.trim() && !images.length)) return;
  const controller = new AbortController();
  active = controller;
  if (replace) turns.pop().card.remove();
  lastActions();
  const request = requestFor(question, images);
  const turn = addTurn(question, images);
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
        setLabel(turn.status,"@waiting_for_a_response");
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
    failure = error instanceof TypeError ? "@connection_lost_check_the_server_and_regenerate"
      : error instanceof SyntaxError ? "@could_not_read_the_response_try_regenerating" : error.message;
  } finally {
    cancelAnimationFrame(frameId);
    if (active !== controller) return;
    active = null;
    turn.ended = true;
    turn.elapsed = performance.now() - start;
    update(true);
    turn.render();
    const stopped = controller.signal.aborted;
    const note = stopped ? "@generation_stopped" : failure || (turn.finish === "length"
      ? "@output_limit_reached" : !turn.body.trim() ? "@no_response_text" : "");
    turn.status.hidden = !note;
    turn.status.className = failure && !stopped ? "error" : "note";
    setLabel(turn.status,note,stopped ? "" : detail);
    showMetrics(turn);
    lastActions();
    syncControls();
    saveCurrentChat();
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
  setLabel(loadState,guide(error.message)," "+error.message);
}
for (const [button,path] of [["unload","models/unload"],["shutdown","system/shutdown"]]) {
  $(button).onclick = async () => {
    if (!confirm($(button).textContent+"\n"+tr("@this_also_stops_external_requests_continue"))) return;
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
      setLabel(loadState,button==="shutdown" ? "@shutdown_requested" : "@model_unloaded");
      if (button==="shutdown") {
        preload = false;
        $("status").className = "";
        setLabel($("connection"),"@disconnected");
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
  if ((input.value.trim() || pendingAttachments.length) && model.value) {
    let question = input.value;
    const textAtts = pendingAttachments.filter(a => !a.isImage);
    const imgAtts = pendingAttachments.filter(a => a.isImage);
    if (textAtts.length) {
      const blocks = textAtts.map(a => "```" + a.lang + "\n// " + a.name + "\n" + a.text + "\n```").join("\n\n");
      question = blocks + (question.trim() ? "\n\n" + question : "");
    }
    if (pendingAttachments.length) {
      pendingAttachments.length = 0;
      renderAttachments();
    }
    input.value = "";
    generate(question, false, imgAtts);
  }
};
submit.formNoValidate = true;
$("newChat").onclick = () => {
  active?.abort();
  active = null;
  currentChatId = null;
  turns.length = 0;
  editing = null;
  pendingAttachments.length = 0;
  renderAttachments();
  historyView.replaceChildren();
  input.value = "";
  follow = true;
  resizeInput();
  renderChatList();
  input.focus();
};

async function loadModels() {
  $("notice").hidden = true;
  $("status").className = "";
  setLabel($("connection"),"@connecting_alt");
  try {
    const response = await fetch("/v1/models",{cache:"no-store"});
    if (!response.ok) throw new Error();
    const {data,catalog:updated} = await response.json();
    catalog=updated;
    visionModels.clear();
    for (const m of data) {
      if (m.variant !== "fast" && m.info?.meta?.capabilities?.vision) visionModels.add(m.id);
    }
    // Built-in Web UI uses its Standard/Fast toggle button, so hide `-Fast` virtual aliases here.
    const ids = data.filter(m => m.variant !== "fast").map(m => m.id).filter(id => typeof id === "string" && id);
    if (!ids.length && !catalog) throw new Error();
    preload = response.headers.get("x-rocm-model-load") === "1";
    const options = ids.map(id => new Option(id,id));
    if (preload) {
      const placeholder = new Option("", "", true, true);
      setLabel(placeholder,"@select_a_model_in_omegahip");
      placeholder.disabled = true;
      options.unshift(placeholder);
    }
    model.replaceChildren(...options);
    renderCatalog();
    $("status").className = "ready";
    setLabel($("connection"),"@connected");
  } catch {
    model.replaceChildren(new Option("",""));
    setLabel(model.options[0],"@disconnected");
    setLabel($("connection"),"@disconnected");
    setLabel($("notice").firstElementChild,"@cannot_fetch_the_model_list_check_that");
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
  setLabel(diagStatus,model.value ? "" : "@select_a_model_first");
};
diag.oncancel=event=>{if($("closeDiagnostics").disabled)event.preventDefault()};
async function runCheck(bench){
  if(bench && !model.value)return setLabel(diagStatus,"@select_a_model_first");
  if(active)return setLabel(diagStatus,"@wait_for_loading_or_generation_to_finish");
  const report=$(bench?"benchReport":"doctorReport"), copy=$(bench?"copyBench":"copyDoctor");
  runningBench=bench;
  lockDialog(true);
  $("cancelBench").hidden=!bench;
  report.hidden=copy.disabled=true;
  setLabel(diagStatus,bench?"@preparing_model_warming_up_and_measuring":"@running_diagnostics");
  try{
    const r=await fetch(bench?"/api/system/bench":"/api/system/doctor",bench?{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model:model.value,tokens:64})
    }:{cache:"no-store"});
    const result=await r.json();
    if(!r.ok || !result.markdown)throw new Error(result.error?.message||r.statusText);
    if(!bench && result.hip_setup) {
      const info=result.hip_setup;
      setLabel($("setupState"),info.local?"@localOffer":"@amdOffer",amdDetails(info.amd));
    }
    report.textContent=result.markdown;
    if (bench && result.prefill_mode) {
      report.prepend(uiText("@prefillMode"," · "),
        uiText(result.prefill_mode === "fast" ? "@prefillFast" : "@prefillStandard","\n\n"));
    }
    report.hidden=copy.disabled=copy.hidden=false;
    setLabel(diagStatus,"@complete");
  }catch(e){
    if(e.message==="Benchmark cancelled")setLabel(diagStatus,"@benchmark_cancelled");
    else setLabel(diagStatus,guide(e.message)," "+e.message);
  }finally{
    runningBench=false;
    $("cancelBench").hidden=true;
    lockDialog(false);
  }
}
$("doctor").onclick=()=>runCheck(false);
$("bench").onclick=()=>runCheck(true);
$("cancelBench").onclick=()=>manage("system/bench/cancel").catch(()=>setLabel(diagStatus,"@operation_failed"));
for(const [button,report] of [["copyBench","benchReport"],["copyDoctor","doctorReport"]]){
  $(button).onclick=async()=>{
    try{await navigator.clipboard.writeText($(report).textContent);setLabel(diagStatus,"@copied");}
    catch{setLabel(diagStatus,"@could_not_copy");}
  };
}
function guide(reason) {
  if (/sha-256|archive/i.test(reason)) return "@hashError";
  if (/download/i.test(reason)) return "@netError";
  if (/different dll/i.test(reason)) return "@conflict";
  if (/hip sdk/i.test(reason)) return "@sdk";
  if (/vram|out of memory|alloc/i.test(reason)) return "@vramHint";
  if (/shard|split|0000[12]-of/i.test(reason)) return "@shardHint";
  if (/port .*occupied|in use/i.test(reason)) return "@portHint";
  if (/busy|running/i.test(reason)) return "@busyHint";
  if (/failed to fetch|offline/i.test(reason)) return "@offline";
  if (/permission|stage files/i.test(reason)) return "@setupFail";
  return "@dllHint";
}
$("help").onclick=()=>$("openDiagnostics").click();
function lockDialog(value) {
  for (const id of ["doctor","bench","closeDiagnostics","copyHip","downloadHip","getDll","detectHip","skipInkling"]) $(id).disabled=value;
}
function amdDetails(pkg){
  return pkg?"\n"+pkg.url+"\n"+Math.ceil(pkg.bytes/1e6)+" MB · "+pkg.files.map(f=>f.name).join(", "):"";
}
async function setup(operation) {
  lockDialog(true);
  const note=$("setupState");
  const amd=operation==="downloadHip";
  const local=operation!=="getDll"&&!amd;
  const options={offline:local,download_hip:amd,hip_only:amd,managed_only:operation==="getDll",skip_inkling:$("skipInkling").checked};
  let done=false;
  async function observe(){
    const stages={download:"@downloadStage",verify:"@verifyStage",extract:"@extractStage",install:"@placeStage"};
    while(!done){
      try{
        const r=await fetch("/api/system/setup/progress",{cache:"no-store",signal:AbortSignal.timeout(2500)});
        const {stage}=await r.json();
        if(!done && Object.hasOwn(stages,stage))setLabel(note,stages[stage]);
      }catch{ /* The apply response is authoritative. */ }
      await new Promise(resolve=>setTimeout(resolve,180));
    }
  }
  async function post(apply) {
    const response=await fetch("/api/system/setup",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({...options,apply,confirm:apply})});
    const data=await response.json();
    if(!response.ok) throw new Error(data.error?.message||response.statusText);
    return data;
  }
  try {
    $("sdk").hidden=true;
    setLabel(note,"@searching");
    const plan=await post(false);
    if(plan.conflicts.length) return setLabel(note,"@conflict"," "+plan.conflicts.join(", "));
    if(local&&!plan.hip_found){
      const url=new URL(plan.sdk_url);
      if(url.protocol==="https:" && url.hostname==="rocm.docs.amd.com"){
        $("sdk").href=url.href;
        $("sdk").hidden=false;
      }
      const offer=await (await fetch("/api/system/setup",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({hip_only:true})})).json();
      return setLabel(note,"@sdk",amdDetails(offer.amd));
    }
    if(!plan.files.length) return setLabel(note,"@setupDone");
    const list=amd?amdDetails(plan.amd):"\n"+plan.files.join(", ");
    setLabel(note,amd?"@amdButton":local?"@copyHip":"@getDll",list);
    if(operation==="detectHip"||!confirm(tr(amd?"@amdConfirm":local?"@approveHip":"@approveNet")+list))return;
    setLabel(note,local?"@copying":"@downloading");
    if(amd)options.amd_sha256=plan.amd.sha256;
    const applying=post(true);
    if(!local)void observe();
    await applying;
    setLabel(note,"@setupDone");
  } catch(e) {setLabel(note,guide(e.message));}
  finally {done=true;lockDialog(false);}
}
for(const id of ["detectHip","copyHip","downloadHip","getDll"]) $(id).onclick=()=>setup(id);

const statusFetch=window.fetch.bind(window);
let snapshot=null, misses=0, previous="";
const phases={idle:"@idle",starting:"@starting",loading:"@loading",checking:"@checking",
  ready:"@ready",stopping:"@stopping",error:"@error",offline:"@offline"};
function drawStatus(s) {
  const format=n=>Number.isFinite(n)?n.toFixed(1):"—";
  const sys=s.system||{}, last=s.last;
  if (s.version && $("appVersion")) $("appVersion").textContent = "v" + s.version;
  $("runtimeState").dataset.state=s.state;
  setLabel($("runtimeState"),phases[s.state],s.model?" · "+s.model:"");
  if (!loading) showMode(s.model, s.state === "ready" ? s.prefill_mode : null);
  $("device").textContent=s.gpu?.name||"";
  $("memory").textContent=sys.ram_bytes?tr("@memory",{
    used:format((s.vram_mib??NaN)/1024),total:format(s.gpu?.vram_bytes/2**30),
    ram:format((sys.ram_bytes-sys.available_ram_bytes)/2**30),max:format(sys.ram_bytes/2**30)}):"";
  $("draft").textContent=s.mtp!=null?tr(s.mtp?"@mtp":"@noMtp"):s.dflash2==null?"":tr(s.dflash2?"@draft":"@noDraft");
  $("rates").textContent=last?tr("@speeds",{p:format(last.prefill),d:format(last.decode),t:format(last.ttft)}):"";
  $("context").textContent=s.context?tr("@context",{used:last?.used||0,limit:s.context}):"";
}
function reconcile(s) {
  snapshot=s;
  drawStatus(s);
  if(active)return;
  if(s.catalog && catalog?.revision!==s.catalog.revision){
    previous=null;
    loadModels().then(()=>{if(catalog?.revision===snapshot?.catalog?.revision)reconcile(snapshot)});
    return;
  }
  const current=s.state+"|"+s.model;
  if(current===previous)return;
  previous=current;
  if(s.state==="offline"){
    model.value="";
    $("status").className="";
    setLabel($("connection"),"@disconnected");
    setLabel($("notice").firstElementChild,"@offline");
    $("notice").hidden=false;
    model.disabled=submit.disabled=true;
    return;
  }
  if(!preload)return;
  // Assign without dispatching change. Only explicit selections request a load.
  if(s.state==="ready"||s.state==="idle"||s.state==="error"||s.model){
    model.value=s.state==="error"?"":s.model||"";
    respondingModel=s.state==="ready"?s.model:null;
    if(s.model)describe(s.fitness||fitness(s.model));
    else describe(null);
    $("think").setAttribute("aria-pressed",String(thinkingByModel.get(model.value)??false));
    if(s.state==="ready"){
      loadState.hidden=false;
      loadState.className="ready";
      setLabel(loadState,"@gpu_load_complete");
    }else if(s.state==="error"){
      loadState.hidden=false;
      loadState.className="error";
      setLabel(loadState,"@dllHint");
    }else if(loadState.className==="ready")loadState.hidden=true;
    syncControls();
  }
}
async function poll(){
  try{
    const response=await statusFetch("/api/status",{cache:"no-store",signal:AbortSignal.timeout(4500)});
    if(response.status===404)return;
    if(!response.ok)throw new Error();
    const s=await response.json();
    if(!Object.hasOwn(phases,s.state))return;
    if(misses>=2)await loadModels();
    misses=0;
    reconcile(s);
  }catch{
    if(++misses>=2)reconcile({state:"offline"});
  }
  setTimeout(poll,700);
}
parameters();
let catalog;
const visionModels = new Set();
function updateVisionBadge() {
  const badge = $("visionBadge");
  if (badge) badge.hidden = !(model.value && visionModels.has(model.value));
}
const fitness=id=>catalog?.models.find(row=>row.id===id)?.fitness;
const gib=n=>n?(n/2**30).toFixed(2):"—";
const fitLabels={recommended:"@fitOK",fits_reduced:"@fitReduced",insufficient_vram:"@fitLow",unknown:"@fitCheck"};
function describe(p) {
  const parts=[];
  if(p?.required_bytes){
    parts.push(tr(fitLabels[p.status]),tr("@fitWhy",{n:gib(p.required_bytes),v:gib(p.vram_bytes)}));
    if(p.status==="insufficient_vram")parts.push(tr("@fitTry"));
    else if(p.compact||p.adjustments.length){
      parts.push(tr("@fitLimited"));
      for(const a of p.adjustments)parts.push(tr(({mtp_off:"@noMtp",dflash_off:"@noDraft",batch32:"@fitBatch",cache_one:"@fitCache",context_limit:"@fitCtx"})[a],{n:p.context}));
    }
    if(p.ram_warning)parts.push(tr("@fitRAM"));
  }
  $("fitNote").textContent=parts.join(" · ");
}
function renderCatalog(){
  if(!catalog)return;
  $("scanModels").hidden=false;
  for(const option of model.options){
    const p=fitness(option.value);
    if(!p)continue;
    const labels=[option.value];
    if(p.status!=="recommended")labels.push(tr(fitLabels[p.status]));
    if(p.architecture==="qwen4exp")labels.push(tr("@fitMtp"));
    if(catalog.models.find(m=>m.id===option.value)?.paired)labels.push(tr("@fitPaired"));
    if(visionModels.has(option.value))labels.push(tr("@fitVision"));
    if(p.ram_warning)labels.push(tr("@fitRAMShort"));
    option.textContent=labels.join(" · ");
  }
  updateVisionBadge();
  describe(fitness(model.value));
  $("missingFiles").hidden=!catalog.missing.length;
  $("missingFiles").replaceChildren(...catalog.missing.map(name=>el("div","",tr("@fitMissing")+" · "+name)));
  $("onboarding").hidden=catalog.models.some(m=>["recommended","fits_reduced"].includes(m.fitness.status));
  const g=catalog.gpu, large=g.tier==="24+";
  const ram=catalog.system;
  const warn=ram.ram_bytes && (ram.ram_bytes<=32*2**30 || ram.available_ram_bytes<8*2**30);
  $("fitEnv").textContent=tr("@fitEnv",{gpu:g.name||"—",v:gib(g.vram_bytes),r:gib(ram.ram_bytes)})+(warn?" · "+tr("@fitRAM"):"");
  $("fitAdvice").textContent=tr(!g.tier?"@fitUnknown":large?"@fitSteps":"@fitSmall",{n:Math.max(0,Math.round(g.vram_bytes/2**30)-3)});
  const card=$("liteCard"), pick=g.suggestion;
  card.hidden=!pick;
  card.replaceChildren();
  if(pick){
    $("fitAdvice").textContent=tr("@liteNotice");
    const a=el("a","",pick.name+" · "+pick.quant+" · 5.68 GB");
    a.href=pick.url;
    a.target="_blank";
    a.rel="noopener noreferrer";
    const copy=el("button","",tr("@fitCopy"));
    copy.onclick=async()=>{
      try{await navigator.clipboard.writeText(pick.command);setLabel(copy,"@copied")}
      catch{setLabel(copy,"@could_not_copy")}
    };
    card.append(a,el("p","",tr("@liteInfo")),copy);
  }
  const sources=$("sources");
  sources.replaceChildren();
  for(const [name,quant,owner] of [
    ["Qwen4-35B-A3B","UD-IQ3_XXS"],["Qwen3.8-27B","UD-Q4_K_M"],["Qwen3.8-27B-DFlash2","Q4_K_M","incoai"],
    ["Qwen3.6-35B-A3B","UD-Q4_K_XL"],["Inkling-2-Mini","UD-Q4_K_M"],["Inkling-2-Mini-DFlash2","Draft-Q8_0","maternion"]]){
    if(!large)continue;
    const repo=(owner||"unsloth")+"/"+name+"-GGUF";
    const row=el("div"), link=el("a","",name+(large?" · "+quant:""));
    link.href="https://huggingface.co/"+repo;
    link.target="_blank";
    link.rel="noopener noreferrer";
    row.append(link);
    if(large){
      const copy=el("button","",tr("@fitCopy"));
      copy.onclick=async()=>{
        const pattern=name.startsWith("Qwen4")?quant+"/"+name+"-"+quant+"-0000*-of-00002.gguf":name+"-"+quant+".gguf";
        try{await navigator.clipboard.writeText('hf download '+repo+' --include "' +pattern+ '" --local-dir models');setLabel(copy,"@copied")}
        catch{setLabel(copy,"@could_not_copy")}
      };
      row.append(copy);
    }
    sources.append(row);
  }
}
$("scanModels").onclick=$("scanAgain").onclick=async()=>{
  setLabel($("scanNote"),"@fitBusy");
  try{
    await manage("models/rescan");
    previous=null;
    await loadModels();
    setLabel($("scanNote"),"@fitDone");
  }catch{setLabel($("scanNote"),"@fitFail")}
};
// --- Phase 10-C: Text/Code D&D Attachments + IndexedDB Conversation History ---
const pendingAttachments = [];
const TEXT_EXTS = new Set(["txt","md","rs","py","js","ts","tsx","jsx","json","csv","log","c","cpp","cc","h","hpp","hip","ps1","sh","toml","yaml","yml","html","css","xml","sql","go","java","kt","rb","php","ini","cfg"]);
const IMAGE_EXTS = new Set(["png","jpg","jpeg","webp","bmp","gif"]);
function renderAttachments() {
  const box = $("attachments");
  if (!box) return;
  box.hidden = !pendingAttachments.length;
  box.replaceChildren(...pendingAttachments.map((a, idx) => {
    const chip = el("span", "attChip");
    if (a.isImage) {
      const thumb = document.createElement("img");
      thumb.src = a.dataUrl;
      thumb.alt = a.name;
      chip.append(thumb, el("span", "", `${a.name} (${a.meta})`));
    } else {
      const estTok = Math.max(1, Math.round(a.text.length / 3.5));
      const tag = a.meta ? `${a.meta} · ` : "";
      const trunc = a.truncated ? " · ⚠ truncated" : "";
      chip.append(el("span", "", `${a.name} (${tag}~${estTok.toLocaleString()} tok${trunc})`));
    }
    const rm = el("button", "", "×");
    rm.type = "button";
    rm.onclick = () => { pendingAttachments.splice(idx, 1); renderAttachments(); syncControls(); };
    chip.append(rm);
    return chip;
  }));
}
function readAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result || ""));
    r.onerror = () => reject(r.error);
    r.readAsDataURL(file);
  });
}
function transcodeDataUrl(dataUrl, maxSide = 320, quality = 0.72) {
  return new Promise(resolve => {
    if (typeof Image === "undefined" || typeof document === "undefined") return resolve(dataUrl);
    const img = new Image();
    img.onload = () => {
      try {
        const w = img.naturalWidth || img.width;
        const h = img.naturalHeight || img.height;
        if (!w || !h) return resolve(dataUrl);
        const scale = Math.min(1, maxSide / Math.max(w, h));
        const cw = Math.max(1, Math.round(w * scale));
        const ch = Math.max(1, Math.round(h * scale));
        const canvas = document.createElement("canvas");
        canvas.width = cw;
        canvas.height = ch;
        const ctx = canvas.getContext("2d");
        if (!ctx) return resolve(dataUrl);
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, cw, ch);
        ctx.drawImage(img, 0, 0, cw, ch);
        const out = canvas.toDataURL("image/jpeg", quality);
        resolve(out && out.length < dataUrl.length ? out : dataUrl);
      } catch { resolve(dataUrl); }
    };
    img.onerror = () => resolve(dataUrl);
    img.src = dataUrl;
  });
}
async function ingestFiles(fileList) {
  const docApi = typeof OmegaDocExtract !== "undefined" ? OmegaDocExtract : null;
  for (const file of fileList) {
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (file.type.startsWith("image/") || IMAGE_EXTS.has(ext)) {
      if (file.size > 20 * 1024 * 1024) {
        setLabel(loadState, "@attach_rejected");
        loadState.className = "error";
        loadState.hidden = false;
        continue;
      }
      const dataUrl = await readAsDataUrl(file);
      const kb = Math.max(1, Math.round(file.size / 1024));
      pendingAttachments.push({ name: file.name || "pasted.png", isImage: true, dataUrl, meta: `${kb} KB`, text: "" });
      continue;
    }
    if (docApi && docApi.DOC_EXTS.has(ext)) {
      if (file.size > docApi.MAX_DOC_BYTES) {
        setLabel(loadState, "@attach_rejected");
        loadState.className = "error";
        loadState.hidden = false;
        continue;
      }
      try {
        const res = await docApi.extractDocument(file.name, await file.arrayBuffer());
        if (res.scannedImages && res.scannedImages.length) {
          if (model.value && !visionModels.has(model.value)) {
            setLabel(loadState, "@attach_pdf_vision_needed");
            loadState.className = "error";
            loadState.hidden = false;
            continue;
          }
          for (const pageImg of res.scannedImages) {
            const finalUrl = pageImg.dataUrl.startsWith("data:image/bmp;") && pageImg.bytes > 512 * 1024
              ? await transcodeDataUrl(pageImg.dataUrl, 2048, 0.88)
              : pageImg.dataUrl;
            pendingAttachments.push({
              name: pageImg.name,
              isImage: true,
              dataUrl: finalUrl,
              meta: pageImg.meta,
              text: ""
            });
          }
          loadState.hidden = false;
          loadState.className = "ready";
          loadState.textContent = tr("@attach_pdf_scanned_ocr", { n: String(res.scannedImages.length) });
          continue;
        }
        if (res.error === "no_text" || !res.text.trim()) {
          setLabel(loadState, "@attach_pdf_no_text");
          loadState.className = "error";
          loadState.hidden = false;
          continue;
        }
        pendingAttachments.push({ name: file.name, lang: ext === "xlsx" || ext === "docx" ? "markdown" : "text", text: res.text, meta: res.meta, truncated: !!res.truncated });
      } catch {
        setLabel(loadState, "@attach_doc_failed");
        loadState.className = "error";
        loadState.hidden = false;
      }
      continue;
    }
    if (file.size > 2 * 1024 * 1024 || (!TEXT_EXTS.has(ext) && !file.type.startsWith("text/"))) {
      setLabel(loadState, "@attach_rejected");
      loadState.className = "error";
      loadState.hidden = false;
      continue;
    }
    const text = await file.text();
    if (text.includes("\0")) {
      setLabel(loadState, "@attach_rejected");
      loadState.className = "error";
      loadState.hidden = false;
      continue;
    }
    pendingAttachments.push({ name: file.name, lang: ext || "text", text, meta: "" });
  }
  renderAttachments();
  syncControls();
}
if ($("attach") && $("fileInput")) {
  $("attach").onclick = () => $("fileInput").click();
  $("fileInput").onchange = () => { if ($("fileInput").files.length) ingestFiles($("fileInput").files); $("fileInput").value = ""; };
  const comp = $("composer");
  comp.ondragover = e => { e.preventDefault(); comp.classList.add("dragover"); };
  comp.ondragleave = () => comp.classList.remove("dragover");
  comp.ondrop = e => { e.preventDefault(); comp.classList.remove("dragover"); if (e.dataTransfer?.files?.length) ingestFiles(e.dataTransfer.files); };
  input.onpaste = e => {
    const items = [...(e.clipboardData?.items || [])].filter(it => it.type?.startsWith("image/"));
    if (items.length) {
      e.preventDefault();
      const files = items.map(it => it.getAsFile()).filter(Boolean);
      if (files.length) ingestFiles(files);
    }
  };
}

let currentChatId = null;
let savedChats = [];
const DB_NAME = "omegahip.chats.v1";
const STORE_NAME = "chats";
function openChatDb() {
  if (typeof indexedDB === "undefined") return Promise.resolve(null);
  return new Promise(resolve => {
    try {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains(STORE_NAME)) {
          req.result.createObjectStore(STORE_NAME, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch { resolve(null); }
  });
}
async function loadSavedChats() {
  const db = await openChatDb();
  if (!db) return;
  savedChats = await new Promise(resolve => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const req = tx.objectStore(STORE_NAME).getAll();
    req.onsuccess = () => resolve((req.result || []).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0)));
    req.onerror = () => resolve([]);
  });
  renderChatList();
}
async function saveCurrentChat() {
  const valid = [];
  for (const t of turns) {
    if (!t.complete && !t.body.trim()) continue;
    const savedImgs = [];
    for (const img of (t.images || [])) {
      if (!img.thumbDataUrl && img.dataUrl && img.dataUrl.length > 48 * 1024) {
        img.thumbDataUrl = await transcodeDataUrl(img.dataUrl, 320, 0.72);
      }
      savedImgs.push({ name: img.name || "image", dataUrl: img.thumbDataUrl || img.dataUrl });
    }
    valid.push({
      question: t.question,
      images: savedImgs,
      body: t.body, thought: t.thought || "", complete: !!t.complete
    });
  }
  if (!valid.length) return;
  if (!currentChatId) currentChatId = "chat-" + Date.now() + "-" + Math.random().toString(36).slice(2, 7);
  const title = valid[0].question.replace(/\s+/g, " ").trim().slice(0, 48) || valid[0].images?.[0]?.name || "Chat";
  const record = { id: currentChatId, title, model: model.value || "", updatedAt: Date.now(), turns: valid };
  const idx = savedChats.findIndex(c => c.id === currentChatId);
  if (idx >= 0) savedChats[idx] = record; else savedChats.unshift(record);
  savedChats.sort((a, b) => b.updatedAt - a.updatedAt);
  renderChatList();
  const db = await openChatDb();
  if (db) {
    try {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(record);
    } catch {}
  }
}
async function deleteSavedChat(id) {
  savedChats = savedChats.filter(c => c.id !== id);
  if (currentChatId === id) currentChatId = null;
  renderChatList();
  const db = await openChatDb();
  if (db) {
    try {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).delete(id);
    } catch {}
  }
}
function openSavedChat(rec) {
  if (active) return;
  currentChatId = rec.id;
  turns.length = 0;
  editing = null;
  historyView.replaceChildren();
  for (const item of rec.turns) {
    const t = addTurn(item.question, item.images || []);
    t.body = item.body || "";
    t.thought = item.thought || "";
    t.complete = item.complete !== false;
    t.ended = true;
    t.render();
  }
  lastActions();
  syncControls();
  renderChatList();
  scrollEnd();
}
function renderChatList() {
  const list = $("chatList");
  if (!list) return;
  const q = ($("chatSearch")?.value || "").trim().toLowerCase();
  const filtered = savedChats.filter(c => !q || c.title.toLowerCase().includes(q) || c.turns.some(t => t.question.toLowerCase().includes(q)));
  if (!filtered.length) {
    list.replaceChildren(el("div", "note", tr("@no_saved_chats")));
    return;
  }
  list.replaceChildren(...filtered.map(c => {
    const row = el("div", "chatItem" + (c.id === currentChatId ? " active" : ""));
    row.setAttribute("role", "listitem");
    const title = el("span", "title", c.title);
    row.onclick = () => openSavedChat(c);
    const del = el("button", "del");
    del.type = "button";
    labelButton(del, "@delete_chat");
    del.append(icon("trash"));
    del.onclick = e => { e.stopPropagation(); deleteSavedChat(c.id); };
    row.append(title, del);
    return row;
  }));
}
if ($("toggleHistory") && $("sidebar")) {
  const setOpen = open => {
    document.body.classList.toggle("sidebar-open", open);
    $("sidebar").setAttribute("aria-hidden", String(!open));
    $("sidebar").inert = !open;
    $("toggleHistory").setAttribute("aria-expanded", String(open));
  };
  $("toggleHistory").onclick = () => setOpen(!document.body.classList.contains("sidebar-open"));
  if ($("closeSidebar")) $("closeSidebar").onclick = () => setOpen(false);
  if ($("chatSearch")) $("chatSearch").oninput = renderChatList;
  const downloadBlob = (name, mime, text) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: mime }));
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  if ($("exportMd")) $("exportMd").onclick = () => {
    if (!turns.length) return;
    const md = turns.map(t => `## User\n\n${t.question}\n\n## Assistant\n\n${t.body}`).join("\n\n---\n\n");
    downloadBlob("omegahip-chat.md", "text/markdown;charset=utf-8", md);
  };
  if ($("exportJson")) $("exportJson").onclick = () => {
    downloadBlob("omegahip-chats.json", "application/json;charset=utf-8", JSON.stringify(savedChats, null, 2));
  };
  if ($("importJson") && $("importFile")) {
    $("importJson").onclick = () => $("importFile").click();
    $("importFile").onchange = async () => {
      const file = $("importFile").files[0];
      $("importFile").value = "";
      if (!file) return;
      try {
        const arr = JSON.parse(await file.text());
        if (!Array.isArray(arr)) return;
        const db = await openChatDb();
        for (const item of arr) {
          if (item && typeof item.id === "string" && Array.isArray(item.turns)) {
            const idx = savedChats.findIndex(c => c.id === item.id);
            if (idx >= 0) savedChats[idx] = item; else savedChats.push(item);
            if (db) { try { db.transaction(STORE_NAME, "readwrite").objectStore(STORE_NAME).put(item); } catch {} }
          }
        }
        savedChats.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
        renderChatList();
      } catch {}
    };
  }
}
loadSavedChats();
loadModels().then(poll);

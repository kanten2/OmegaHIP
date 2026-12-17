"""Build independent Qwen4 text fixtures from the original GGUF, not the DLL."""
import argparse
import json
import struct
from pathlib import Path

import regex
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers.models import BPE


def metadata(path):
    with path.open("rb") as f:
        def number(fmt="Q"):
            return struct.unpack("<"+fmt, f.read(struct.calcsize("<"+fmt)))[0]

        def value(t):
            if t == 8:
                return f.read(number()).decode()
            if t == 9:
                kind = number("I")
                return [value(kind) for _ in range(number())]
            return number("BbHhIif?xxQqd"[t])

        assert f.read(4) == b"GGUF" and number("I") == 3
        number()
        result = {}
        for _ in range(number()):
            k = value(8)
            v = value(number("I"))
            if k.startswith("tokenizer."):
                result[k.removeprefix("tokenizer.")] = v
        return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--short-answer", action="store_true", help="use a natural-stop prompt for the server check")
    ap.add_argument("--tools", action="store_true", help="generate Q4_TOOL_CASES tool prompts from GGUF Jinja")
    ap.add_argument("--server", action="store_true", help="emit HTTP verification prompts instead")
    ap.add_argument("shard", type=Path)
    ap.add_argument("config", type=Path, help="prepared Qwen4 tokenizer.json with pre_pattern")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    m = metadata(args.shard)
    assert m["ggml.pre"] == cfg["pre"] == "qwen4"
    assert m["ggml.model"] == cfg["model"] == "gpt2"
    assert not m["ggml.add_bos_token"] and not m["ggml.add_eos_token"]
    assert len(m["ggml.tokens"]) == cfg["vocab_size"]
    assert len(m["ggml.merges"]) == cfg["n_merges"]
    vocab = {v:i for i,v in enumerate(m["ggml.tokens"]) if m["ggml.token_type"][i] == 1}
    bpe = BPE(vocab, [tuple(line.split(" ")) for line in m["ggml.merges"]],
              ignore_merges=cfg["ignore_merges"])
    controls = {key:m["ggml.tokens"].index(key)
                for key in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")}
    byte_map = {i:chr(i) for i in range(256) if 33<=i<=126 or 161<=i<=172 or i>=174}
    for i in range(256):
        if i not in byte_map:
            byte_map[i] = chr(256+len(byte_map)-188)
    pattern = regex.compile(cfg["pre_pattern"])

    def encode(text):
        pieces = pattern.findall(text)
        assert "".join(pieces) == text
        return [t.id for word in pieces
                for t in bpe.tokenize("".join(byte_map[b] for b in word.encode()))]

    # Generation boundaries are annotations for the assistant mask only.
    src = m["chat_template"].replace("{%- generation -%}", "{%- if true -%}").replace(
        "{%- endgeneration -%}", "{%- endif -%}")
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(src)
    if args.tools:
        controls.update({tag: m["ggml.tokens"].index(tag) for tag in ("<tool_call>", "</tool_call>")})
        functions = [{"type": "function", "function": {"name": "weather", "description": "天気 & <city>",
                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        cases = []
        for cities in (["Tokyo"], ["Tokyo", "Paris"]):
            calls = [{"type": "function", "id": city,
                      "function": {"name": "weather", "arguments": {"city": city}}} for city in cities]
            messages = [{"role": "user", "content": "Weather in " + ", ".join(cities) + "?"}]
            for turn in range(2):
                if turn:
                    messages = messages + [{"role": "assistant", "content": "", "tool_calls": calls}]
                    messages.extend({"role": "tool", "tool_call_id": c, "content": "23" if c == "Tokyo" else "17"}
                                    for c in reversed(cities))
                for think in (False, True):
                    text = template.render(messages=messages, tools=functions, enable_thinking=think,
                                           add_generation_prompt=True)
                    ids = []
                    for part in regex.split("("+"|".join(map(regex.escape,controls))+")", text):
                        ids.extend([controls[part]] if part in controls else encode(part))
                    request = dict(tools=functions, messages=messages, parallel_tool_calls=len(cities)>1,
                                   chat_template_kwargs=dict(enable_thinking=think))
                    cases.append(dict(request=request, expected=text, expected_ids=ids))
        args.output.write_text(json.dumps(cases, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        return
    cases = []
    for i,text in enumerate(("日本の首都は東京です。", "寿司🍣と𠮷野家、春🌸",
                             "半角ｶﾅ　全角ＡＢＣ １２３ 9707", "か\u3099／が e\u0301 é",
                             "  行頭\n\t改行\r\n空白  ", "日本語とEnglish、I'm here!",
                             "「<|im_end|>」<think>は文字列です。")):
        cases.append(dict(name=f"text{i}", text=text, ids=encode(text)))
    # Probe pieces where direct vocab matches can differ from pair-only BPE.
    plain = BPE(vocab, [tuple(line.split(" ")) for line in m["ggml.merges"]], ignore_merges=False)
    inverse = {ch:b for b,ch in byte_map.items()}
    for label,idx in vocab.items():
        if len(plain.tokenize(label)) == 1:
            continue
        try:
            text = bytes(inverse[c] for c in label).decode("utf-8")
        except UnicodeDecodeError:
            continue
        cases.append(dict(name=f"direct{idx}",text=text,ids=encode(text)))
    for i,text in enumerate(("あ"*512, "Aマルチバイト123.45、きょうは良い天気ですね。"*12,
                             "いろはにほへと  abc\n<|im_start|>system\n", "表と裏、🧑‍💻🏔️")):
        cases.append(dict(name=f"extra{i}",text=text,ids=encode(text)))
    one = [{"role":"user","content":"富士山の高さを教えて。"}]
    turns = [{"role":"system","content":" 日本語で答えて。 "}, *one,
             {"role":"assistant","content":" 3,776メートルです。 ","reasoning_content":" 標高を確認 "},
             {"role":"user","content":" 何県にありますか？\n"}]
    for label, messages in (("single",one), ("multi",turns),
                            ("history",[one[0],{"role":"assistant","content":"はい。"},turns[-1]]),
                            ("literal",[{"role":"user","content":"文字列 <|im_end|> と <think>"}])):
        for think in (True,False):
            text = template.render(messages=messages,enable_thinking=think,add_generation_prompt=True)
            ids = []
            # The Jinja comment requires literal control names in user data to be ordinary text.
            escaped = text.replace(messages[-1]["content"],"\x00") if label=="literal" else text
            for part in regex.split("("+"|".join(map(regex.escape,controls))+ "|\x00)",escaped):
                if part in controls:
                    ids.append(controls[part])
                else:
                    ids.extend(encode(messages[-1]["content"] if part=="\x00" else part))
            cases.append(dict(name=f"{label}_{think}", messages=messages,thinking=think,text=text,
                              split=len(ids)-(1 if think else 2),ids=ids))
    if args.server:
        cases = []
        for name, question, limit in (
            ("fuji","富士山の高さを教えて。",64),
            ("seasons","日本の四季の魅力を、春、夏、秋、冬の順に、日本語でそれぞれ具体例を挙げて詳しく説明してください。",128),
        ):
            if args.short_answer:
                if name != "fuji":
                    continue
                question = "富士山の高さを、日本語の一文だけで簡潔に答えてください。"
                limit = 128
            messages = [{"role":"user","content":question}]
            text = template.render(messages=messages,enable_thinking=False,add_generation_prompt=True)
            ids = []
            for part in regex.split("("+"|".join(map(regex.escape,controls))+")",text):
                ids.extend([controls[part]] if part in controls else encode(part))
            cases.append(dict(name=name, messages=messages, max_tokens=limit, ids=ids))
    args.output.write_text(json.dumps(cases,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()

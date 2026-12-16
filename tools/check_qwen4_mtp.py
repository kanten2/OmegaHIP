"""Independent FP64 NextN first-two-row check (NumPy and llama.cpp gguf-py)."""
import argparse
import json
from pathlib import Path
import gguf
import numpy as np


def run(shard, tokens, trace, fp32_norm=False):
    r = gguf.GGUFReader(str(shard), "r")
    table = {t.name: t for t in r.tensors}
    rows = [dict(name=t.name, type=t.tensor_type.name, shape=t.shape.tolist(),
                 bytes=int(t.n_bytes), offset=int(t.data_offset))
            for t in r.tensors if t.name.startswith("blk.40.")]
    assert len(rows) == 30 and sum(t["bytes"] for t in rows) == 486792192
    result = dict(tensors=rows, shared=["token_embd.weight", "output.weight"], checks=[],
                  normalization="wave32" if fp32_norm else "fp64", tokens=tokens)
    if not trace and not tokens:
        return result
    eps = r.fields["qwen4exp.attention.layer_norm_rms_epsilon"].contents()
    base = r.fields["qwen4exp.rope.freq_base"].contents()
    if trace:
        ref = np.fromfile(trace, dtype="<f4").reshape(-1, 4*8192 + 2048 + 248320)
    else:
        if len(tokens)!=1:
            raise ValueError("Only BOS has a known zero carry without a target trace")
        ref = np.zeros((1,4*8192 + 2048 + 248320))
    assert len(ref) == len(tokens)

    def tensor(name):
        return table[("" if name in ("output","token_embd") else "blk.40.") + name + ".weight"]

    def weight(name, selection=slice(None)):
        t = tensor(name)
        return gguf.quants.dequantize(t.data[selection], t.tensor_type).astype(np.float64)

    def q8(x):
        a = x.astype(np.float32).reshape(-1, 32)
        d = np.abs(a).max(axis=1, keepdims=True) / 127
        y = np.divide(a, d, out=np.zeros_like(a), where=d!=0)
        return ((np.sign(y)*np.floor(abs(y)+.5))*d.astype(np.float16).astype(np.float64)).reshape(x.shape)

    def proj(name, x, selection=slice(None)):
        return q8(x) @ weight(name, selection).T

    def norm(x, name):
        if fp32_norm:
            return wave_norm(x, name).astype(float)
        return x * weight(name).reshape(-1, x.shape[-1]) / np.sqrt((x*x).mean(-1, keepdims=True)+eps)

    def wave_norm(x, name):
        # Reproduce FP32 float4 lane accumulation and the two Wave32 reductions.
        def reduce(a):
            while a.shape[-1] > 1:
                u,v = np.split(a,2,-1)
                a = u+v
            return a[...,0]
        raw = x.astype(np.float32)
        u,v,w,t = np.moveaxis(raw.reshape(len(x),-1,32,4),-1,0)
        sums = v*v
        for a in (u,w,t):
            sums = (a.astype(float)**2 + sums).astype(np.float32)
        mean = reduce(reduce(sums))/np.float32(x.shape[-1])
        inv = (1/np.sqrt((mean+np.float32(eps)).astype(float))).astype(np.float32)
        return raw*inv[:,None]*weight(name).reshape(-1,x.shape[-1]).astype(np.float32)

    def sigmoid(x):
        return 1/(1+np.exp(-x))

    def hc(x, name, head=False):
        a = norm(x, name+"_norm")
        low = proj(name+("_down" if head else "_down_inject"), a.flatten()) / 4
        gate = proj(name+"_up", low[:256]*sigmoid(low[:256])).reshape(4,-1)
        return (a*sigmoid(gate)).mean(0), 2*sigmoid(low[256:,None])

    keys, values = [], []
    for pos,(token,observed) in enumerate(zip(tokens,ref)):
        h,eh,att,ff,mix,logits = np.split(observed.astype(float),[8192,16384,24576,32768,34816])
        if pos == 0:
            assert not h.any()
        e = norm(weight("token_embd",slice(token,token+1)),"nextn.enorm")
        hidden = norm(h.reshape(4,-1),"nextn.hnorm")
        x = proj("nextn.eh_proj",np.hstack((e.repeat(4,0),hidden)))
        checks = {}

        def check(name, actual, expected):
            if not trace:
                checks[name] = dict(rms=float(np.sqrt(np.mean(actual**2))))
                return
            a = actual.ravel()
            delta = a-expected
            checks[name] = dict(relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(expected)),
                                max_abs=float(np.abs(delta).max()))
        check("eh",x,eh)
        if trace:
            emb = wave_norm(weight("token_embd",slice(token,token+1)), "nextn.enorm")
            carry = wave_norm(h.reshape(4,-1), "nextn.hnorm")
            rounded = proj("nextn.eh_proj",np.hstack((emb.repeat(4,0),carry)))
            check("eh_wave_norm",rounded,eh)
        a,inject = hc(x,"hc_attn")
        q,gate = np.split(proj("attn_q",a).reshape(16,512),2,1)
        k = proj("attn_k",a).reshape(2,256)
        v = proj("attn_v",a).reshape(2,256)

        def rope(z, name):
            y = norm(z,name)
            angles = pos*base**(-np.arange(32)/32)
            c,s = np.cos(angles),np.sin(angles)
            u,w = y[:,:32],y[:,32:64]
            return np.hstack((u*c-w*s,w*c+u*s,y[:,64:]))

        q = rope(q,"attn_q_norm")
        keys.append(rope(k,"attn_k_norm").astype(np.float16).astype(float).repeat(8,0))
        values.append(v.astype(np.float16).astype(float).repeat(8,0))
        scores = (q*np.array(keys)).sum(-1)/16
        probs = np.exp(scores-scores.max(axis=0))
        probs /= probs.sum(axis=0)
        value = (probs[:,:,None]*np.array(values)).sum(0)*sigmoid(gate)
        x += inject*proj("attn_output",value.flatten())
        check("attention",x,att)
        a,inject = hc(x,"hc_ffn")
        scores = weight("ffn_gate_inp") @ a
        ids = np.argsort(-scores)[:8]
        weights = np.exp(scores[ids]-scores[ids[0]])
        weights /= weights.sum()
        weights = np.append(weights,sigmoid(weight("ffn_gate_inp_shexp") @ a))
        branch = np.zeros(2048)
        for i,w in enumerate(weights):
            def expert(key, z):
                if i==8:
                    return proj("ffn_"+key+"_shexp",z)
                return proj("ffn_"+key+"_exps",z,ids[i])
            g = expert("gate",a)
            branch += w*expert("down",g*sigmoid(g)*expert("up",a))
        x += inject*branch
        check("ffn",x,ff)
        out,_ = hc(x,"nextn.hc_head",True)
        check("head",out,mix)
        # Also isolate Q6_K decoding and projection from preceding quantization thresholds.
        def vocab(z):
            return np.concatenate([proj("output",z,slice(i,i+2048)) for i in range(0,len(logits),2048)])
        y = vocab(out)
        check("logits",y,logits)
        checks.update(cpu_top=int(y.argmax()),cpu_max=float(y.max()))
        if trace:
            check("isolated_output",vocab(mix),logits)
            checks.update(gpu_top=int(logits.argmax()))
        result["checks"].append(checks)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("shard", type=Path)
    p.add_argument("--trace",type=Path)
    p.add_argument("--tokens",nargs="+",type=int)
    p.add_argument("--fp32-norm", action="store_true",help="emulate Wave32 reduction before Q8 packing")
    args=p.parse_args()
    result=run(args.shard,args.tokens,args.trace,args.fp32_norm)
    print(json.dumps(result,indent=2))
    for c in result["checks"] if args.trace else []:
        assert c["cpu_top"]==c["gpu_top"]
        assert c["eh_wave_norm"]["relative_l2"]<1e-5
        assert c["isolated_output"]["relative_l2"]<1e-5
        assert c["logits"]["relative_l2"]<.05

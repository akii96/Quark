#!/usr/bin/env python3
"""Exact causal SDPA 65,536-token BF16 vs v2 (PTPC FP8 attn/dense + MXFP4 MoE + L51 BF16) KL/Top-1/PPL eval."""
import argparse, gc, json, math, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.beam.modeling_beam import (
    BeamDecoderLayer, BeamRotaryEmbedding, compute_attention_scaling, depth_scaled_residual_add
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beam_c1_layerwise as b

parser = argparse.ArgumentParser(description="Compare BF16 vs quantized Beam-1.0 checkpoint.")
parser.add_argument("--src-dir", required=True, help="Local path to reflection/Beam-1.0-501B-A23B (BF16)")
parser.add_argument("--out-dir", required=True, help="Local path to quantized checkpoint")
parser.add_argument("--eval-path", required=True, help="Path to eval .pt dict with input_ids and domains")
parser.add_argument("--out-json", required=True, help="Output JSON path for KL/Top-1/PPL summary")
args = parser.parse_args()

SRC = Path(args.src_dir)
OUT = Path(args.out_dir)
EVAL = Path(args.eval_path)
OUT_JSON = Path(args.out_json)
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

dev = torch.device("cuda:0")
t_all = time.time()
ev = torch.load(EVAL, weights_only=True)
input_ids = ev["input_ids"]
domains = ev["domains"]
N, S = input_ids.shape
print(f"[EVAL-V2] {N} blocks x {S} tok = {N*S:,} tokens | out={OUT}", flush=True)

cfg = AutoConfig.from_pretrained(str(SRC), trust_remote_code=False)
cfg._attn_implementation = "sdpa"
qc = json.loads((OUT / "config.json").read_text())["quantization_config"]
excl = qc.get("exclude", [])
import fnmatch
def is_layer_kept_bf16(l):
    return f"model.layers.{l}.*" in excl

reader_bf16 = b.BeamShardReader(SRC)
top = reader_bf16.load_top_level()
embed_w = top["model.embed_tokens.weight"].to(dev, torch.bfloat16)
with torch.no_grad():
    h_bf16 = F.embedding(input_ids.to(dev), embed_w).cpu()
h_v2 = h_bf16.clone()
final_norm_w = top["model.norm.weight"].to(dev, torch.bfloat16)
lm_head_w = top["lm_head.weight"].to(dev, torch.bfloat16)
del embed_w, top
torch.cuda.empty_cache()

rotary_emb = BeamRotaryEmbedding(cfg).to(dev)
pos_ids = torch.arange(S, device=dev, dtype=torch.long).unsqueeze(0)
causal_masks, pos_embs, attn_scales = b._build_beam_attention_context(
    config=cfg, position_ids=pos_ids, seq_len=S, batch_size=1,
    device=dev, dtype=torch.bfloat16, rotary_emb=rotary_emb,
    create_causal_mask=create_causal_mask,
    create_sliding_window_causal_mask=create_sliding_window_causal_mask,
    compute_attention_scaling=compute_attention_scaling,
)
assert causal_masks["sliding_attention"] is not None

def load_dequant_non_exp(shard_path, l):
    t = {}
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        ks = list(f.keys())
        for k in ks:
            if ".mlp.experts." in k or k.endswith(".weight_scale"):
                continue
            ws_key = k[:-len(".weight")] + ".weight_scale" if k.endswith(".weight") else None
            if ws_key and ws_key in ks:
                wq = f.get_tensor(k)
                ws = f.get_tensor(ws_key)
                t[k] = (wq.float() * ws.unsqueeze(1)).to(torch.bfloat16)
            else:
                t[k] = f.get_tensor(k)
    return t

def forward_moe(decoder_layer, residuals_cpu, pre_ffn_cpu, w_loader_fn):
    B, Seq, H = pre_ffn_cpu.shape
    T = B * Seq
    x_flat = pre_ffn_cpu.view(T, H)
    with torch.no_grad():
        _, rw, sel = decoder_layer.mlp.gate(x_flat.to(dev))
    sel = sel.cpu(); rw = rw.cpu().float()
    flat_e = sel.reshape(-1)
    flat_t = torch.arange(T).unsqueeze(1).expand_as(sel).reshape(-1)
    flat_w = rw.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    se, st, sw = flat_e[order], flat_t[order], flat_w[order]
    counts = torch.bincount(se, minlength=cfg.num_experts).tolist()
    out_acc = torch.zeros((T, H), dtype=torch.float32, device="cpu")
    off = 0
    with torch.no_grad():
        for e in range(cfg.num_experts):
            c = counts[e]
            if c == 0:
                continue
            t_idx = st[off : off + c]
            w_e = sw[off : off + c].to(dev).unsqueeze(-1)
            off += c
            wg, wu, wd = w_loader_fn(e)
            xc = x_flat[t_idx].to(dev, torch.bfloat16)
            act = (F.silu(F.linear(xc, wg).float()) * F.linear(xc, wu).float()).to(torch.bfloat16)
            out_acc.index_add_(0, t_idx, F.linear(act, wd).float().mul_(w_e).cpu())
    out_acc.mul_(cfg.routed_scaling_factor)
    out_3d = out_acc.to(torch.bfloat16).view(B, Seq, H)
    nxt = torch.empty_like(pre_ffn_cpu)
    with torch.no_grad():
        for s in range(0, B, 8):
            e = min(s + 8, B)
            y = decoder_layer.post_feedforward_layernorm(out_3d[s:e].to(dev))
            nxt[s:e].copy_(depth_scaled_residual_add(y, residuals_cpu[s:e].to(dev), decoder_layer.mlp_residual_add_idx).cpu())
    return nxt

def make_layer(non_exp, l, is_moe):
    with torch.device("meta"):
        layer = BeamDecoderLayer(cfg, l)
    layer.to_empty(device="cpu")
    b.load_non_expert_into_beam_layer(layer, non_exp, l)
    if not is_moe:
        layer.to(dev)
    else:
        layer.input_layernorm.to(dev); layer.post_attention_layernorm.to(dev)
        layer.pre_feedforward_layernorm.to(dev); layer.post_feedforward_layernorm.to(dev)
        layer.self_attn.to(dev); layer.mlp.gate.to(dev)
    return layer

for l in range(cfg.num_hidden_layers):
    tl = time.time()
    is_moe = cfg.mlp_layer_types[l] == "sparse"
    lt = cfg.layer_types[l]
    sp = OUT / f"layer-{l:03d}-of-052.safetensors"
    ne_bf16 = reader_bf16.load_layer_non_expert(l)
    ne_v2 = load_dequant_non_exp(sp, l)
    layer_b = make_layer(ne_bf16, l, is_moe)
    layer_v = make_layer(ne_v2, l, is_moe)

    r_b, p_b = b._forward_attn_and_pre_ffn(
        layer_b, h_bf16, micro_batch_size=8, device=dev, layer_type=lt,
        causal_mask=causal_masks[lt], pos_emb=pos_embs[lt], attn_scale=attn_scales[lt],
        depth_scaled_residual_add=depth_scaled_residual_add, position_ids_1=pos_ids,
    )
    r_v, p_v = b._forward_attn_and_pre_ffn(
        layer_v, h_v2, micro_batch_size=8, device=dev, layer_type=lt,
        causal_mask=causal_masks[lt], pos_emb=pos_embs[lt], attn_scale=attn_scales[lt],
        depth_scaled_residual_add=depth_scaled_residual_add, position_ids_1=pos_ids,
    )

    if not is_moe:
        with torch.no_grad():
            for h_out, lyr, r_in, p_in in ((h_bf16, layer_b, r_b, p_b), (h_v2, layer_v, r_v, p_v)):
                for s in range(0, N, 8):
                    e = min(s + 8, N)
                    y = lyr.post_feedforward_layernorm(lyr.mlp(p_in[s:e].to(dev)))
                    h_out[s:e].copy_(depth_scaled_residual_add(y, r_in[s:e].to(dev), lyr.mlp_residual_add_idx).cpu())
        print(f"L{l:02d} (dense) {time.time()-tl:.1f}s", flush=True)
    else:
        exp_b = reader_bf16.load_layer_experts(l)
        def load_b(e):
            p = f"model.layers.{l}.mlp.experts.{e}."
            return (exp_b[p+"gate_proj.weight"].to(dev, torch.bfloat16),
                    exp_b[p+"up_proj.weight"].to(dev, torch.bfloat16),
                    exp_b[p+"down_proj.weight"].to(dev, torch.bfloat16))
        h_bf16 = forward_moe(layer_b, r_b, p_b, load_b)
        del exp_b
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            ks = set(f.keys())
            kept_bf16 = f"model.layers.{l}.mlp.experts.0.gate_proj.weight_scale" not in ks
            def load_v(e):
                p = f"model.layers.{l}.mlp.experts.{e}."
                if kept_bf16:
                    return (f.get_tensor(p+"gate_proj.weight").to(dev, torch.bfloat16),
                            f.get_tensor(p+"up_proj.weight").to(dev, torch.bfloat16),
                            f.get_tensor(p+"down_proj.weight").to(dev, torch.bfloat16))
                wg = b.unpack_mxfp4_quark(f.get_tensor(p+"gate_proj.weight").to(dev), f.get_tensor(p+"gate_proj.weight_scale").to(dev)).to(torch.bfloat16)
                wu = b.unpack_mxfp4_quark(f.get_tensor(p+"up_proj.weight").to(dev), f.get_tensor(p+"up_proj.weight_scale").to(dev)).to(torch.bfloat16)
                wd = b.unpack_mxfp4_quark(f.get_tensor(p+"down_proj.weight").to(dev), f.get_tensor(p+"down_proj.weight_scale").to(dev)).to(torch.bfloat16)
                return wg, wu, wd
            h_v2 = forward_moe(layer_v, r_v, p_v, load_v)
        if l % 10 == 0 or l in (3, 51):
            rel = ((h_bf16.float() - h_v2.float()).norm() / h_bf16.float().norm()).item() * 100
            tag = "BF16-kept" if kept_bf16 else "moe"
            print(f"L{l:02d} ({tag}) {time.time()-tl:.1f}s | relL2={rel:.2f}%", flush=True)
    del layer_b, layer_v, ne_bf16, ne_v2, r_b, p_b, r_v, p_v
    gc.collect(); torch.cuda.empty_cache()

def rms_norm(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16)

softcap = getattr(cfg, "final_logit_softcapping", None)
eps = cfg.rms_norm_eps
stats = {d: {"kl_sum": 0.0, "nll_bf16": 0.0, "nll_v2": 0.0, "agree": 0, "tok": 0} for d in sorted(set(domains))}
with torch.no_grad():
    for i in range(N):
        d = domains[i]
        hb = rms_norm(h_bf16[i].to(dev), final_norm_w, eps)
        hv = rms_norm(h_v2[i].to(dev), final_norm_w, eps)
        for s in range(0, S - 1, 512):
            e = min(s + 512, S - 1)
            lb = F.linear(hb[s:e], lm_head_w).float()
            lv = F.linear(hv[s:e], lm_head_w).float()
            if softcap:
                lb = torch.tanh(lb / softcap) * softcap
                lv = torch.tanh(lv / softcap) * softcap
            lpb = F.log_softmax(lb, dim=-1)
            lpv = F.log_softmax(lv, dim=-1)
            pb = lpb.exp()
            stats[d]["kl_sum"] += (pb * (lpb - lpv)).sum().item()
            stats[d]["agree"] += (lb.argmax(-1) == lv.argmax(-1)).sum().item()
            tgt = input_ids[i, s + 1 : e + 1].to(dev)
            stats[d]["nll_bf16"] += F.nll_loss(lpb, tgt, reduction="sum").item()
            stats[d]["nll_v2"] += F.nll_loss(lpv, tgt, reduction="sum").item()
            stats[d]["tok"] += (e - s)

print("\n=== DISTANCE FROM BF16: V2 (Causal SDPA + SWE-smith 3.3M + AdaptDamp + AttnFP8 + L51 BF16) ===", flush=True)
tot_kl = tot_nb = tot_nv = tot_ag = tot_tk = 0
summary = {}
for d, st in stats.items():
    t = st["tok"]; kl = st["kl_sum"]/t; ag = st["agree"]/t*100
    pb = math.exp(st["nll_bf16"]/t); pv = math.exp(st["nll_v2"]/t)
    print(f"  {d:12s}: KL={kl:.4f} | Top-1={ag:.2f}% | PPL BF16={pb:.3f} | PPL v2={pv:.3f} | tokens={t:,}", flush=True)
    summary[d] = {"kl": kl, "top1_pct": ag, "ppl_bf16": pb, "ppl_v2": pv, "tokens": t}
    tot_kl += st["kl_sum"]; tot_nb += st["nll_bf16"]; tot_nv += st["nll_v2"]; tot_ag += st["agree"]; tot_tk += t
print(f"  ALL         : KL={tot_kl/tot_tk:.4f} | Top-1={tot_ag/tot_tk*100:.2f}% | PPL BF16={math.exp(tot_nb/tot_tk):.3f} | PPL v2={math.exp(tot_nv/tot_tk):.3f} | tokens={tot_tk:,}", flush=True)
summary["ALL"] = {"kl": tot_kl/tot_tk, "top1_pct": tot_ag/tot_tk*100, "ppl_bf16": math.exp(tot_nb/tot_tk), "ppl_v2": math.exp(tot_nv/tot_tk), "tokens": tot_tk}
OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
print(f"DONE in {(time.time()-t_all)/60:.1f} min", flush=True)

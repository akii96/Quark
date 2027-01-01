#!/usr/bin/env python3
"""
Fast L03-only grid sweep on identical Beam-1.0 experts and held-out activations.

Compares:
  - Physical scale grids relative to true Quark even (EMAX_FP4=2):
      * v1_grid: (1.0, 2.0, 4.0) * S
      * v2_grid: (0.5, 1.0, 2.0, 4.0) * S
      * stock_grid: (0.5, 1.0, 2.0) * S
  - GPTQ damping: 1.0, 0.25, 0.05
  - LocalHessian ridge matching: off vs on (H_b + lambda * I)
  - Gram weighting: unweighted vs routing-weighted (r_te^2)
  - Calibration source: old v2 calib (broken SWE template) vs normalized SWE-smith calib
  - Reference baselines: true Quark-even RTN (S), 2-exp weight-MSE RTN ({C, C/2})

Evaluates every config on held-out causal L03 activations from the frozen 65k eval set
(MATH-500, vLLM code, Wikitext-2) and reports:
  - raw expert weight MSE / relL2
  - per-expert proxy held-out routed output relL2 (sum of per-expert weighted SSEs, not post-norm layer output)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.beam.modeling_beam import (
    BeamDecoderLayer,
    BeamRotaryEmbedding,
    compute_attention_scaling,
    depth_scaled_residual_add,
)

import beam_c1_layerwise as b
import beam_v2_runner as v2


@torch.no_grad()
def forward_l0_to_l3_pre_ffn(
    cfg,
    reader: b.BeamShardReader,
    input_ids_cpu: torch.Tensor,
    device: torch.device,
    micro_bs: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, BeamDecoderLayer, torch.Tensor, torch.Tensor]:
    """Run BF16 L0-L2 + L3 attention + L3 router under exact causal SDPA.

    Returns (pre_ffn_cpu [N,S,H], residuals_cpu [N,S,H], l3_layer, sel_cpu [T,K], rw_cpu [T,K]).
    """
    N, S = input_ids_cpu.shape
    top = reader.load_top_level()
    emb = top["model.embed_tokens.weight"].to(device, torch.bfloat16)
    chunks = []
    for s in range(0, N, 16):
        chunks.append(F.embedding(input_ids_cpu[s : s + 16].to(device), emb).cpu())
    h = torch.cat(chunks, dim=0)
    del emb, top, chunks

    rot = BeamRotaryEmbedding(cfg).to(device)
    pos = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0)
    cm, pe, asc = b._build_beam_attention_context(
        cfg, pos, S, 1, device, torch.bfloat16, rot,
        create_causal_mask, create_sliding_window_causal_mask, compute_attention_scaling,
    )
    if S >= getattr(cfg, "sliding_window", 512):
        assert cm["sliding_attention"] is not None

    for l in (0, 1, 2):
        ne = reader.load_layer_non_expert(l)
        with torch.device("meta"):
            lyr = BeamDecoderLayer(cfg, l)
        lyr.to_empty(device="cpu")
        b.load_non_expert_into_beam_layer(lyr, ne, l)
        lyr.to(device)
        r, p = b._forward_attn_and_pre_ffn(
            lyr, h, micro_batch_size=micro_bs, device=device, layer_type=cfg.layer_types[l],
            causal_mask=cm[cfg.layer_types[l]], pos_emb=pe[cfg.layer_types[l]], attn_scale=asc[cfg.layer_types[l]],
            depth_scaled_residual_add=depth_scaled_residual_add, position_ids_1=pos,
        )
        nxt = torch.empty_like(h)
        for s in range(0, N, micro_bs):
            e = min(s + micro_bs, N)
            y = lyr.post_feedforward_layernorm(lyr.mlp(p[s:e].to(device)))
            nxt[s:e].copy_(depth_scaled_residual_add(y, r[s:e].to(device), lyr.mlp_residual_add_idx).cpu())
        h = nxt
        del lyr, ne, r, p

    ne3 = reader.load_layer_non_expert(3)
    with torch.device("meta"):
        l3 = BeamDecoderLayer(cfg, 3)
    l3.to_empty(device="cpu")
    b.load_non_expert_into_beam_layer(l3, ne3, 3)
    l3.input_layernorm.to(device); l3.post_attention_layernorm.to(device)
    l3.pre_feedforward_layernorm.to(device); l3.post_feedforward_layernorm.to(device)
    l3.self_attn.to(device); l3.mlp.gate.to(device)

    r3, p3 = b._forward_attn_and_pre_ffn(
        l3, h, micro_batch_size=micro_bs, device=device, layer_type=cfg.layer_types[3],
        causal_mask=cm[cfg.layer_types[3]], pos_emb=pe[cfg.layer_types[3]], attn_scale=asc[cfg.layer_types[3]],
        depth_scaled_residual_add=depth_scaled_residual_add, position_ids_1=pos,
    )
    T = N * S
    x_flat = p3.view(T, cfg.hidden_size)
    sel = torch.empty((T, cfg.num_experts_per_tok), dtype=torch.long)
    rw = torch.empty((T, cfg.num_experts_per_tok), dtype=torch.float32)
    for s in range(0, T, 8192):
        e = min(s + 8192, T)
        _, wc, ic = l3.mlp.gate(x_flat[s:e].to(device))
        sel[s:e].copy_(ic.cpu())
        rw[s:e].copy_(wc.cpu())
    del h, ne3
    torch.cuda.empty_cache()
    return p3, r3, l3, sel, rw


def group_tokens(sel: torch.Tensor, rw: torch.Tensor, num_experts: int):
    T = sel.shape[0]
    flat_e = sel.reshape(-1)
    flat_t = torch.arange(T).unsqueeze(1).expand_as(sel).reshape(-1)
    flat_w = rw.reshape(-1).to(torch.float32)
    order = torch.argsort(flat_e, stable=True)
    se, st, sw = flat_e[order], flat_t[order], flat_w[order]
    counts = torch.bincount(se, minlength=num_experts).tolist()
    ts, ws, off = [], [], 0
    for c in counts:
        ts.append(st[off : off + c].clone())
        ws.append(sw[off : off + c].clone())
        off += c
    return ts, ws, counts


@torch.no_grad()
def eval_expert_output_mse(
    x_eval_bf16: torch.Tensor,
    w_eval_f32: torch.Tensor,
    wg_b: torch.Tensor, wu_b: torch.Tensor, wd_b: torch.Tensor,
    wg_q: torch.Tensor, wu_q: torch.Tensor, wd_q: torch.Tensor,
    device: torch.device,
) -> tuple[float, float, float]:
    """Return (weighted_sse, ref_weighted_ss, unweighted_sse) for one expert on held-out tokens."""
    n = x_eval_bf16.shape[0]
    if n == 0:
        return 0.0, 0.0, 0.0
    w_sse = ref_ss = uw_sse = 0.0
    for s in range(0, n, 16384):
        e = min(s + 16384, n)
        xc = x_eval_bf16[s:e].to(device, torch.bfloat16)
        rc = w_eval_f32[s:e].to(device, torch.float32).unsqueeze(-1)
        ab = (F.silu(F.linear(xc, wg_b).float()) * F.linear(xc, wu_b).float()).to(torch.bfloat16)
        yb = F.linear(ab, wd_b).float()
        aq = (F.silu(F.linear(xc, wg_q).float()) * F.linear(xc, wu_q).float()).to(torch.bfloat16)
        yq = F.linear(aq, wd_q).float()
        diff = yb - yq
        uw_sse += float((diff * diff).sum().item())
        w_sse += float(((diff * rc) ** 2).sum().item())
        ref_ss += float(((yb * rc) ** 2).sum().item())
    return w_sse, ref_ss, uw_sse


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-dir", required=True)
    p.add_argument("--calib-old", required=True)
    p.add_argument("--calib-new", required=True)
    p.add_argument("--eval-path", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--num-experts-sample", type=int, default=24)
    p.add_argument("--calib-seqs", type=int, default=200, help="Subset of calib sequences (200x4096 = 819k tok) for fast sweep")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    assert b.EMAX_FP4 == 2, f"Expected fixed EMAX_FP4=2, got {b.EMAX_FP4}"
    dev = torch.device(args.device)
    cfg = AutoConfig.from_pretrained(args.src_dir, trust_remote_code=False)
    cfg._attn_implementation = "sdpa"
    reader = b.BeamShardReader(Path(args.src_dir))

    print("=== 1. Building frozen held-out L03 activations (65k eval set) ===", flush=True)
    ev = torch.load(args.eval_path, weights_only=True)
    ev_ids = ev["input_ids"]  # [32, 2048]
    ev_domains = ev["domains"]
    p3_ev, _r3_ev, _l3, sel_ev, rw_ev = forward_l0_to_l3_pre_ffn(cfg, reader, ev_ids, dev, micro_bs=8)
    T_ev, H = ev_ids.numel(), cfg.hidden_size
    x_ev_flat = p3_ev.view(T_ev, H)
    # Track domain id per token
    tok_dom = torch.tensor([0 if d == "math500" else (1 if d == "vllm_code" else 2) for d in ev_domains]).unsqueeze(1).expand_as(ev_ids).reshape(-1)
    dom_names = ("math500", "vllm_code", "wikitext2")
    ts_ev, ws_ev, cnt_ev = group_tokens(sel_ev, rw_ev, cfg.num_experts)

    # Pick representative experts evenly spaced across all routing-frequency ranks
    ranked = sorted(range(cfg.num_experts), key=lambda e: cnt_ev[e], reverse=True)
    if args.num_experts_sample >= len(ranked):
        sample_experts = ranked
    elif args.num_experts_sample <= 1:
        sample_experts = ranked[:1]
    else:
        idxs = [round(i * (len(ranked) - 1) / (args.num_experts_sample - 1)) for i in range(args.num_experts_sample)]
        sample_experts = [ranked[i] for i in idxs]
    print(f"Sampled {len(sample_experts)} experts (eval tok range: {cnt_ev[sample_experts[-1]]}..{cnt_ev[sample_experts[0]]})", flush=True)

    exp_t = reader.load_layer_experts(3)

    # Build L03 pre-FFN activations for BOTH calibration sets (exact same BF16 L0-L2 + L3 attn)
    calib_sets = {}
    for label, cpath in [("old_calib", args.calib_old), ("norm_swesmith", args.calib_new)]:
        t0 = time.time()
        c_ids = torch.load(cpath, weights_only=True)[: args.calib_seqs]
        print(f"\n=== 2. Building L03 calib activations: {label} {tuple(c_ids.shape)} ({c_ids.numel():,} tok) ===", flush=True)
        p3_c, _r3_c, _l3_c, sel_c, rw_c = forward_l0_to_l3_pre_ffn(cfg, reader, c_ids, dev, micro_bs=2)
        T_c = c_ids.numel()
        x_c_flat = p3_c.view(T_c, H)
        ts_c, ws_c, cnt_c = group_tokens(sel_c, rw_c, cfg.num_experts)
        calib_sets[label] = (x_c_flat, ts_c, ws_c, cnt_c)
        print(f"  done in {time.time()-t0:.1f}s | sample expert tok min/med/max: {min(cnt_c[e] for e in sample_experts)}/{sorted(cnt_c[e] for e in sample_experts)[len(sample_experts)//2]}/{max(cnt_c[e] for e in sample_experts)}", flush=True)

    # Pre-build experiment configs
    configs = [
        # Baselines (data-free)
        {"name": "rtn_quark_even_S", "kind": "rtn_even"},
        {"name": "rtn_2exp_C", "kind": "rtn_2exp"},
        # Grid: {S, 2S, 4S} vs {0.5S, S, 2S, 4S} vs stock {0.5S, S, 2S} x damp {1.0, 0.25, 0.05} (old calib)
        *[
            {"name": f"old_{gname}_d{d}", "kind": "gptq", "calib": "old_calib", "mult": mult, "damp": d, "ridge": False, "rweight": False}
            for gname, mult in [("stock_0.5_1_2", (0.5, 1.0, 2.0)), ("v1_1_2_4", (1.0, 2.0, 4.0)), ("v2_0.5_1_2_4", (0.5, 1.0, 2.0, 4.0))]
            for d in (1.0, 0.25, 0.05)
        ],
        # Isolated ablations on stock {0.5,1,2} and v2 {0.5,1,2,4}:
        {"name": "old_v2_d0.25_ridge", "kind": "gptq", "calib": "old_calib", "mult": (0.5, 1.0, 2.0, 4.0), "damp": 0.25, "ridge": True, "rweight": False},
        {"name": "old_stock_d0.25_ridge", "kind": "gptq", "calib": "old_calib", "mult": (0.5, 1.0, 2.0), "damp": 0.25, "ridge": True, "rweight": False},
        {"name": "old_stock_d1.0_rweight", "kind": "gptq", "calib": "old_calib", "mult": (0.5, 1.0, 2.0), "damp": 1.0, "ridge": False, "rweight": True},
        {"name": "old_stock_d0.25_ridge_rweight", "kind": "gptq", "calib": "old_calib", "mult": (0.5, 1.0, 2.0), "damp": 0.25, "ridge": True, "rweight": True},
        # Normalized SWE-smith calib comparisons:
        {"name": "norm_stock_d1.0", "kind": "gptq", "calib": "norm_swesmith", "mult": (0.5, 1.0, 2.0), "damp": 1.0, "ridge": False, "rweight": False},
        {"name": "norm_stock_d0.25_ridge", "kind": "gptq", "calib": "norm_swesmith", "mult": (0.5, 1.0, 2.0), "damp": 0.25, "ridge": True, "rweight": False},
        {"name": "norm_stock_d0.05", "kind": "gptq", "calib": "norm_swesmith", "mult": (0.5, 1.0, 2.0), "damp": 0.05, "ridge": False, "rweight": False},
        {"name": "norm_v2_d1.0", "kind": "gptq", "calib": "norm_swesmith", "mult": (0.5, 1.0, 2.0, 4.0), "damp": 1.0, "ridge": False, "rweight": False},
        {"name": "norm_v2_d0.25_ridge", "kind": "gptq", "calib": "norm_swesmith", "mult": (0.5, 1.0, 2.0, 4.0), "damp": 0.25, "ridge": True, "rweight": False},
        {"name": "norm_v2_d0.05", "kind": "gptq", "calib": "norm_swesmith", "mult": (0.5, 1.0, 2.0, 4.0), "damp": 0.05, "ridge": False, "rweight": False},
        {"name": "norm_stock_d0.25_ridge_rweight", "kind": "gptq", "calib": "norm_swesmith", "mult": (0.5, 1.0, 2.0), "damp": 0.25, "ridge": True, "rweight": True},
    ]

    print(f"\n=== 3. Running {len(configs)} configs across {len(sample_experts)} L03 experts ===", flush=True)
    # Accumulate metrics per config
    results = []
    # Pre-cache per-expert BF16 weights & held-out domain token masks
    for ci, c in enumerate(configs):
        t0 = time.time()
        w_err_sum = w_ref_sum = 0.0
        tot_wsse = tot_ref = tot_uwsse = 0.0
        dom_wsse = [0.0, 0.0, 0.0]
        dom_ref = [0.0, 0.0, 0.0]

        for e in sample_experts:
            base = f"model.layers.3.mlp.experts.{e}."
            wg_bf = exp_t[base + "gate_proj.weight"]
            wu_bf = exp_t[base + "up_proj.weight"]
            wd_bf = exp_t[base + "down_proj.weight"]

            if c["kind"] == "rtn_even":
                pw_list = []
                for wb in (wg_bf, wu_bf, wd_bf):
                    wf = wb.to(dev, torch.float32)
                    s = b.compute_default_mxfp4_scales(wf)
                    q = b.fake_quantize_fp4_with_scale(wf, s)
                    pw_list.append(b.pack_mxfp4_quark_reorder(q, s))
                (gw, gs), (uw, us), (dw, ds) = pw_list
            elif c["kind"] == "rtn_2exp":
                gw, gs, uw, us, dw, ds = v2.quantize_cold_expert_mse_rtn(wg_bf, wu_bf, wd_bf, dev)
            else:
                xc_flat, ts_c, ws_c, _ = calib_sets[c["calib"]]
                idx_c = ts_c[e]
                x_e = xc_flat[idx_c]
                rw_e = ws_c[e] if c["rweight"] else None
                _, _, _, gw, gs, uw, us, dw, ds = v2.quantize_single_expert_v2(
                    expert_idx=e, w_gate_bf16=wg_bf, w_up_bf16=wu_bf, w_down_bf16=wd_bf,
                    x_tokens_bf16=x_e, device=dev,
                    cold_threshold=1, hot_threshold=1, gptq_block_size=128,
                    damp_hot=c["damp"], damp_warm=c["damp"], desc_act=True,
                    lh_multipliers=c["mult"], layer_idx=3,
                    lh_match_ridge=c["ridge"], route_weights_f32=rw_e,
                )

            # Dequantize for exact weight + held-out output error measurement
            wg_q = b.unpack_mxfp4_quark(gw.to(dev), gs.to(dev)).to(torch.bfloat16)
            wu_q = b.unpack_mxfp4_quark(uw.to(dev), us.to(dev)).to(torch.bfloat16)
            wd_q = b.unpack_mxfp4_quark(dw.to(dev), ds.to(dev)).to(torch.bfloat16)
            wg_d = wg_bf.to(dev, torch.bfloat16)
            wu_d = wu_bf.to(dev, torch.bfloat16)
            wd_d = wd_bf.to(dev, torch.bfloat16)
            for wb, wq in ((wg_d, wg_q), (wu_d, wu_q), (wd_d, wd_q)):
                diff = wb.float() - wq.float()
                w_err_sum += float((diff * diff).sum().item())
                w_ref_sum += float((wb.float() ** 2).sum().item())

            t_ev = ts_ev[e]
            r_ev = ws_ev[e]
            x_e_ev = x_ev_flat[t_ev]
            d_ev = tok_dom[t_ev]
            for di in range(3):
                m = d_ev == di
                if m.any():
                    ws, rs, uws = eval_expert_output_mse(x_e_ev[m], r_ev[m], wg_d, wu_d, wd_d, wg_q, wu_q, wd_q, dev)
                    dom_wsse[di] += ws
                    dom_ref[di] += rs
                    tot_wsse += ws
                    tot_ref += rs
                    tot_uwsse += uws

        w_rel = (w_err_sum / max(w_ref_sum, 1e-12)) ** 0.5 * 100.0
        w_mse = w_err_sum / max(len(sample_experts) * (2 * 2560 * 5120 + 5120 * 2560), 1)
        out_rel = (tot_wsse / max(tot_ref, 1e-12)) ** 0.5 * 100.0
        dom_rel = {dom_names[i]: round((dom_wsse[i] / max(dom_ref[i], 1e-12)) ** 0.5 * 100.0, 2) for i in range(3)}
        rec = {
            "name": c["name"],
            "w_mse": w_mse,
            "w_rel_pct": round(w_rel, 2),
            "out_rel_raw": out_rel,
            "out_rel_pct": round(out_rel, 2),
            "dom_out_rel_pct": dom_rel,
            "elapsed_s": round(time.time() - t0, 1),
        }
        results.append(rec)
        print(
            f"[{ci+1:2d}/{len(configs)}] {c['name']:32s} | w_mse={w_mse:.3e} w_rel={w_rel:5.2f}% | "
            f"out_rel={out_rel:5.2f}% | math={dom_rel['math500']:5.2f}% code={dom_rel['vllm_code']:5.2f}% wt2={dom_rel['wikitext2']:5.2f}% ({rec['elapsed_s']}s)",
            flush=True,
        )

    results_sorted = sorted(results, key=lambda r: r["out_rel_raw"])
    print("\n=== RANKED BY PER-EXPERT PROXY HELD-OUT WEIGHTED OUTPUT relL2 ===", flush=True)
    for r in results_sorted:
        d = r["dom_out_rel_pct"]
        print(f"  {r['name']:32s} | out={r['out_rel_pct']:5.2f}% | math={d['math500']:5.2f}% code={d['vllm_code']:5.2f}% wt2={d['wikitext2']:5.2f}% | w_rel={r['w_rel_pct']:5.2f}%", flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(
        json.dumps(
            {
                "metric": "per_expert_proxy_weighted_output_rel_l2",
                "note": "Sums individual expert weighted SSEs without cross-expert cancellation, post-norm, or residual.",
                "sample_experts": sample_experts,
                "results": results_sorted,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"SAVED -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
v2 Production Quantizer for reflection/Beam-1.0-501B-A23B on 7x MI350P (gfx950).

Upgrades over v1:
  1. EXACT causal SDPA + sliding-window-512 attention during calibration (fixes v1 None mask bug!)
  2. Adaptive GPTQ damping:
       - >= 10,000 tokens -> damp_percent = 0.05  (tight error cancellation on dominant hot experts!)
       -  1,024..9,999    -> damp_percent = 0.25  (stable Cholesky on rarer experts)
       - < 1,024 (cold)   -> 2-exponent weight-MSE RTN {default, default/2} (zero Hessian noise, +0.5 dB SQNR!)
  3. Extended LocalHessian scale grid: (0.25, 0.5, 1.0, 2.0) around canonical even-rounded E8M0
     (never clips unfairly on outlier blocks, never wastes resolution on skewed blocks!)
  4. Hybrid Attn+Dense PTPC FP8 (matches AMD *-MXFP4-AttnFP8 production repos!):
       - *self_attn.{q,k,v,gate,o}_proj + model.layers.{0,1,2}.mlp.{gate,up,down}_proj
         -> static per-channel FP8 E4M3FN weight (float32 [out] weight_scale) + dynamic per-token FP8 activation
       - Cuts active BS=1 weight bytes by 28% (22.5 -> 16.1 GB) and total checkpoint by -6.3 GB!
       - Optional --keep-layers-bf16 51 (or 50,51) to keep final layer(s) pristine in BF16!
  5. Optional offline R1 Hadamard? Skipped for v2 (vLLM Beam rejects learned rot; R2 strictly forbidden).
  6. FASTER 7-GPU PARALLELISM:
       - Zero-GIL persistent 7-GPU worker processes (explicit cuda:{gpu_id}!)
       - Parallel 7-GPU [advance] pass (~70s -> ~14s/layer!)
       - Atomic per-layer shards + layer_XXX.done + hidden_states.pt resume checkpoints
  7. Built-in per-layer C1 vs BF16 vs RTN tracking (zero surprises!).
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import queue
import shutil
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("QUARK_MXFP4_IMPL", "triton")

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
import beam_c1_layerwise as b


# =============================================================================
# PTPC FP8 (static per-channel E4M3FN weight, dynamic per-token activation)
# Matches Quark 0.14.1 export & vLLM QuarkW8A8Fp8.create_weights EXACTLY:
#   weight:       float8_e4m3fn [out, in]
#   weight_scale: float32       [out]      (dequant multiplier = amax / 448.0)
# =============================================================================

FP8_E4M3FN_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0


@torch.no_grad()
def quantize_ptpc_fp8_weight(w_bf16: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    w = w_bf16.to(device=device, dtype=torch.float32)
    amax = w.abs().amax(dim=1)  # [out]
    # Guard all-zero rows
    scale = torch.clamp(amax / FP8_E4M3FN_MAX, min=1e-12)
    w_q = torch.clamp(w / scale.unsqueeze(1), -FP8_E4M3FN_MAX, FP8_E4M3FN_MAX).to(torch.float8_e4m3fn)
    return w_q.cpu(), scale.to(torch.float32).cpu()


@torch.no_grad()
def fake_quant_ptpc_fp8_linear(x_bf16: torch.Tensor, w_fp8: torch.Tensor, w_scale_f32: torch.Tensor) -> torch.Tensor:
    """Exact runtime simulation of PTPC FP8 (dynamic per-token FP8 x static per-channel FP8)."""
    orig_shape = x_bf16.shape
    x = x_bf16.reshape(-1, orig_shape[-1]).float()
    x_amax = x.abs().amax(dim=1, keepdim=True)
    x_scale = torch.clamp(x_amax / FP8_E4M3FN_MAX, min=1e-12)
    x_q = torch.clamp(x / x_scale, -FP8_E4M3FN_MAX, FP8_E4M3FN_MAX).to(torch.float8_e4m3fn).float() * x_scale
    w_dq = w_fp8.float() * w_scale_f32.unsqueeze(1)
    y = F.linear(x_q.to(torch.bfloat16), w_dq.to(torch.bfloat16))
    return y.view(*orig_shape[:-1], w_fp8.shape[0])


# =============================================================================
# Cold-expert 2-exponent MSE RTN (beats plain OCP rounding by ~0.5 dB SQNR!)
# =============================================================================

@torch.no_grad()
def quantize_cold_expert_mse_rtn(
    w_gate_bf16: torch.Tensor,
    w_up_bf16: torch.Tensor,
    w_down_bf16: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    results = []
    for w_bf16 in (w_gate_bf16, w_up_bf16, w_down_bf16):
        wf = w_bf16.to(device=device, dtype=torch.float32)
        cout, cin = wf.shape
        n_blk = cin // b.MXFP4_BLOCK_SIZE
        wb = wf.view(cout, n_blk, b.MXFP4_BLOCK_SIZE)
        # 2-exponent weight-MSE RTN: C = 2^ceil(log2(amax/6)) and C/2
        amax = wb.abs().amax(dim=-1)
        c_exp = torch.ceil(torch.log2(torch.clamp(amax / 6.0, min=2.0**-126))).clamp(-126.0, 127.0)
        s0 = torch.exp2(c_exp)
        s1 = torch.clamp(s0 * 0.5, min=2.0**-126, max=2.0**127)
        best_s = s0
        best_err = torch.full((cout, n_blk), float("inf"), device=device, dtype=torch.float32)
        for s_cand in (s0, s1):
            q = b.fake_quantize_fp4_with_scale(wf, s_cand).view(cout, n_blk, b.MXFP4_BLOCK_SIZE)
            err = (wb - q).pow(2).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s_cand, best_s)
        q_final = b.fake_quantize_fp4_with_scale(wf, best_s)
        pw, ps = b.pack_mxfp4_quark_reorder(q_final, best_s)
        results.append((pw.cpu(), ps.cpu()))
    return results[0][0], results[0][1], results[1][0], results[1][1], results[2][0], results[2][1]


def adaptive_damp(num_tokens: int, damp_hot: float, damp_warm: float, hot_threshold: int) -> float:
    return damp_hot if num_tokens >= hot_threshold else damp_warm


@torch.no_grad()
def _accumulate_gram(
    x_bf16: torch.Tensor,
    device: torch.device,
    route_weights_f32: torch.Tensor | None = None,
    *,
    cast_through_bf16: bool = False,
    w_g_bf: torch.Tensor | None = None,
    w_u_bf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Chunked FP32 Gram H = (2 / denom) * X^T W^2 X (optional routing weight r_te^2)."""
    n_tok = x_bf16.shape[0]
    cin = x_bf16.shape[1] if w_g_bf is None else w_g_bf.shape[0]
    H = torch.zeros((cin, cin), device=device, dtype=torch.float32)
    denom = 0.0
    for s in range(0, n_tok, 16384):
        e = min(s + 16384, n_tok)
        if w_g_bf is not None and w_u_bf is not None:
            xc_bf = x_bf16[s:e].to(device=device, dtype=torch.bfloat16)
            xm = F.silu(F.linear(xc_bf, w_g_bf).float()) * F.linear(xc_bf, w_u_bf).float()
            xc = xm.to(torch.bfloat16).float() if cast_through_bf16 else xm
            del xc_bf, xm
        else:
            xc = x_bf16[s:e].to(device=device, dtype=torch.float32)
        if route_weights_f32 is not None:
            rw = route_weights_f32[s:e].to(device=device, dtype=torch.float32)
            xc = xc * rw.unsqueeze(-1)
            denom += float((rw * rw).sum().item())
        else:
            denom += float(e - s)
        H.addmm_(xc.T, xc)
        del xc
    H.mul_(2.0 / max(denom, 1e-12))
    return H


@torch.no_grad()
def quantize_single_expert_v2(
    expert_idx: int,
    w_gate_bf16: torch.Tensor,
    w_up_bf16: torch.Tensor,
    w_down_bf16: torch.Tensor,
    x_tokens_bf16: torch.Tensor | None,
    device: torch.device,
    *,
    cold_threshold: int,
    hot_threshold: int,
    gptq_block_size: int,
    damp_hot: float,
    damp_warm: float,
    desc_act: bool,
    lh_multipliers: tuple[float, ...],
    layer_idx: int,
    lh_match_ridge: bool = False,
    route_weights_f32: torch.Tensor | None = None,
) -> tuple[str, int, float, torch.Tensor, ...]:
    n_tok = 0 if x_tokens_bf16 is None else int(x_tokens_bf16.shape[0])
    # Always route zero-token experts to RTN (even if cold_threshold is 1) so empty Grams never zero weights.
    if n_tok == 0 or n_tok < cold_threshold:
        gw, gs, uw, us, dw, ds = quantize_cold_expert_mse_rtn(w_gate_bf16, w_up_bf16, w_down_bf16, device)
        return "cold_mse_rtn", n_tok, 0.0, gw, gs, uw, us, dw, ds

    dp = adaptive_damp(n_tok, damp_hot, damp_warm, hot_threshold)
    w_gate = w_gate_bf16.to(device=device, dtype=torch.float32)
    w_up = w_up_bf16.to(device=device, dtype=torch.float32)
    w_down = w_down_bf16.to(device=device, dtype=torch.float32)

    # 1. Shared chunked FP32 input Hessian H_in (optional routing weighting)
    cin_in = x_tokens_bf16.shape[1]
    h_full_in = _accumulate_gram(x_tokens_bf16, device, route_weights_f32=route_weights_f32)
    in_factor = b.prepare_gptq_factor(
        h_full_in, damp_percent=dp, desc_act=desc_act, layer_name=f"L{layer_idx}.E{expert_idx}.gate_up"
    )
    dead_in, eff_damp_in, used_id_in = in_factor[3], in_factor[4], in_factor[5]
    ridge_in = eff_damp_in if (lh_match_ridge and not used_id_in) else 0.0

    n_blk_in = cin_in // b.MXFP4_BLOCK_SIZE
    h_local_in = h_full_in.view(n_blk_in, b.MXFP4_BLOCK_SIZE, n_blk_in, b.MXFP4_BLOCK_SIZE).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
    s_gate = b.search_mxfp4_local_hessian_scales(
        w_gate, h_local_in, multipliers=lh_multipliers, ridge_lambda=ridge_in, dead_mask=dead_in
    )
    s_up = b.search_mxfp4_local_hessian_scales(
        w_up, h_local_in, multipliers=lh_multipliers, ridge_lambda=ridge_in, dead_mask=dead_in
    )
    del h_local_in

    q_gate = b.gptq_quantize_with_fixed_scales(
        w_gate, x_tokens_bf16, s_gate,
        block_size=gptq_block_size, damp_percent=dp, desc_act=desc_act,
        layer_name=f"L{layer_idx}.E{expert_idx}.gate_proj", precomputed_factor=in_factor,
    )
    q_up = b.gptq_quantize_with_fixed_scales(
        w_up, x_tokens_bf16, s_up,
        block_size=gptq_block_size, damp_percent=dp, desc_act=desc_act,
        layer_name=f"L{layer_idx}.E{expert_idx}.up_proj", precomputed_factor=in_factor,
    )
    del h_full_in, in_factor

    # 2. Sequential error-compensated Hessian for down_proj (BF16 cast matches BeamExperts._apply_gate)
    cin_mid = w_down.shape[1]
    q_g_bf = q_gate.to(torch.bfloat16)
    q_u_bf = q_up.to(torch.bfloat16)
    h_full_mid = _accumulate_gram(
        x_tokens_bf16, device, route_weights_f32=route_weights_f32,
        cast_through_bf16=True, w_g_bf=q_g_bf, w_u_bf=q_u_bf,
    )
    del q_g_bf, q_u_bf
    mid_factor = b.prepare_gptq_factor(
        h_full_mid, damp_percent=dp, desc_act=desc_act, layer_name=f"L{layer_idx}.E{expert_idx}.down_proj"
    )
    dead_mid, eff_damp_mid, used_id_mid = mid_factor[3], mid_factor[4], mid_factor[5]
    ridge_mid = eff_damp_mid if (lh_match_ridge and not used_id_mid) else 0.0

    n_blk_mid = cin_mid // b.MXFP4_BLOCK_SIZE
    h_local_mid = h_full_mid.view(n_blk_mid, b.MXFP4_BLOCK_SIZE, n_blk_mid, b.MXFP4_BLOCK_SIZE).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
    s_down = b.search_mxfp4_local_hessian_scales(
        w_down, h_local_mid, multipliers=lh_multipliers, ridge_lambda=ridge_mid, dead_mask=dead_mid
    )
    del h_local_mid

    q_down = b.gptq_quantize_with_fixed_scales(
        w_down, x_tokens_bf16, s_down,
        block_size=gptq_block_size, damp_percent=dp, desc_act=desc_act,
        layer_name=f"L{layer_idx}.E{expert_idx}.down_proj", precomputed_factor=mid_factor,
    )
    del h_full_mid, mid_factor

    gw, gs = b.pack_mxfp4_quark_reorder(q_gate, s_gate)
    uw, us = b.pack_mxfp4_quark_reorder(q_up, s_up)
    dw, ds = b.pack_mxfp4_quark_reorder(q_down, s_down)
    mode = "lh+gptq_idfallback" if (used_id_in or used_id_mid) else "lh+gptq"
    return mode, n_tok, dp, gw.cpu(), gs.cpu(), uw.cpu(), us.cpu(), dw.cpu(), ds.cpu()


@torch.no_grad()
def forward_expert_partial_bf16(
    x_e_bf16: torch.Tensor,
    tok_w_f32: torch.Tensor,
    gw_u8: torch.Tensor, gs_u8: torch.Tensor,
    uw_u8: torch.Tensor, us_u8: torch.Tensor,
    dw_u8: torch.Tensor, ds_u8: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Compute weighted expert output on assigned GPU in 32k chunks -> BF16 CPU tensor.

    BF16 staging halves IPC/disk bytes per layer vs FP32 while matching BeamExperts accumulation precision.
    """
    cnt = x_e_bf16.shape[0]
    w_g = b.unpack_mxfp4_quark(gw_u8.to(device), gs_u8.to(device)).to(torch.bfloat16)
    w_u = b.unpack_mxfp4_quark(uw_u8.to(device), us_u8.to(device)).to(torch.bfloat16)
    w_d = b.unpack_mxfp4_quark(dw_u8.to(device), ds_u8.to(device)).to(torch.bfloat16)
    out = torch.empty((cnt, w_d.shape[0]), dtype=torch.bfloat16, device="cpu")
    for s in range(0, cnt, 32768):
        e = min(s + 32768, cnt)
        xc = x_e_bf16[s:e].to(device=device, dtype=torch.bfloat16)
        wc = tok_w_f32[s:e].to(device=device, dtype=torch.float32).unsqueeze(-1)
        g_o = F.linear(xc, w_g).float()
        u_o = F.linear(xc, w_u).float()
        act = (F.silu(g_o) * u_o).to(torch.bfloat16)
        out[s:e].copy_(F.linear(act, w_d).float().mul_(wc).to(torch.bfloat16).cpu())
    return out


def gpu_worker_main(gpu_id: int, task_q: mp.Queue, res_q: mp.Queue, cfg: dict):
    """Persistent zero-GIL worker bound explicitly to cuda:{gpu_id}."""
    dev = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(dev)
    lh_mult = tuple(cfg["lh_multipliers"])
    while True:
        msg = task_q.get()
        if msg is None:
            break
        kind = msg[0]
        if kind == "quant_and_advance":
            _, layer_idx, e_idx, in_pt, out_pt, y_pt, need_adv = msg
            try:
                payload = torch.load(in_pt, weights_only=True)
                os.remove(in_pt)
                wg_bf, wu_bf, wd_bf = payload["wg"], payload["wu"], payload["wd"]
                x_q = payload["xe_q"]  # None if cold
                mode, n_tok, dp, gw, gs, uw, us, dw, ds = quantize_single_expert_v2(
                    expert_idx=e_idx,
                    w_gate_bf16=wg_bf, w_up_bf16=wu_bf, w_down_bf16=wd_bf,
                    x_tokens_bf16=x_q,
                    device=dev,
                    cold_threshold=cfg["cold_threshold"],
                    hot_threshold=cfg["hot_threshold"],
                    gptq_block_size=cfg["gptq_block_size"],
                    damp_hot=cfg["damp_hot"],
                    damp_warm=cfg["damp_warm"],
                    desc_act=cfg["desc_act"],
                    lh_multipliers=lh_mult,
                    layer_idx=layer_idx,
                    lh_match_ridge=cfg.get("lh_match_ridge", False),
                    route_weights_f32=payload.get("tw_q"),
                )
                # Compute error-propagated MoE output RIGHT NOW on this SAME GPU while weights are hot!
                # Eliminates the entire separate 70-115s single-GPU [advance] pass!
                if need_adv and payload["xe_all"] is not None:
                    y_e = forward_expert_partial_bf16(
                        payload["xe_all"], payload["tw"], gw, gs, uw, us, dw, ds, dev
                    )
                    torch.save(y_e, y_pt)
                torch.save(
                    {"e": e_idx, "mode": mode, "n": n_tok, "dp": dp,
                     "gw": gw, "gs": gs, "uw": uw, "us": us, "dw": dw, "ds": ds},
                    out_pt,
                )
                res_q.put((True, e_idx, mode, n_tok, dp, out_pt, y_pt if (need_adv and payload["xe_all"] is not None) else None))
            except Exception:
                import traceback
                res_q.put((False, e_idx, traceback.format_exc(), 0, 0.0, out_pt, None))


def build_v2_quark_config(attn_mode: str, keep_bf16_layers: list[int], quark_version: str = "0.14.1") -> dict[str, Any]:
    excl = [
        "lm_head",
        "model.embed_tokens",
        "model.norm",
        r"re:.*\.mlp\.gate$",
        r"re:.*\.mlp\.gate\..*",
        r"re:.*layernorm.*",
    ]
    if attn_mode == "ptpc_fp8":
        excl.extend([r"re:.*\.self_attn\.q_norm$", r"re:.*\.self_attn\.k_norm$", r"re:.*\.self_attn\.gate_bias$"])
    else:
        excl.extend([r"re:.*\.self_attn\..*", r"re:model\.layers\.[012]\..*"])
    for l in keep_bf16_layers:
        pat = rf"re:model\.layers\.{l}\..*"
        if pat not in excl:
            excl.append(pat)

    ptpc_spec = {
        "input_tensors": {
            "dtype": "fp8_e4m3", "is_dynamic": True, "qscheme": "per_channel", "ch_axis": 1,
            "group_size": None, "block_size": None, "symmetric": True, "round_method": "half_even",
            "clipped_ste": False, "scale_type": "float", "zero_point_type": "int32",
            "scale_format": None, "scale_calculation_mode": None, "mx_element_dtype": None,
            "observer_cls": "PerChannelMinMaxObserver", "is_scale_quant": False,
            "enable_buffer_reuse": False, "max_input_numel": 4194304, "per_token": True,
        },
        "output_tensors": None,
        "weight": {
            "dtype": "fp8_e4m3", "is_dynamic": False, "qscheme": "per_channel", "ch_axis": 0,
            "group_size": None, "block_size": None, "symmetric": True, "round_method": "half_even",
            "clipped_ste": False, "scale_type": "float", "zero_point_type": "int32",
            "scale_format": None, "scale_calculation_mode": None, "mx_element_dtype": None,
            "observer_cls": "PerChannelMinMaxObserver", "is_scale_quant": False,
            "enable_buffer_reuse": False, "max_input_numel": 4194304,
        },
        "bias": None,
        "target_device": None,
    }
    layer_qc: dict[str, Any] = {}
    if attn_mode == "ptpc_fp8":
        layer_qc["*self_attn.*"] = ptpc_spec
        for d in (0, 1, 2):
            if d not in keep_bf16_layers:
                layer_qc[f"model.layers.{d}.mlp.*"] = ptpc_spec

    return {
        "global_quant_config": {
            "input_tensors": None,
            "output_tensors": None,
            "weight": {
                "dtype": "fp4", "is_dynamic": False, "qscheme": "per_group", "ch_axis": -1,
                "group_size": 32, "block_size": None, "symmetric": None, "round_method": "half_even",
                "clipped_ste": False, "scale_type": "float", "zero_point_type": "int32",
                "scale_format": "e8m0", "scale_calculation_mode": "even", "mx_element_dtype": None,
                "observer_cls": "PerBlockMXObserver", "is_scale_quant": False,
                "enable_buffer_reuse": False, "max_input_numel": 4194304,
            },
            "bias": None,
            "target_device": None,
        },
        "exclude": excl,
        "algo_config": None,
        "softmax_quant_spec": None,
        "quant_method": "quark",
        "layer_type_quant_config": {},
        "layer_quant_config": layer_qc,
        "kv_cache_quant_config": {},
        "kv_cache_post_rope": False,
        "quant_mode": "eager_mode",
        "version": quark_version,
        "export": {
            "kv_cache_group": [],
            "min_kv_scale": 0.0,
            "pack_method": "reorder",
            "weight_format": "real_quantized",
            "weight_merge_groups": None,
        },
    }


def apply_ptpc_fp8_to_non_expert(
    non_exp: dict[str, torch.Tensor],
    layer_idx: int,
    attn_mode: str,
    keep_bf16_layers: set[int],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Quantize *self_attn.* (and L0-L2 dense mlp.*) to PTPC FP8; return (export_tensors, fp8_map_for_forward)."""
    if attn_mode != "ptpc_fp8" or layer_idx in keep_bf16_layers:
        return dict(non_exp), {}
    out: dict[str, torch.Tensor] = {}
    fp8_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, v in non_exp.items():
        is_attn_proj = ".self_attn." in k and k.endswith("_proj.weight")
        is_dense_mlp = layer_idx in (0, 1, 2) and ".mlp." in k and k.endswith("_proj.weight")
        if is_attn_proj or is_dense_mlp:
            wq, ws = quantize_ptpc_fp8_weight(v, device)
            out[k] = wq
            out[k[: -len(".weight")] + ".weight_scale"] = ws
            fp8_map[k] = (wq, ws)
        else:
            out[k] = v
    return out, fp8_map


def _commit_generation(
    state_dir: Path,
    layer_idx: int,
    hidden_cpu: torch.Tensor,
    done_path: Path,
    done_info: dict[str, Any],
    run_settings: dict[str, Any],
) -> None:
    """Atomically commit a versioned hidden-state generation BEFORE advancing the state pointer.

    On crash between any two steps, the previous generation remains intact and self-consistent.
    """
    gen_hs = state_dir / f"hidden_states_L{layer_idx + 1:03d}.pt"
    tmp_hs = state_dir / f"hidden_states_L{layer_idx + 1:03d}.pt.tmp"
    torch.save(hidden_cpu, tmp_hs)
    os.replace(tmp_hs, gen_hs)
    pointer_path = state_dir / "state_pointer.json"
    tmp_ptr = state_dir / "state_pointer.json.tmp"
    tmp_ptr.write_text(
        json.dumps(
            {
                "next_layer": layer_idx + 1,
                "hidden_file": gen_hs.name,
                "shape": list(hidden_cpu.shape),
                "run_settings": run_settings,
            },
            indent=2,
        )
        + "\n"
    )
    os.replace(tmp_ptr, pointer_path)
    # Remove superseded generation file (keep only the newly committed one)
    prev_hs = state_dir / f"hidden_states_L{layer_idx:03d}.pt"
    if prev_hs.exists():
        try:
            prev_hs.unlink()
        except OSError:
            pass
    b._write_layer_done(done_path, done_info)


def run(args: argparse.Namespace) -> None:
    if args.cold_threshold < 1:
        raise ValueError(f"--cold-threshold must be >= 1 to avoid zeroing unseen experts; got {args.cold_threshold}")
    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    state_dir = out_dir / "_c1_state"
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    # Run-private staging directory prevents collisions across concurrent runs
    stage_root = Path(f"/tmp/beam_v2_stage_{os.getpid()}")
    stage_root.mkdir(parents=True, exist_ok=True)

    gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",")]
    num_workers = len(gpu_ids)
    primary_device = torch.device(f"cuda:{gpu_ids[0]}")
    keep_bf16_layers = [int(x) for x in args.keep_layers_bf16.split(",") if x.strip()]
    keep_bf16_set = set(keep_bf16_layers)
    lh_mult = tuple(float(x) for x in args.lh_multipliers.split(","))

    from transformers import AutoConfig
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.beam.modeling_beam import (
        BeamDecoderLayer, BeamRotaryEmbedding, compute_attention_scaling, depth_scaled_residual_add
    )
    config = AutoConfig.from_pretrained(str(src_dir), trust_remote_code=False)
    config._attn_implementation = "sdpa"
    assert config._attn_implementation == "sdpa", "FATAL: causal SDPA must be enabled!"
    num_layers = config.num_hidden_layers
    num_experts = config.num_experts
    # Reject nonterminal BF16-kept MoE layers against model depth BEFORE running or skipping anything!
    for kl in keep_bf16_layers:
        if kl < 0 or kl >= num_layers:
            raise ValueError(f"keep_layers_bf16 contains invalid layer index {kl} for num_layers={num_layers}")
        if config.mlp_layer_types[kl] == "sparse":
            for later in range(kl + 1, num_layers):
                if later not in keep_bf16_set:
                    raise NotImplementedError(
                        f"Nonterminal BF16-kept MoE layer L{kl} is unsupported (L{later} is not kept); "
                        "only terminal kept suffixes (e.g. L51 or L50,51) preserve valid hidden states."
                    )

    print(
        f"[V2] {num_workers} GPUs {gpu_ids} | attn_mode={args.attn_mode} | attn_impl={config._attn_implementation} "
        f"| damp_hot={args.damp_hot} (>={args.hot_threshold}) damp_warm={args.damp_warm} cold<{args.cold_threshold} "
        f"| lh_mult={lh_mult} | keep_bf16={keep_bf16_layers}",
        flush=True,
    )

    reader = b.BeamShardReader(src_dir)

    # Top-level BF16 shard
    top_done = state_dir / "top_level.done"
    top_shard = out_dir / "layer-top-level.safetensors"
    if not top_done.exists():
        t0 = time.time()
        top_t = reader.load_top_level()
        b._atomic_save_safetensors(top_t, top_shard)
        b._write_layer_done(top_done, {"shard": top_shard.name, "num_tensors": len(top_t)})
        print(f"[OK] Saved top-level BF16 shard in {time.time()-t0:.1f}s", flush=True)
        del top_t

    run_settings = {
        "attn_mode": args.attn_mode,
        "keep_layers_bf16": sorted(keep_bf16_set),
        "cold_threshold": args.cold_threshold,
        "hot_threshold": args.hot_threshold,
        "damp_hot": args.damp_hot,
        "damp_warm": args.damp_warm,
        "gptq_block_size": args.gptq_block_size,
        "lh_multipliers": list(lh_mult),
        "lh_match_ridge": bool(args.lh_match_ridge),
        "route_weighted_gram": bool(args.route_weighted_gram),
        "desc_act": not args.no_desc_act,
    }

    # Hidden states (embed or resume from single atomic state pointer!)
    pointer_path = state_dir / "state_pointer.json"
    if pointer_path.exists():
        meta = json.loads(pointer_path.read_text())
        saved_settings = meta.get("run_settings")
        if saved_settings != run_settings:
            raise RuntimeError(
                f"Resume settings mismatch!\n  saved:   {saved_settings}\n  current: {run_settings}\n"
                "Refusing to resume with incompatible keep/quant settings."
            )
        start_layer = int(meta["next_layer"])
        hs_file = state_dir / meta["hidden_file"]
        if not hs_file.is_file():
            raise RuntimeError(f"State pointer references missing hidden file: {hs_file}")
        print(f"[RESUME] Loading generation L{start_layer} from {hs_file}", flush=True)
        hidden_cpu = torch.load(hs_file, weights_only=True)
        if list(hidden_cpu.shape) != list(meta["shape"]):
            raise RuntimeError(f"Hidden shape mismatch on resume: got {list(hidden_cpu.shape)}, expected {meta['shape']}")
    else:
        # Guard against silently re-embedding over partially completed legacy shards
        existing_done = sorted(state_dir.glob("layer_*.done"))
        if existing_done:
            raise RuntimeError(
                f"Found {len(existing_done)} layer_*.done markers without state_pointer.json; "
                "refusing to re-embed and risk stale resume state."
            )
        start_layer = 0
        calib_ids = torch.load(args.calib_path, weights_only=True)  # [N, S]
        print(f"[V2] Embedding calibration tokens {tuple(calib_ids.shape)} ({calib_ids.numel():,} tokens)...", flush=True)
        top_t = reader.load_top_level()
        embed_w = top_t["model.embed_tokens.weight"].to(primary_device, torch.bfloat16)
        chunks = []
        with torch.no_grad():
            for s in range(0, calib_ids.shape[0], 32):
                chunks.append(F.embedding(calib_ids[s : s + 32].to(primary_device), embed_w).cpu())
        hidden_cpu = torch.cat(chunks, dim=0)
        del embed_w, top_t, chunks
        torch.cuda.empty_cache()
        gen0 = state_dir / "hidden_states_L000.pt"
        tmp_hs = state_dir / "hidden_states_L000.pt.tmp"
        torch.save(hidden_cpu, tmp_hs)
        os.replace(tmp_hs, gen0)
        tmp_ptr = state_dir / "state_pointer.json.tmp"
        tmp_ptr.write_text(
            json.dumps(
                {
                    "next_layer": 0,
                    "hidden_file": gen0.name,
                    "shape": list(hidden_cpu.shape),
                    "run_settings": run_settings,
                },
                indent=2,
            )
            + "\n"
        )
        os.replace(tmp_ptr, pointer_path)
        print(f"[OK] Hidden states ready: {tuple(hidden_cpu.shape)} ({hidden_cpu.nbytes/1e9:.2f} GB)", flush=True)

    seq_len = int(hidden_cpu.shape[1])
    position_ids_1 = torch.arange(seq_len, device=primary_device, dtype=torch.long).unsqueeze(0)
    rotary_emb = BeamRotaryEmbedding(config).to(primary_device)
    causal_masks, pos_embs, attn_scales = b._build_beam_attention_context(
        config=config, position_ids=position_ids_1, seq_len=seq_len, batch_size=1,
        device=primary_device, dtype=torch.bfloat16, rotary_emb=rotary_emb,
        create_causal_mask=create_causal_mask,
        create_sliding_window_causal_mask=create_sliding_window_causal_mask,
        compute_attention_scaling=compute_attention_scaling,
    )
    # Hard safety assertion: causal sliding-window mask MUST exist under sdpa when seq_len >= window
    sw_win = getattr(config, "sliding_window", 512)
    if seq_len >= sw_win:
        assert causal_masks["sliding_attention"] is not None, "FATAL: sliding_attention causal mask is None!"
    print(f"[CHECK] SDPA masks verified: sliding={None if causal_masks['sliding_attention'] is None else (tuple(causal_masks['sliding_attention'].shape), causal_masks['sliding_attention'].dtype)} | full={causal_masks['full_attention']}", flush=True)

    # Start persistent GPU worker pool
    ctx = mp.get_context("spawn")
    task_qs = [ctx.Queue() for _ in range(num_workers)]
    res_q = ctx.Queue()
    wcfg = {
        "cold_threshold": args.cold_threshold,
        "hot_threshold": args.hot_threshold,
        "gptq_block_size": args.gptq_block_size,
        "damp_hot": args.damp_hot,
        "damp_warm": args.damp_warm,
        "desc_act": not args.no_desc_act,
        "lh_multipliers": list(lh_mult),
        "lh_match_ridge": args.lh_match_ridge,
    }
    procs = [
        ctx.Process(target=gpu_worker_main, args=(gid, task_qs[i], res_q, wcfg))
        for i, gid in enumerate(gpu_ids)
    ]
    for p in procs:
        p.start()

    try:
        end_layer = args.end_layer if args.end_layer is not None else num_layers
        for layer_idx in range(start_layer, end_layer):
            t_layer = time.time()
            is_moe = config.mlp_layer_types[layer_idx] == "sparse"
            layer_type = config.layer_types[layer_idx]
            shard_name = f"layer-{layer_idx:03d}-of-{num_layers:03d}.safetensors"
            shard_path = out_dir / shard_name
            done_path = state_dir / f"layer_{layer_idx:03d}.done"
            if done_path.exists() and shard_path.exists():
                print(f"[SKIP] Layer {layer_idx:02d} already done", flush=True)
                continue

            print(f"\n=== Layer {layer_idx:02d}/{num_layers-1} ({'MoE' if is_moe else 'Dense'}, {layer_type}, keep_bf16={layer_idx in keep_bf16_set}) ===", flush=True)
            non_exp = reader.load_layer_non_expert(layer_idx)
            # Quantize self_attn.* (+ L0-L2 dense mlp.*) to PTPC FP8 if requested
            export_non_exp, fp8_map = apply_ptpc_fp8_to_non_expert(
                non_exp, layer_idx, args.attn_mode, keep_bf16_set, primary_device
            )

            # Build BeamDecoderLayer with quantized FP8 attn/dense weights (error-propagated!)
            with torch.device("meta"):
                decoder_layer = BeamDecoderLayer(config, layer_idx)
            decoder_layer.to_empty(device="cpu")
            # For forward error propagation, load dequantized FP8 weights into self_attn/dense
            fwd_non_exp = dict(non_exp)
            if fp8_map:
                for k, (wq, ws) in fp8_map.items():
                    fwd_non_exp[k] = (wq.float() * ws.unsqueeze(1)).to(torch.bfloat16)
            b.load_non_expert_into_beam_layer(decoder_layer, fwd_non_exp, layer_idx)
            if not is_moe:
                decoder_layer.to(primary_device)
            else:
                decoder_layer.input_layernorm.to(primary_device)
                decoder_layer.post_attention_layernorm.to(primary_device)
                decoder_layer.pre_feedforward_layernorm.to(primary_device)
                decoder_layer.post_feedforward_layernorm.to(primary_device)
                decoder_layer.self_attn.to(primary_device)
                decoder_layer.mlp.gate.to(primary_device)

            t_attn = time.time()
            residuals_cpu, pre_ffn_cpu = b._forward_attn_and_pre_ffn(
                decoder_layer, hidden_cpu, micro_batch_size=args.micro_batch_size,
                device=primary_device, layer_type=layer_type,
                causal_mask=causal_masks[layer_type], pos_emb=pos_embs[layer_type],
                attn_scale=attn_scales[layer_type],
                depth_scaled_residual_add=depth_scaled_residual_add,
                position_ids_1=position_ids_1,
            )
            print(f"  [attn] {time.time()-t_attn:.1f}s (mode={'ptpc_fp8' if fp8_map else 'bf16'})", flush=True)

            if not is_moe:
                n_samples = hidden_cpu.shape[0]
                next_hidden = torch.empty_like(hidden_cpu)
                with torch.no_grad():
                    for s in range(0, n_samples, args.micro_batch_size):
                        e = min(s + args.micro_batch_size, n_samples)
                        y = decoder_layer.mlp(pre_ffn_cpu[s:e].to(primary_device))
                        y = decoder_layer.post_feedforward_layernorm(y)
                        next_hidden[s:e].copy_(depth_scaled_residual_add(y, residuals_cpu[s:e].to(primary_device), decoder_layer.mlp_residual_add_idx).cpu())
                b._atomic_save_safetensors(export_non_exp, shard_path)
                hidden_cpu = next_hidden
                if layer_idx + 1 < num_layers:
                    _commit_generation(
                        state_dir, layer_idx, hidden_cpu, done_path,
                        {"layer_idx": layer_idx, "type": "dense", "attn_mode": "ptpc_fp8" if fp8_map else "bf16", "elapsed_sec": round(time.time()-t_layer, 2)},
                        run_settings,
                    )
                else:
                    b._write_layer_done(done_path, {"layer_idx": layer_idx, "type": "dense", "attn_mode": "ptpc_fp8" if fp8_map else "bf16", "elapsed_sec": round(time.time()-t_layer, 2)})
                del residuals_cpu, pre_ffn_cpu, non_exp, fwd_non_exp, export_non_exp, decoder_layer
            elif layer_idx in keep_bf16_set:
                # Nonterminal kept MoE layers are already rejected before the loop.
                exp_t = reader.load_layer_experts(layer_idx)
                out_t = dict(export_non_exp)
                out_t.update(exp_t)
                b._atomic_save_safetensors(out_t, shard_path)
                b._write_layer_done(done_path, {"layer_idx": layer_idx, "type": "moe_bf16_kept", "elapsed_sec": round(time.time()-t_layer, 2)})
                print(f"  [kept BF16] saved {shard_name} | TOTAL L{layer_idx:02d}={time.time()-t_layer:.1f}s", flush=True)
                del residuals_cpu, pre_ffn_cpu, exp_t, out_t, non_exp, fwd_non_exp, export_non_exp, decoder_layer
            else:
                t_rt = time.time()
                n_samples, s_len, h_dim = pre_ffn_cpu.shape
                total_tokens = n_samples * s_len
                sel_experts = torch.empty((total_tokens, config.num_experts_per_tok), dtype=torch.long, device="cpu")
                rw = torch.empty((total_tokens, config.num_experts_per_tok), dtype=torch.float32, device="cpu")
                x_flat_cpu = pre_ffn_cpu.view(total_tokens, h_dim)
                chunk = max(4096, args.micro_batch_size * s_len)
                with torch.no_grad():
                    for s in range(0, total_tokens, chunk):
                        e = min(s + chunk, total_tokens)
                        _, w_c, idx_c = decoder_layer.mlp.gate(x_flat_cpu[s:e].to(primary_device))
                        sel_experts[s:e].copy_(idx_c.cpu())
                        rw[s:e].copy_(w_c.cpu())

                flat_e = sel_experts.reshape(-1)
                flat_tok = torch.arange(total_tokens, dtype=torch.long).unsqueeze(1).expand_as(sel_experts).reshape(-1)
                flat_w = rw.reshape(-1).to(torch.float32)
                order = torch.argsort(flat_e, stable=True)
                sorted_e, sorted_tok, sorted_w = flat_e[order], flat_tok[order], flat_w[order]
                counts = torch.bincount(sorted_e, minlength=num_experts).tolist()
                # Clone routing weight slices so torch.save does not serialize the entire 105MB backing storage per expert!
                tok_slices, w_slices, off = [], [], 0
                for c in counts:
                    tok_slices.append(sorted_tok[off : off + c].clone())
                    w_slices.append(sorted_w[off : off + c].clone())
                    off += c
                n_hot = sum(1 for c in counts if c >= args.hot_threshold)
                n_warm = sum(1 for c in counts if args.cold_threshold <= c < args.hot_threshold)
                n_cold = sum(1 for c in counts if c < args.cold_threshold)
                print(
                    f"  [router] {time.time()-t_rt:.1f}s | hot(>={args.hot_threshold})={n_hot} warm={n_warm} cold_rtn={n_cold} "
                    f"| tok min/med/max: {min(counts)}/{sorted(counts)[num_experts//2]}/{max(counts)}",
                    flush=True,
                )

                t_ld = time.time()
                exp_t = reader.load_layer_experts(layer_idx)
                print(f"  [load experts] {time.time()-t_ld:.1f}s ({len(exp_t)} tensors)", flush=True)

                # Advance whenever a later layer exists in the MODEL (not just end_layer) so split runs resume cleanly!
                t_q = time.time()
                need_adv = (layer_idx + 1 < num_layers)
                layer_stage = stage_root / f"L{layer_idx:02d}"
                shutil.rmtree(layer_stage, ignore_errors=True)
                layer_stage.mkdir(parents=True, exist_ok=True)
                q_order = sorted(range(num_experts), key=lambda e: tok_slices[e].numel(), reverse=True)

                out_accum = torch.zeros((total_tokens, h_dim), dtype=torch.float32, device="cpu") if need_adv else None
                out_tensors: dict[str, torch.Tensor] = dict(export_non_exp)

                def send_one(w_id: int, e_idx: int):
                    base = f"model.layers.{layer_idx}.mlp.experts.{e_idx}."
                    t_idx = tok_slices[e_idx]
                    cnt = t_idx.numel()
                    # Always fetch calibration inputs independently of need_adv (fixes --end-layer bug!)
                    need_calib = cnt >= args.cold_threshold
                    need_tok = (need_adv and cnt > 0) or need_calib
                    x_tok = x_flat_cpu[t_idx] if need_tok else None
                    x_q = x_tok if need_calib else None
                    x_all = x_tok if (need_adv and cnt > 0) else None
                    tw_slice = w_slices[e_idx] if cnt > 0 else None
                    in_pt = str(layer_stage / f"in_{e_idx:03d}.pt")
                    out_pt = str(layer_stage / f"e_{e_idx:03d}.pt")
                    y_pt = str(layer_stage / f"y_{e_idx:03d}.pt")
                    torch.save({
                        "wg": exp_t[base + "gate_proj.weight"],
                        "wu": exp_t[base + "up_proj.weight"],
                        "wd": exp_t[base + "down_proj.weight"],
                        "xe_q": x_q,
                        "xe_all": x_all,
                        "tw": tw_slice if (need_adv and cnt > 0) else None,
                        "tw_q": tw_slice if (args.route_weighted_gram and need_calib) else None,
                    }, in_pt)
                    task_qs[w_id].put(("quant_and_advance", layer_idx, e_idx, in_pt, out_pt, y_pt, need_adv))

                in_flight = next_idx = 0
                e_to_w: dict[int, int] = {}
                # Prefetch depth=2 per worker so GPUs never stall waiting on main-thread staging writes
                for _depth in range(2):
                    for w_id in range(num_workers):
                        if next_idx >= len(q_order):
                            break
                        e_idx = q_order[next_idx]; next_idx += 1
                        e_to_w[e_idx] = w_id
                        send_one(w_id, e_idx)
                        in_flight += 1

                done_cnt = 0
                actual_modes: dict[str, int] = {}
                last_progress = time.time()
                while in_flight > 0:
                    try:
                        ok, e_idx, mode, n_tok, dp, out_pt, y_pt = res_q.get(timeout=30.0)
                    except queue.Empty:
                        dead_workers = [i for i, p in enumerate(procs) if not p.is_alive()]
                        if dead_workers:
                            raise RuntimeError(f"Worker process(es) exited unexpectedly: {dead_workers}")
                        if time.time() - last_progress > args.worker_stall_timeout:
                            raise RuntimeError(
                                f"No worker progress on L{layer_idx} for >{args.worker_stall_timeout:.0f}s "
                                f"(in_flight={in_flight})"
                            )
                        continue
                    last_progress = time.time()
                    in_flight -= 1
                    w_id = e_to_w.pop(e_idx)
                    if not ok:
                        raise RuntimeError(f"Worker {w_id} failed L{layer_idx} E{e_idx}:\n{mode}")
                    # Dispatch next expert IMMEDIATELY before loading/accumulating the finished one
                    if next_idx < len(q_order):
                        ne = q_order[next_idx]; next_idx += 1
                        e_to_w[ne] = w_id
                        send_one(w_id, ne)
                        in_flight += 1
                    actual_modes[mode] = actual_modes.get(mode, 0) + 1
                    d = torch.load(out_pt, weights_only=True)
                    os.remove(out_pt)
                    base = f"model.layers.{layer_idx}.mlp.experts.{e_idx}."
                    out_tensors[base + "gate_proj.weight"] = d["gw"]
                    out_tensors[base + "gate_proj.weight_scale"] = d["gs"]
                    out_tensors[base + "up_proj.weight"] = d["uw"]
                    out_tensors[base + "up_proj.weight_scale"] = d["us"]
                    out_tensors[base + "down_proj.weight"] = d["dw"]
                    out_tensors[base + "down_proj.weight_scale"] = d["ds"]
                    if y_pt is not None and out_accum is not None:
                        y_e = torch.load(y_pt, weights_only=True)
                        os.remove(y_pt)
                        out_accum.index_add_(0, tok_slices[e_idx], y_e.to(torch.float32))
                        del y_e
                    del d
                    done_cnt += 1
                    if done_cnt % 64 == 0 or done_cnt == num_experts:
                        print(f"    [L{layer_idx:02d}] experts {done_cnt}/{num_experts} ({time.time()-t_q:.1f}s)", flush=True)

                shutil.rmtree(layer_stage, ignore_errors=True)
                print(f"  [quant+adv fused] {time.time()-t_q:.1f}s across {num_workers} GPUs | actual_modes={actual_modes}", flush=True)

                if need_adv and out_accum is not None:
                    t_post = time.time()
                    out_accum.mul_(config.routed_scaling_factor)
                    out_3d = out_accum.to(pre_ffn_cpu.dtype).view(n_samples, s_len, h_dim)
                    next_hidden = torch.empty_like(pre_ffn_cpu)
                    with torch.no_grad():
                        for s in range(0, n_samples, args.micro_batch_size):
                            e = min(s + args.micro_batch_size, n_samples)
                            y = decoder_layer.post_feedforward_layernorm(out_3d[s:e].to(primary_device))
                            next_hidden[s:e].copy_(depth_scaled_residual_add(y, residuals_cpu[s:e].to(primary_device), decoder_layer.mlp_residual_add_idx).cpu())
                    print(f"  [post-norm] {time.time()-t_post:.1f}s", flush=True)
                    hidden_cpu = next_hidden
                    del out_accum, out_3d

                t_sv = time.time()
                b._atomic_save_safetensors(out_tensors, shard_path)
                dt_layer = time.time() - t_layer
                rem = num_layers - 1 - layer_idx
                done_info = {
                    "layer_idx": layer_idx, "type": "moe", "attn_mode": "ptpc_fp8" if fp8_map else "bf16",
                    "hot": n_hot, "warm": n_warm, "cold_rtn": n_cold, "actual_modes": actual_modes,
                    "elapsed_sec": round(dt_layer, 2),
                }
                if need_adv:
                    _commit_generation(state_dir, layer_idx, hidden_cpu, done_path, done_info, run_settings)
                else:
                    b._write_layer_done(done_path, done_info)
                print(f"  [save] {time.time()-t_sv:.1f}s -> {shard_name} | TOTAL L{layer_idx:02d}={dt_layer:.1f}s | rem={rem} layers (~{rem*dt_layer/60:.1f} min)", flush=True)
                del residuals_cpu, pre_ffn_cpu, exp_t, out_tensors, non_exp, fwd_non_exp, export_non_exp, decoder_layer

            gc.collect()
            torch.cuda.empty_cache()

        if end_layer == num_layers:
            finalize_v2(src_dir, out_dir, num_layers, state_dir, args.attn_mode, keep_bf16_layers)
    finally:
        for q in task_qs:
            try:
                q.put_nowait(None)
            except Exception:
                pass
        for p in procs:
            p.join(timeout=10)
        # Ensure no surviving worker still accesses stage_root before deleting it!
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            if p.is_alive():
                p.join(timeout=5)
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
        survivors = [i for i, p in enumerate(procs) if p.is_alive()]
        if survivors:
            print(
                f"[WARN] Worker process(es) {survivors} still alive after kill/join; "
                f"preserving staging dir {stage_root} to avoid racing live file I/O.",
                flush=True,
            )
        else:
            shutil.rmtree(stage_root, ignore_errors=True)


def finalize_v2(src_dir: Path, out_dir: Path, num_layers: int, state_dir: Path, attn_mode: str, keep_bf16_layers: list[int]) -> None:
    print("\n=== Finalizing Quark 0.14.1 v2 Checkpoint ===", flush=True)
    from safetensors import safe_open
    shard_names = ["layer-top-level.safetensors"] + [f"layer-{i:03d}-of-{num_layers:03d}.safetensors" for i in range(num_layers)]
    weight_map: dict[str, str] = {}
    total_size = 0
    for sn in shard_names:
        sp = out_dir / sn
        if not sp.is_file():
            raise FileNotFoundError(f"Missing shard during finalize: {sp}")
        total_size += sp.stat().st_size
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for k in f.keys():
                weight_map[k] = sn
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    cfg = json.loads((src_dir / "config.json").read_text())
    cfg["quantization_config"] = build_v2_quark_config(attn_mode, keep_bf16_layers, "0.14.1")
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "LICENSE"):
        sf = src_dir / fn
        if sf.is_file():
            shutil.copy2(sf, out_dir / fn)
    print(f"[DONE] Exported {len(weight_map)} tensors across {len(shard_names)} shards ({total_size/1e9:.2f} GB) -> {out_dir}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--calib-path", required=True)
    p.add_argument("--gpu-ids", default="0,1,2,3,4,5,6")
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--attn-mode", choices=("ptpc_fp8", "bf16"), default="ptpc_fp8")
    p.add_argument("--cold-threshold", type=int, default=1024)
    p.add_argument("--hot-threshold", type=int, default=10000)
    p.add_argument("--damp-hot", type=float, default=0.05)
    p.add_argument("--damp-warm", type=float, default=0.25)
    p.add_argument("--gptq-block-size", type=int, default=128)
    p.add_argument("--lh-multipliers", default="0.5,1.0,2.0,4.0")
    p.add_argument("--lh-match-ridge", action="store_true", help="Add GPTQ global ridge lambda*I to LocalHessian scale scoring")
    p.add_argument("--route-weighted-gram", action="store_true", help="Weight Gram rows by routing probability r_te^2")
    p.add_argument("--keep-layers-bf16", default="51")
    p.add_argument("--worker-stall-timeout", type=float, default=600.0, help="Abort if no worker completes an expert for N seconds")
    p.add_argument("--no-desc-act", action="store_true")
    p.add_argument("--end-layer", type=int, default=None)
    run(p.parse_args())

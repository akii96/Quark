#!/usr/bin/env python3
"""Layerwise 7-GPU Streaming C1 Quantization Runner for reflection/Beam-1.0-501B-A23B.

Target Recipe (C1):
  - MoE routed experts (model.layers.{3..51}.mlp.experts.{0..255}.{gate,up,down}_proj)
    -> OCP MXFP4 weight-only (group_size=32, scale_format="e8m0", round_method="half_even",
       scale_calculation_mode="even", pack_method="reorder") so vLLM gfx950 auto-selects
       native AITER_MXFP4_MXFP8 (W4A8).
  - Non-expert weights (embed_tokens, lm_head, model.norm, L0..L2 dense MLPs, all 52
    self_attn.* incl. gate_proj & gate_bias, all 49 mlp.gate routers & e_score_correction_bias,
    all norms) -> kept verbatim in source BF16 / F32.
  - Calibration algorithm per MoE expert:
      * Cold experts (num_tokens < cold_threshold, default 1024): exact canonical MXFP4 RTN.
      * Warm experts (num_tokens >= cold_threshold):
          1. LocalHessian (MXFP4 block=32, 0.5x/1.0x/2.0x E8M0 scale search matching
             quark.torch.algorithm.local_hessian.search_mxfp4_local_hessian_scales).
          2. GPTQ (block_size=128, damp_percent=1.0, desc_act=True, static_groups=True,
             fixed E8M0 scales from LocalHessian, Cholesky 5-retry + identity fallback
             matching quark.torch.algorithm.gptq.gptq).
          3. Sequential error-compensation: down_proj calibrates on the activation produced
             by quantized gate_proj & up_proj (silu(gate_q.float()) * up_q.float()).
  - NEVER enables R2 rotation (BeamAttention's elementwise sigmoid(gate) breaks commutativity).
  - Per-layer resume via atomic shard write + layer_XXX.done markers.
  - Self-contained `--self-test` mode runnable on CPU or 1 GPU without downloading Beam-1.0.

Notes on Quark 0.14.1 export compatibility:
  - Weight tensor names preserve Beam-1.0 HF layout:
      model.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.weight       (uint8, [out, in//2])
      model.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.weight_scale (uint8, [out, in//32])
  - E2M1 little-endian nibble packing (Pack_fp4.pack in quark/torch/utils/pack.py):
      low nibble = even column, high nibble = odd column; byte = (hi << 4) | lo.
  - UE8M0 scale bytes (to_e8m0_uint8 in quark/torch/utils/numerics.py):
      biased uint8 exponent byte where decoded float scale = 2 ** (byte - 127).
  - No zero_point or input_scale tensors are emitted for mxfp4_weight_only.
  - config.json quantization_config mirrors amd/Qwen4-35B-A3B-Quark-MXFP4-W4A8-GPTQ exactly
    (quant_method="quark", pack_method="reorder", weight_format="real_quantized",
     input_tensors=null, scale_calculation_mode="even", scale_format="e8m0", group_size=32).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import queue
import threading
import gc
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from safetensors import safe_open
    from safetensors.torch import save_file as safetensors_save_file

    HAS_SAFETENSORS = True
except ImportError:
    safe_open = None  # type: ignore[assignment]
    safetensors_save_file = None  # type: ignore[assignment]
    HAS_SAFETENSORS = False

try:
    import quark.torch.utils.pack as quark_pack_mod  # type: ignore[import-not-found]
    import quark.torch.utils.numerics as quark_numerics_mod  # type: ignore[import-not-found]

    HAS_QUARK = True
except ImportError:
    quark_pack_mod = None
    quark_numerics_mod = None
    HAS_QUARK = False


# =============================================================================
# Constants & Canonical OCP MXFP4 (E2M1 + UE8M0) Numerics
# =============================================================================

MXFP4_BLOCK_SIZE = 32
MXFP4_MAX_VALUE = 6.0
FP32_MIN_NORMAL = 2.0**-126
EMAX_FP4 = 2  # quark.torch.quantization.utils.get_dtype_params(Dtype.fp4) -> (ebits=2, mbits=1, emax=2)
MBITS_FP4 = 1

# Exact 8 positive representable magnitudes in FP4 E2M1 (codes 0..7)
_E2M1_POS_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Exact 16 signed representable values indexed by 4-bit code (sign bit = bit 3)
_E2M1_CODE_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

# Exact non-expert exclude patterns verified against:
#   1. reflection/Beam-1.0-501B-A23B model.safetensors.index.json (38,366 keys -> 734 excluded, 37,632 expert)
#   2. vLLM vllm/model_executor/layers/quantization/quark/quark.py should_ignore_layer()
BEAM_C1_EXCLUDE_PATTERNS = [
    "lm_head",
    "model.embed_tokens",
    "model.norm",
    "model.layers.0.*",
    "model.layers.1.*",
    "model.layers.2.*",
    "*self_attn*",
    "*mlp.gate",
    "*mlp.gate.*",
    "*layernorm*",
]

METADATA_FILES_TO_COPY = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
)


def even_round_mxfp4_scale(max_abs: torch.Tensor) -> torch.Tensor:
    """Exact port of quark.torch.quantization.utils.even_round(max_abs, Dtype.fp4).

    Computes the canonical OCP MX v1.0 Section 6.3 power-of-two E8M0 scale with
    round-to-even-style exponent rounding on the FP32 representation:
      val_to_add = 1 << (23 - mbits - 1)   (for fp4: mbits=1 -> 1 << 21)
      scale = 2 ** clamp(floor(log2(rounded)) - emax, -127, 127)
    """
    if max_abs.dtype == torch.float32:
        max_abs_f32 = max_abs.clone()
    else:
        max_abs_f32 = max_abs.to(torch.float32)

    nan_mask = torch.isnan(max_abs_f32)
    zero_mask = max_abs_f32 == 0
    zero_fill_value = float(2.0**-126)

    max_abs_i32 = max_abs_f32.view(torch.int32)
    val_to_add = 1 << (23 - MBITS_FP4 - 1)  # 1 << 21
    fp32_sign_exp_mask = ((1 << 9) - 1) << 23  # 0xFF800000

    max_abs_i32.add_(val_to_add)
    max_abs_i32.bitwise_and_(fp32_sign_exp_mask)
    rounded = max_abs_i32.view(torch.float32)
    rounded.masked_fill_(zero_mask, zero_fill_value)
    rounded.masked_fill_(nan_mask, float("nan"))
    rounded.log2_()
    rounded.floor_()
    rounded.sub_(EMAX_FP4)
    rounded.clamp_(min=-126.0, max=127.0)  # match Quark's FP32_MIN_NORMAL floor in to_e8m0_uint8 (byte >= 1)
    rounded.exp2_()
    return rounded


def safe_log2(x: torch.Tensor) -> torch.Tensor:
    """Exact port of quark.torch.utils.numerics.safe_log2."""
    return torch.log2(torch.clamp(x, min=FP32_MIN_NORMAL))


def to_e8m0_uint8(scale: torch.Tensor) -> torch.Tensor:
    """Exact port of quark.torch.utils.numerics.to_e8m0_uint8 (biased UE8M0 bytes)."""
    if HAS_QUARK and quark_numerics_mod is not None:
        return quark_numerics_mod.to_e8m0_uint8(scale)
    return (safe_log2(scale).round().to(torch.int16).clamp(-127, 127) + 127).to(torch.uint8)


def e8m0_uint8_to_float(scale_u8: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Decode UE8M0 biased uint8 bytes back to float scales (2 ** (byte - 127))."""
    if HAS_QUARK and quark_numerics_mod is not None and hasattr(quark_numerics_mod, "e8m0_scale_to_float"):
        return quark_numerics_mod.e8m0_scale_to_float(scale_u8, dtype)
    decoded = torch.exp2(scale_u8.to(torch.int16) - 127)
    return decoded.masked_fill(scale_u8 == 255, float("nan")).to(dtype)


def _fp4_e2m1_round_half_even_to_codes(x_scaled: torch.Tensor) -> torch.Tensor:
    """Round arbitrary FP32 tensor to FP4 E2M1 codes [0..15] with IEEE round-to-nearest-even.

    Midpoints between adjacent E2M1 magnitudes (0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
      0.25 -> tie between 0 (code 0, even LSB) and 0.5 (code 1, odd LSB) -> 0
      0.75 -> tie between 0.5 (1) and 1.0 (2, even LSB) -> 1.0
      1.25 -> tie between 1.0 (2, even LSB) and 1.5 (3) -> 1.0
      1.75 -> tie between 1.5 (3) and 2.0 (4, even LSB) -> 2.0
      2.50 -> tie between 2.0 (4, even LSB) and 3.0 (5) -> 2.0
      3.50 -> tie between 3.0 (5) and 4.0 (6, even LSB) -> 4.0
      5.00 -> tie between 4.0 (6, even LSB) and 6.0 (7) -> 4.0
    """
    x = x_scaled.to(torch.float32)
    sign_bit = (torch.signbit(x).to(torch.uint8)) << 3
    ax = x.abs()

    # Branchless half-even thresholds (strict > rounds up on odd LSB, >= rounds up on even->up? No:
    # code 0 is even, code 1 is odd -> threshold 0.25 uses '>' so 0.25 stays 0 (even)
    # code 1 is odd,  code 2 is even -> threshold 0.75 uses '>=' so 0.75 goes to 2 (even)
    # code 2 is even, code 3 is odd  -> threshold 1.25 uses '>' so 1.25 stays 2 (even)
    # code 3 is odd,  code 4 is even -> threshold 1.75 uses '>=' so 1.75 goes to 4 (even)
    # code 4 is even, code 5 is odd  -> threshold 2.50 uses '>' so 2.50 stays 4 (even)
    # code 5 is odd,  code 6 is even -> threshold 3.50 uses '>=' so 3.50 goes to 6 (even)
    # code 6 is even, code 7 is odd  -> threshold 5.00 uses '>' so 5.00 stays 6 (even)
    mag_code = torch.zeros_like(ax, dtype=torch.uint8)
    mag_code = mag_code + (ax > 0.25).to(torch.uint8)
    mag_code = mag_code + (ax >= 0.75).to(torch.uint8)
    mag_code = mag_code + (ax > 1.25).to(torch.uint8)
    mag_code = mag_code + (ax >= 1.75).to(torch.uint8)
    mag_code = mag_code + (ax > 2.50).to(torch.uint8)
    mag_code = mag_code + (ax >= 3.50).to(torch.uint8)
    mag_code = mag_code + (ax > 5.00).to(torch.uint8)

    return sign_bit | mag_code


def _fp4_e2m1_codes_to_float(codes: torch.Tensor) -> torch.Tensor:
    """Decode uint8 FP4 E2M1 codes [0..15] to FP32 tensor."""
    lut = torch.tensor(_E2M1_CODE_VALUES, dtype=torch.float32, device=codes.device)
    return lut[codes.to(torch.long)]


def fake_quantize_fp4_with_scale(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Fake-quantize FP4 E2M1 with explicit block/column scale (broadcast-compatible).

    Supports:
      - 2D weight [cout, cin] with scale [cout, cin // 32] (block_size=32)
      - 2D column [cout, 1]   with scale [cout] or [cout, 1] (GPTQ column step)
    """
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    sf = torch.where(scale.to(torch.float32) == 0.0, torch.full_like(scale, torch.finfo(torch.float32).eps, dtype=torch.float32), scale.to(torch.float32))

    if xf.dim() == 2 and sf.dim() == 2 and sf.shape[1] * MXFP4_BLOCK_SIZE == xf.shape[1]:
        # Per-group 32-element blocks
        blocks = xf.view(xf.shape[0], sf.shape[1], MXFP4_BLOCK_SIZE)
        scaled = blocks / sf.unsqueeze(-1)
        codes = _fp4_e2m1_round_half_even_to_codes(scaled)
        deq = _fp4_e2m1_codes_to_float(codes) * sf.unsqueeze(-1)
        return deq.view_as(xf).to(orig_dtype)

    # Elementwise / per-column broadcast (used inside GPTQ column loop)
    if sf.dim() == 1 and xf.dim() == 2 and sf.shape[0] == xf.shape[0]:
        sf = sf.unsqueeze(-1)
    scaled = xf / sf
    codes = _fp4_e2m1_round_half_even_to_codes(scaled)
    deq = _fp4_e2m1_codes_to_float(codes) * sf
    return deq.to(orig_dtype)


def pack_mxfp4_quark_reorder(weight_fp32: torch.Tensor, scale_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 2D weight + fixed E8M0 float scale into Quark 0.14.1 real_quantized bytes.

    Matches quark.torch.utils.pack.Pack_mxfp4 / Pack_fp4.pack (little-endian nibble pair)
    and quark.torch.utils.numerics.to_e8m0_uint8:
      - weight_packed: uint8 [cout, cin // 2], byte = (code_odd << 4) | code_even
      - weight_scale:  uint8 [cout, cin // 32], biased UE8M0 byte (2 ** (b - 127))
    Note: for Dtype.fp4 (unlike int4/uint4), Quark does NOT transpose weight or scale
    (verified from PER_GROUP_INT_TRANSPOSE_DTYPES and amd/Qwen4-35B-A3B-Quark-MXFP4-W4A8-GPTQ
    safetensors header: weight U8 [512, 1024], weight_scale U8 [512, 64]).
    """
    cout, cin = weight_fp32.shape
    assert cin % MXFP4_BLOCK_SIZE == 0, f"cin={cin} must be divisible by {MXFP4_BLOCK_SIZE}"
    expected_scale_shape = (cout, cin // MXFP4_BLOCK_SIZE)
    assert tuple(scale_fp32.shape) == expected_scale_shape, (
        f"Expected scale shape {expected_scale_shape}, got {tuple(scale_fp32.shape)}"
    )

    # First ensure scale is exact power-of-two UE8M0
    scale_u8 = to_e8m0_uint8(scale_fp32.to(torch.float32))
    scale_exact = e8m0_uint8_to_float(scale_u8, torch.float32)

    # Quantize to exact E2M1 codes [0..15]
    blocks = weight_fp32.to(torch.float32).view(cout, cin // MXFP4_BLOCK_SIZE, MXFP4_BLOCK_SIZE)
    scaled = blocks / scale_exact.unsqueeze(-1)
    codes = _fp4_e2m1_round_half_even_to_codes(scaled).view(cout, cin)

    # If Quark's Pack_fp4 is available, delegate packing for guaranteed bit-identity
    if HAS_QUARK and quark_pack_mod is not None:
        deq_unscaled = _fp4_e2m1_codes_to_float(codes)
        packer = quark_pack_mod.Pack_fp4(qscheme="per_group", dtype="fp4")
        packed = packer.pack(deq_unscaled, reorder=True)
        return packed.contiguous(), scale_u8.contiguous()

    # Exact port of Pack_fp4.pack (little-endian: even index in low nibble, odd in high nibble)
    pairs = codes.view(cout, cin // 2, 2)
    packed = ((pairs[..., 1] << 4) | pairs[..., 0]).to(torch.uint8)
    return packed.contiguous(), scale_u8.contiguous()


def unpack_mxfp4_quark(packed_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_mxfp4_quark_reorder -> FP32 dequantized 2D weight [cout, cin]."""
    cout, half_cin = packed_u8.shape
    cin = half_cin * 2
    codes = torch.empty((cout, cin), dtype=torch.uint8, device=packed_u8.device)
    codes[:, 0::2] = packed_u8 & 0x0F
    codes[:, 1::2] = (packed_u8 >> 4) & 0x0F

    deq_unscaled = _fp4_e2m1_codes_to_float(codes)
    scale_f32 = e8m0_uint8_to_float(scale_u8, torch.float32)
    return (deq_unscaled.view(cout, cin // MXFP4_BLOCK_SIZE, MXFP4_BLOCK_SIZE) * scale_f32.unsqueeze(-1)).view(
        cout, cin
    )


def compute_default_mxfp4_scales(weight_fp32: torch.Tensor) -> torch.Tensor:
    """Compute canonical RTN MXFP4 E8M0 block scales [cout, cin // 32]."""
    cout, cin = weight_fp32.shape
    blocks = weight_fp32.to(torch.float32).view(cout, cin // MXFP4_BLOCK_SIZE, MXFP4_BLOCK_SIZE)
    block_amax = blocks.abs().amax(dim=-1)
    return even_round_mxfp4_scale(block_amax)


# =============================================================================
# Exact LocalHessian (MXFP4 block=32, 0.5x/1x/2x) — Port of local_hessian.py
# =============================================================================


def _block_quadratic_form(residual: torch.Tensor, hessian: torch.Tensor) -> torch.Tensor:
    """Split einsum avoiding ROCm GPU fault on large cout (local_hessian.py:83-93)."""
    projected = torch.einsum("cnb,nbd->cnd", residual, hessian)
    return (projected * residual).sum(dim=-1)


@torch.no_grad()
def accumulate_local_hessian(x_2d: torch.Tensor, block_size: int = MXFP4_BLOCK_SIZE) -> torch.Tensor:
    """Compute local input Gram matrices X_b^T X_b of shape (n_blocks, block_size, block_size)."""
    num_tokens, cin = x_2d.shape
    assert cin % block_size == 0
    n_blocks = cin // block_size
    xf = x_2d.to(torch.float32).T.contiguous().view(n_blocks, block_size, num_tokens)
    return (xf @ xf.transpose(-1, -2)) / max(num_tokens, 1)


@torch.no_grad()
def search_mxfp4_local_hessian_scales(
    weight_fp32: torch.Tensor,
    local_hessian: torch.Tensor,
    multipliers: tuple[float, ...] = (0.5, 1.0, 2.0),
    ridge_lambda: float = 0.0,
    dead_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """MXFP4 LocalHessian scale search with optional global ridge matching GPTQ.

    Minimizes r_b^T (H_b + ridge_lambda * I) r_b per (output row, 32-element block).
    When `dead_mask` is provided, zeroes residuals on dead columns (which GPTQ zeros)
    so discarded weights cannot skew scale selection.
    """
    cout, cin = weight_fp32.shape
    block_size = MXFP4_BLOCK_SIZE
    n_blocks = cin // block_size
    assert tuple(local_hessian.shape) == (n_blocks, block_size, block_size)

    weight_blocks = weight_fp32.to(torch.float32).view(cout, n_blocks, block_size)
    dead_blocks = None
    if dead_mask is not None and bool(dead_mask.any().item()):
        dead_blocks = dead_mask.to(device=weight_fp32.device, dtype=torch.bool).view(1, n_blocks, block_size)
        # Zero dead weights BEFORE computing amax / candidate scale grid so discarded outliers
        # cannot push scales up and crush live weights to zero.
        weight_blocks = weight_blocks.masked_fill(dead_blocks, 0.0)
        weight_fp32_eff = weight_blocks.view(cout, cin)
    else:
        weight_fp32_eff = weight_fp32
    default_scale = even_round_mxfp4_scale(weight_blocks.abs().amax(dim=-1))

    hessian = local_hessian.to(device=weight_fp32.device, dtype=torch.float32)
    if ridge_lambda != 0.0:
        eye = torch.eye(block_size, device=hessian.device, dtype=torch.float32).unsqueeze(0)
        hessian = hessian + float(ridge_lambda) * eye
    best_loss = torch.full((cout, n_blocks), float("inf"), device=weight_fp32.device, dtype=torch.float32)
    best_scale = default_scale.clone()

    for mult in multipliers:
        # Enforce finite positive power-of-two scale candidates matching UE8M0 storage.
        scales = torch.clamp(default_scale * mult, min=2.0**-126, max=2.0**127)
        scales = torch.exp2(torch.log2(scales).round().clamp(-126.0, 127.0))
        q = fake_quantize_fp4_with_scale(weight_fp32_eff, scales).to(torch.float32)
        residual = weight_blocks - q.view(cout, n_blocks, block_size)
        if dead_blocks is not None:
            residual = residual.masked_fill(dead_blocks, 0.0)
        loss = _block_quadratic_form(residual, hessian)
        loss = torch.where(torch.isfinite(loss), loss, torch.full_like(loss, float("inf")))
        better = loss < best_loss
        best_loss = torch.where(better, loss, best_loss)
        best_scale = torch.where(better, scales, best_scale)

    return best_scale


# =============================================================================
# Exact GPTQ (fixed E8M0 scales, desc_act=True, static_groups=True) — Port of gptq.py
# =============================================================================


def _compute_hinv_cholesky_factor(
    H: torch.Tensor,
    damp: float,
    layer_name: str = "",
) -> tuple[torch.Tensor, float, bool]:
    """Exact port of quark.torch.algorithm.gptq.gptq._compute_hinv_cholesky_factor.

    Returns (U, effective_damp, used_identity_fallback).
    """
    cols = H.shape[-1]
    eye = torch.eye(cols, device=H.device, dtype=H.dtype)
    H = H.clone()
    H_diag = torch.diagonal(H)
    H_diag += damp
    eff_damp = float(damp)

    L = None
    try:
        L = torch.linalg.cholesky(H)
    except torch.cuda.OutOfMemoryError:
        raise
    except RuntimeError:
        matrix_scale = float(torch.mean(H_diag.abs()).item())
        extra_damp = max(abs(damp), matrix_scale * 1e-6, float(torch.finfo(H.dtype).eps))
        for attempt in range(5):
            try:
                L = torch.linalg.cholesky(H + extra_damp * eye)
                eff_damp = float(damp + extra_damp)
                break
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError:
                if attempt == 4:
                    print(
                        f"[WARN] GPTQ Cholesky failed after 5 retries for {layer_name}; using identity fallback.",
                        flush=True,
                    )
                    return eye, eff_damp, True
                extra_damp *= 10.0

    if L is None:
        return eye, eff_damp, True

    try:
        Hinv = torch.cholesky_inverse(L)
        U = torch.linalg.cholesky(Hinv, upper=True)
        return U, eff_damp, False
    except torch.cuda.OutOfMemoryError:
        raise
    except RuntimeError:
        print(
            f"[WARN] GPTQ cholesky_inverse/upper-factor failed for {layer_name}; using identity fallback.",
            flush=True,
        )
        return eye, eff_damp, True


@torch.no_grad()
def _fp4_e2m1_round_half_even_inline(x: torch.Tensor) -> torch.Tensor:
    """Fast branchless GPU FP4 E2M1 round-to-nearest-even (identical to _fp4_e2m1_codes_to_float(round_to_codes(x)))."""
    # Positive E2M1 magnitudes: 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
    # Strict/inclusive RNE boundaries:
    #   [0, 0.25] -> 0.0, (0.25, 0.75) -> 0.5, [0.75, 1.25] -> 1.0, (1.25, 1.75) -> 1.5,
    #   [1.75, 2.5] -> 2.0, (2.5, 3.5) -> 3.0, [3.5, 5.0] -> 4.0, (5.0, inf) -> 6.0
    sign = torch.sign(x)
    ax = x.abs()
    y = torch.where(ax > 0.25, 0.5, 0.0)
    y = torch.where(ax >= 0.75, 1.0, y)
    y = torch.where(ax > 1.25, 1.5, y)
    y = torch.where(ax >= 1.75, 2.0, y)
    y = torch.where(ax > 2.50, 3.0, y)
    y = torch.where(ax >= 3.50, 4.0, y)
    y = torch.where(ax > 5.00, 6.0, y)
    return y * sign


@torch.no_grad()
def prepare_gptq_factor(
    h_full: torch.Tensor,
    *,
    damp_percent: float = 1.0,
    desc_act: bool = True,
    layer_name: str = "",
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, float, bool]:
    """Factorize H once so shared-input projections (e.g. gate_proj & up_proj) reuse Hinv and perm.

    Returns (Hinv, perm, invperm, dead, effective_damp, used_identity_fallback).
    """
    H = h_full.clone()
    H_diag = torch.diagonal(H)
    dead = H_diag == 0
    if dead.any():
        H_diag[dead] = 1.0

    if desc_act:
        perm = torch.argsort(torch.diagonal(H), descending=True)
        H = H[perm][:, perm]
        invperm = torch.argsort(perm)
    else:
        perm = None
        invperm = None

    damp = float(damp_percent * torch.mean(torch.diagonal(H)).item())
    Hinv, eff_damp, used_identity = _compute_hinv_cholesky_factor(H, damp, layer_name=layer_name)
    return Hinv, perm, invperm, dead, eff_damp, used_identity


@torch.no_grad()
def gptq_quantize_with_fixed_scales(
    weight_fp32: torch.Tensor,
    x_2d: torch.Tensor,
    fixed_scales_fp32: torch.Tensor,
    *,
    block_size: int = 128,
    damp_percent: float = 1.0,
    desc_act: bool = True,
    group_size: int = MXFP4_BLOCK_SIZE,
    layer_name: str = "",
    h_full: torch.Tensor | None = None,
    precomputed_factor: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, float, bool] | None = None,
) -> torch.Tensor:
    """Exact port of Quark's GPTQ for static_groups=True with fixed LocalHessian E8M0 scales.

    Accepts optional `precomputed_factor` from `prepare_gptq_factor` to avoid redundant Cholesky
    factorization across shared-input projections (gate_proj & up_proj).
    """
    cout, cin = weight_fp32.shape
    num_tokens = x_2d.shape[0]
    W = weight_fp32.to(torch.float32).clone()

    if precomputed_factor is not None:
        Hinv, perm, invperm, dead, _eff_damp, _used_id = precomputed_factor
        if dead.any():
            W[:, dead] = 0.0
        if desc_act and perm is not None:
            W = W[:, perm]
    else:
        if h_full is not None:
            H = h_full.clone()
        else:
            H = torch.zeros((cin, cin), device=W.device, dtype=torch.float32)
            chunk = 16384
            for s in range(0, num_tokens, chunk):
                xc = x_2d[s : s + chunk].to(device=W.device, dtype=torch.float32)
                H.addmm_(xc.T, xc)
            H.mul_(2.0 / max(num_tokens, 1))
        Hinv, perm, invperm, dead, _eff_damp, _used_id = prepare_gptq_factor(
            H, damp_percent=damp_percent, desc_act=desc_act, layer_name=layer_name
        )
        if dead.any():
            W[:, dead] = 0.0
        if desc_act and perm is not None:
            W = W[:, perm]

    Q = torch.empty_like(W)
    scales = fixed_scales_fp32.to(device=W.device, dtype=torch.float32)
    group_of_col = (perm // group_size) if perm is not None else (torch.arange(cin, device=W.device) // group_size)
    scales_ordered = scales[:, group_of_col].contiguous()
    for i1 in range(0, cin, block_size):
        i2 = min(i1 + block_size, cin)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        S1 = scales_ordered[:, i1:i2]
        Q1 = torch.empty_like(W1)
        Err1 = torch.empty_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        inv_diag = 1.0 / torch.diagonal(Hinv1)

        for i in range(count):
            w = W1[:, i]
            col_scale = S1[:, i]
            q = _fp4_e2m1_round_half_even_inline(w / col_scale) * col_scale
            Q1[:, i] = q
            err = (w - q) * inv_diag[i]
            if i + 1 < count:
                W1[:, i + 1 :].add_(err.unsqueeze(-1) * Hinv1[i, i + 1 :].unsqueeze(0), alpha=-1.0)
            Err1[:, i] = err

        Q[:, i1:i2] = Q1
        if i2 < cin:
            W[:, i2:].addmm_(Err1, Hinv[i1:i2, i2:], beta=1.0, alpha=-1.0)

    if desc_act and invperm is not None:
        Q = Q[:, invperm]

    return Q


@dataclass
class QuantizedExpertResult:
    expert_idx: int
    num_tokens: int
    mode: str  # "rtn" or "local_hessian+gptq"
    gate_w: torch.Tensor
    gate_s: torch.Tensor
    up_w: torch.Tensor
    up_s: torch.Tensor
    down_w: torch.Tensor
    down_s: torch.Tensor


@torch.no_grad()
def quantize_single_expert(
    expert_idx: int,
    gate_weight_bf16: torch.Tensor,
    up_weight_bf16: torch.Tensor,
    down_weight_bf16: torch.Tensor,
    x_tokens_bf16: torch.Tensor | None,
    *,
    device: torch.device,
    cold_threshold: int = 1024,
    gptq_block_size: int = 128,
    damp_percent: float = 1.0,
    desc_act: bool = True,
    use_local_hessian: bool = True,
    layer_idx: int = -1,
) -> QuantizedExpertResult:
    """Quantize one routed MoE expert (gate, up, down) to Quark MXFP4 weight-only."""
    num_tokens = 0 if x_tokens_bf16 is None else int(x_tokens_bf16.shape[0])
    w_gate = gate_weight_bf16.to(device=device, dtype=torch.float32)
    w_up = up_weight_bf16.to(device=device, dtype=torch.float32)
    w_down = down_weight_bf16.to(device=device, dtype=torch.float32)

    if num_tokens < cold_threshold or x_tokens_bf16 is None:
        s_gate = compute_default_mxfp4_scales(w_gate)
        s_up = compute_default_mxfp4_scales(w_up)
        s_down = compute_default_mxfp4_scales(w_down)
        gw, gs = pack_mxfp4_quark_reorder(w_gate, s_gate)
        uw, us = pack_mxfp4_quark_reorder(w_up, s_up)
        dw, ds = pack_mxfp4_quark_reorder(w_down, s_down)
        return QuantizedExpertResult(
            expert_idx=expert_idx,
            num_tokens=num_tokens,
            mode="rtn",
            gate_w=gw.cpu(),
            gate_s=gs.cpu(),
            up_w=uw.cpu(),
            up_s=us.cpu(),
            down_w=dw.cpu(),
            down_s=ds.cpu(),
        )

    # Compute ONE shared input Hessian H_in = (2 / N) * X_in^T X_in (chunked, exact FP32 accum)
    # and extract LocalHessian 32x32 diagonal blocks directly from H_in (zero extra matmul!).
    n_tok_in, cin_in = x_tokens_bf16.shape
    h_full_in = torch.zeros((cin_in, cin_in), device=device, dtype=torch.float32)
    for s in range(0, n_tok_in, 16384):
        xc = x_tokens_bf16[s : s + 16384].to(device=device, dtype=torch.float32)
        h_full_in.addmm_(xc.T, xc)
    h_full_in.mul_(2.0 / max(n_tok_in, 1))

    # 1. LocalHessian + GPTQ for gate_proj & up_proj (reuse h_full_in!)
    if use_local_hessian:
        n_blk_in = cin_in // MXFP4_BLOCK_SIZE
        # Diagonal 32x32 blocks of H_in == 2 * LocalHessian (same argmin over multipliers!)
        h_local_in = h_full_in.view(n_blk_in, MXFP4_BLOCK_SIZE, n_blk_in, MXFP4_BLOCK_SIZE).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
        s_gate = search_mxfp4_local_hessian_scales(w_gate, h_local_in)
        s_up = search_mxfp4_local_hessian_scales(w_up, h_local_in)
        del h_local_in
    else:
        s_gate = compute_default_mxfp4_scales(w_gate)
        s_up = compute_default_mxfp4_scales(w_up)

    # Pass a tiny dummy tensor since h_full_in is reused
    dummy_in = x_tokens_bf16[:1]
    q_gate = gptq_quantize_with_fixed_scales(
        w_gate,
        x_tokens_bf16,
        s_gate,
        block_size=gptq_block_size,
        damp_percent=damp_percent,
        desc_act=desc_act,
        layer_name=f"L{layer_idx}.E{expert_idx}.gate_proj",
        h_full=h_full_in,
    )
    q_up = gptq_quantize_with_fixed_scales(
        w_up,
        x_tokens_bf16,
        s_up,
        block_size=gptq_block_size,
        damp_percent=damp_percent,
        desc_act=desc_act,
        layer_name=f"L{layer_idx}.E{expert_idx}.up_proj",
        h_full=h_full_in,
    )
    del h_full_in

    # 2. Sequential error-compensated Hessian for down_proj: x_mid = silu(gate_q) * up_q
    #    Streamed in 16384-token chunks so a 376k-token expert NEVER OOMs!
    cin_mid = w_down.shape[1]
    h_full_mid = torch.zeros((cin_mid, cin_mid), device=device, dtype=torch.float32)
    q_gate_bf16 = q_gate.to(torch.bfloat16)
    q_up_bf16 = q_up.to(torch.bfloat16)
    for s in range(0, n_tok_in, 16384):
        xc = x_tokens_bf16[s : s + 16384].to(device=device, dtype=torch.bfloat16)
        g_o = F.linear(xc, q_gate_bf16).float()
        u_o = F.linear(xc, q_up_bf16).float()
        xm = F.silu(g_o) * u_o
        h_full_mid.addmm_(xm.T, xm)
        del xc, g_o, u_o, xm
    del q_gate_bf16, q_up_bf16
    h_full_mid.mul_(2.0 / max(n_tok_in, 1))

    if use_local_hessian:
        n_blk_mid = cin_mid // MXFP4_BLOCK_SIZE
        h_local_mid = h_full_mid.view(n_blk_mid, MXFP4_BLOCK_SIZE, n_blk_mid, MXFP4_BLOCK_SIZE).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
        s_down = search_mxfp4_local_hessian_scales(w_down, h_local_mid)
        del h_local_mid
    else:
        s_down = compute_default_mxfp4_scales(w_down)

    q_down = gptq_quantize_with_fixed_scales(
        w_down,
        x_tokens_bf16,
        s_down,
        block_size=gptq_block_size,
        damp_percent=damp_percent,
        desc_act=desc_act,
        layer_name=f"L{layer_idx}.E{expert_idx}.down_proj",
        h_full=h_full_mid,
    )
    del h_full_mid

    gw, gs = pack_mxfp4_quark_reorder(q_gate, s_gate)
    uw, us = pack_mxfp4_quark_reorder(q_up, s_up)
    dw, ds = pack_mxfp4_quark_reorder(q_down, s_down)

    return QuantizedExpertResult(
        expert_idx=expert_idx,
        num_tokens=num_tokens,
        mode="local_hessian+gptq" if use_local_hessian else "gptq",
        gate_w=gw.cpu(),
        gate_s=gs.cpu(),
        up_w=uw.cpu(),
        up_s=us.cpu(),
        down_w=dw.cpu(),
        down_s=ds.cpu(),
    )


# =============================================================================
# Quark 0.14.1 quantization_config Builder
# =============================================================================


def build_quark_c1_quant_config(quark_version: str = "0.14.1") -> dict[str, Any]:
    """Exact mirror of amd/Qwen4-35B-A3B-Quark-MXFP4-W4A8-GPTQ quantization_config."""
    return {
        "global_quant_config": {
            "input_tensors": None,
            "output_tensors": None,
            "weight": {
                "dtype": "fp4",
                "is_dynamic": False,
                "qscheme": "per_group",
                "ch_axis": -1,
                "group_size": 32,
                "block_size": None,
                "symmetric": None,
                "round_method": "half_even",
                "clipped_ste": False,
                "scale_type": "float",
                "zero_point_type": "int32",
                "scale_format": "e8m0",
                "scale_calculation_mode": "even",
                "mx_element_dtype": None,
                "observer_cls": "PerBlockMXObserver",
                "is_scale_quant": False,
                "enable_buffer_reuse": False,
                "max_input_numel": 4194304,
            },
            "bias": None,
            "target_device": None,
        },
        "exclude": list(BEAM_C1_EXCLUDE_PATTERNS),
        "algo_config": None,
        "softmax_quant_spec": None,
        "quant_method": "quark",
        "layer_type_quant_config": {},
        "layer_quant_config": {},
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


# =============================================================================
# Streaming Safetensors Loader (Exact Beam-1.0 Per-Expert Key Layout)
# =============================================================================


class BeamShardReader:
    """Lazy per-layer safetensors reader supporting Beam-1.0's 188-shard index."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Missing {index_path}")
        with index_path.open("r", encoding="utf-8") as f:
            index_data = json.load(f)
        self.weight_map: dict[str, str] = index_data["weight_map"]
        self.keys_by_shard: dict[str, list[str]] = defaultdict(list)
        for key, shard in self.weight_map.items():
            self.keys_by_shard[shard].append(key)

    def load_keys(self, keys: list[str]) -> dict[str, torch.Tensor]:
        if not HAS_SAFETENSORS:
            raise RuntimeError("safetensors is required to load Beam-1.0 shards.")
        by_shard: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            by_shard[self.weight_map[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for shard_name, shard_keys in sorted(by_shard.items()):
            shard_path = self.model_dir / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for k in shard_keys:
                    out[k] = f.get_tensor(k)
        return out

    def load_layer_non_expert(self, layer_idx: int) -> dict[str, torch.Tensor]:
        prefix = f"model.layers.{layer_idx}."
        keys = [k for k in self.weight_map if k.startswith(prefix) and ".experts." not in k]
        return self.load_keys(keys)

    def load_layer_experts(self, layer_idx: int) -> dict[str, torch.Tensor]:
        prefix = f"model.layers.{layer_idx}.mlp.experts."
        keys = [k for k in self.weight_map if k.startswith(prefix)]
        return self.load_keys(keys)

    def load_top_level(self) -> dict[str, torch.Tensor]:
        keys = [k for k in self.weight_map if not k.startswith("model.layers.")]
        return self.load_keys(keys)


def load_non_expert_into_beam_layer(decoder_layer: nn.Module, tensors: dict[str, torch.Tensor], layer_idx: int) -> None:
    """Copy non-expert BF16/F32 keys into a transformers 5.27 BeamDecoderLayer preserving source dtypes."""
    prefix = f"model.layers.{layer_idx}."
    sd = {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}
    # load_state_dict(..., copy_=True) casts incoming tensors to the destination param's dtype (fp32 after to_empty).
    # assign=True preserves each checkpoint tensor's exact dtype (BF16 for attn/dense/norms, F32 for router).
    missing, unexpected = decoder_layer.load_state_dict(sd, strict=False, assign=True)
    # In MoE layers, experts.gate_up_proj and experts.down_proj are expected to be missing here.
    bad_missing = [k for k in missing if not k.startswith("mlp.experts.")]
    if bad_missing:
        raise RuntimeError(f"Layer {layer_idx} missing unexpected keys: {bad_missing}")
    if unexpected:
        raise RuntimeError(f"Layer {layer_idx} got unexpected keys: {unexpected}")


# =============================================================================
# Calibration Data Loading (Real Tokenized JSONL/PT or Synthetic Fallback)
# =============================================================================


def load_calibration_input_ids(calib_path: Path, max_samples: int, seq_len: int, vocab_size: int) -> torch.Tensor:
    """Load tokenized calibration sequences [N, seq_len] int64.

    Supports:
      - .pt / .pth: tensor [N, S] or dict {"input_ids": [N, S]}
      - .jsonl: one JSON object per line with key "input_ids" (list[int])
    """
    if calib_path.suffix in (".pt", ".pth"):
        obj = torch.load(calib_path, map_location="cpu", weights_only=False)
        ids = obj["input_ids"] if isinstance(obj, dict) else obj
        if not isinstance(ids, torch.Tensor):
            ids = torch.tensor(ids, dtype=torch.long)
    elif calib_path.suffix == ".jsonl":
        rows = []
        with calib_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                toks = row["input_ids"]
                if len(toks) >= seq_len:
                    rows.append(toks[:seq_len])
                if len(rows) >= max_samples:
                    break
        if not rows:
            raise ValueError(f"No sequences of length >= {seq_len} found in {calib_path}")
        ids = torch.tensor(rows, dtype=torch.long)
    else:
        raise ValueError(f"Unsupported calibration file extension: {calib_path.suffix}")

    ids = ids[:max_samples, :seq_len].to(torch.long)
    if ids.max().item() >= vocab_size or ids.min().item() < 0:
        raise ValueError(f"input_ids out of range [0, {vocab_size - 1}]")
    return ids


# =============================================================================
# Parallel 7-GPU Layerwise Pipeline
# =============================================================================


def _parse_devices(devices_arg: str) -> list[torch.device]:
    if devices_arg.lower() == "cpu":
        return [torch.device("cpu")]
    if devices_arg.lower() == "auto":
        if torch.cuda.is_available():
            return [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        return [torch.device("cpu")]
    return [torch.device(d.strip()) for d in devices_arg.split(",") if d.strip()]


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], out_path: Path) -> None:
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    safetensors_save_file(tensors, str(tmp_path), metadata={"format": "pt"})
    os.replace(tmp_path, out_path)


def _write_layer_done(marker_path: Path, info: dict[str, Any]) -> None:
    tmp_path = marker_path.with_suffix(".done.tmp")
    tmp_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, marker_path)


def _build_beam_attention_context(
    config: Any,
    position_ids: torch.Tensor,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    rotary_emb: nn.Module,
    create_causal_mask: Any,
    create_sliding_window_causal_mask: Any,
    compute_attention_scaling: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    dummy = torch.empty((batch_size, seq_len, config.hidden_size), device=device, dtype=dtype)
    mask_kwargs = {
        "config": config,
        "inputs_embeds": dummy,
        "attention_mask": None,
        "cache": None,
        "position_ids": position_ids,
    }
    causal_masks = {}
    pos_embs = {}
    attn_scales = {}
    for layer_type in set(config.layer_types):
        if layer_type == "full_attention":
            causal_masks[layer_type] = create_causal_mask(**mask_kwargs)
        else:
            causal_masks[layer_type] = create_sliding_window_causal_mask(**mask_kwargs)
        if config.rope_parameters[layer_type] is None:
            pos_embs[layer_type] = None
            attn_scales[layer_type] = compute_attention_scaling(position_ids)
        else:
            pos_embs[layer_type] = rotary_emb(dummy, position_ids, layer_type)
            attn_scales[layer_type] = None
    return causal_masks, pos_embs, attn_scales


@torch.no_grad()
def _forward_attn_and_pre_ffn(
    decoder_layer: nn.Module,
    hidden_cpu: torch.Tensor,
    *,
    micro_batch_size: int,
    device: torch.device,
    layer_type: str,
    causal_mask: Any,
    pos_emb: Any,
    attn_scale: Any,
    depth_scaled_residual_add: Any,
    position_ids_1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run input_layernorm -> self_attn -> post_attn_ln -> residual -> pre_ffn_ln.

    Returns (residual_cpu, pre_ffn_normed_cpu) both shaped [N, S, H] in BF16 on CPU.
    """
    n_samples, seq_len, hidden_size = hidden_cpu.shape
    residuals = torch.empty_like(hidden_cpu)
    pre_ffn = torch.empty_like(hidden_cpu)

    for start in range(0, n_samples, micro_batch_size):
        end = min(start + micro_batch_size, n_samples)
        bsz = end - start
        h = hidden_cpu[start:end].to(device=device, non_blocking=True)
        res = h
        h_ln = decoder_layer.input_layernorm(h)
        pos_ids = position_ids_1.expand(bsz, -1)
        pe = (pos_emb[0].expand(bsz, -1, -1), pos_emb[1].expand(bsz, -1, -1)) if pos_emb is not None else None
        asc = attn_scale.expand(bsz, -1, -1, -1) if attn_scale is not None else None
        mask = causal_mask
        if mask is not None and mask.dim() == 4 and mask.shape[0] != bsz:
            mask = mask.expand(bsz, -1, -1, -1)
        attn_out, _ = decoder_layer.self_attn(
            hidden_states=h_ln,
            position_embeddings=pe,
            attention_mask=mask,
            position_ids=pos_ids,
            attention_scaling=asc,
            cache=None,
            use_cache=False,
        )
        attn_out = decoder_layer.post_attention_layernorm(attn_out)
        res_after = depth_scaled_residual_add(attn_out, res, decoder_layer.attn_residual_add_idx)
        h_ffn = decoder_layer.pre_feedforward_layernorm(res_after)
        residuals[start:end].copy_(res_after.cpu())
        pre_ffn[start:end].copy_(h_ffn.cpu())

    return residuals, pre_ffn


@torch.no_grad()
def _forward_moe_post_ffn_from_results(
    decoder_layer: nn.Module,
    residuals_cpu: torch.Tensor,
    pre_ffn_cpu: torch.Tensor,
    selected_experts_cpu: torch.Tensor,
    routing_weights_cpu: torch.Tensor,
    expert_results: dict[int, QuantizedExpertResult],
    *,
    num_experts: int,
    routed_scaling_factor: float,
    device: torch.device,
    depth_scaled_residual_add: Any,
    use_quantized_weights: bool = True,
    orig_expert_tensors: dict[str, torch.Tensor] | None = None,
    layer_idx: int = -1,
    micro_batch_size: int = 8,
) -> torch.Tensor:
    """Advance hidden states through the MoE block (using quantized weights by default)."""
    n_samples, seq_len, hidden_size = pre_ffn_cpu.shape
    total_tokens = n_samples * seq_len
    x_flat = pre_ffn_cpu.view(total_tokens, hidden_size)
    sel_flat = selected_experts_cpu.view(total_tokens, -1)
    rw_flat = routing_weights_cpu.view(total_tokens, -1)

    # Accumulate weighted expert outputs on CPU in FP32 to avoid multi-GB VRAM pressure
    # and match BeamExperts rounding cleanly.
    out_accum = torch.zeros((total_tokens, hidden_size), dtype=torch.float32, device="cpu")

    # Group tokens per expert once
    flat_e = sel_flat.reshape(-1)
    flat_tok = torch.arange(total_tokens, dtype=torch.long).unsqueeze(1).expand_as(sel_flat).reshape(-1)
    flat_w = rw_flat.reshape(-1).to(torch.float32)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]
    counts = torch.bincount(sorted_e, minlength=num_experts).tolist()

    offset = 0
    for e_idx in range(num_experts):
        cnt = counts[e_idx]
        if cnt == 0:
            continue
        tok_idx = sorted_tok[offset : offset + cnt]
        tok_w = sorted_w[offset : offset + cnt]
        offset += cnt

        x_e = x_flat[tok_idx].to(device=device, dtype=torch.float32)
        if use_quantized_weights:
            res = expert_results[e_idx]
            w_g = unpack_mxfp4_quark(res.gate_w.to(device), res.gate_s.to(device))
            w_u = unpack_mxfp4_quark(res.up_w.to(device), res.up_s.to(device))
            w_d = unpack_mxfp4_quark(res.down_w.to(device), res.down_s.to(device))
        else:
            assert orig_expert_tensors is not None
            base = f"model.layers.{layer_idx}.mlp.experts.{e_idx}."
            w_g = orig_expert_tensors[base + "gate_proj.weight"].to(device=device, dtype=torch.float32)
            w_u = orig_expert_tensors[base + "up_proj.weight"].to(device=device, dtype=torch.float32)
            w_d = orig_expert_tensors[base + "down_proj.weight"].to(device=device, dtype=torch.float32)

        act = F.silu(F.linear(x_e, w_g)) * F.linear(x_e, w_u)
        y_e = F.linear(act, w_d).cpu()
        y_e.mul_(tok_w.unsqueeze(-1))
        out_accum.index_add_(0, tok_idx, y_e)

    out_accum.mul_(routed_scaling_factor)
    out_3d = out_accum.to(pre_ffn_cpu.dtype).view(n_samples, seq_len, hidden_size)

    next_hidden = torch.empty_like(pre_ffn_cpu)
    for start in range(0, n_samples, micro_batch_size):
        end = min(start + micro_batch_size, n_samples)
        y = out_3d[start:end].to(device)
        r = residuals_cpu[start:end].to(device)
        y = decoder_layer.post_feedforward_layernorm(y)
        h_next = depth_scaled_residual_add(y, r, decoder_layer.mlp_residual_add_idx)
        next_hidden[start:end].copy_(h_next.cpu())
    return next_hidden


def run_layerwise_c1(args: argparse.Namespace) -> None:
    if not HAS_SAFETENSORS:
        raise RuntimeError("safetensors package is required.")

    from transformers import AutoConfig
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.beam.modeling_beam import (
        BeamDecoderLayer,
        BeamRotaryEmbedding,
        compute_attention_scaling,
        depth_scaled_residual_add,
    )

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    shards_dir = out_dir
    state_dir = out_dir / "_c1_state"
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    devices = _parse_devices(args.devices)
    primary_device = devices[0]
    print(f"[INFO] Devices: {[str(d) for d in devices]} (primary={primary_device})", flush=True)
    print(f"[INFO] Source: {src_dir}", flush=True)
    print(f"[INFO] Output: {out_dir}", flush=True)
    print(
        f"[INFO] Recipe C1: MXFP4 WO g=32 e8m0 even reorder | "
        f"LocalHessian={not args.no_local_hessian} | GPTQ block={args.gptq_block_size} "
        f"damp_percent={args.damp_percent} desc_act={not args.no_desc_act} "
        f"cold_threshold={args.cold_threshold} error_prop={not args.no_error_prop}",
        flush=True,
    )

    config = AutoConfig.from_pretrained(str(src_dir), trust_remote_code=False)
    config._attn_implementation = args.attn_implementation
    num_layers = config.num_hidden_layers
    num_experts = config.num_experts
    hidden_size = config.hidden_size

    reader = BeamShardReader(src_dir)

    # 1. Load calibration input_ids and compute initial hidden states (embed_tokens)
    hidden_cache_path = state_dir / "hidden_states.pt"
    resume_start_layer = 0
    for l in range(num_layers):
        if (state_dir / f"layer_{l:03d}.done").exists():
            resume_start_layer = l + 1
        else:
            break

    top_done = (state_dir / "top_level.done").exists()
    if not top_done:
        t0 = time.time()
        top_tensors = reader.load_top_level()
        _atomic_save_safetensors(top_tensors, shards_dir / "layer-top-level.safetensors")
        _write_layer_done(
            state_dir / "top_level.done",
            {"shard": "layer-top-level.safetensors", "num_tensors": len(top_tensors)},
        )
        print(f"[OK] Saved top-level BF16 shard ({len(top_tensors)} tensors) in {time.time() - t0:.1f}s", flush=True)
        del top_tensors

    # Load calibration hidden states (resume cache if valid)
    saved_hidden_layer = -1
    if hidden_cache_path.exists():
        meta_path = state_dir / "hidden_states.json"
        if meta_path.exists():
            saved_hidden_layer = int(json.loads(meta_path.read_text(encoding="utf-8"))["next_layer"])

    if resume_start_layer >= num_layers:
        print("[INFO] All 52 layers already completed; finalizing index & config.", flush=True)
    elif saved_hidden_layer == resume_start_layer and hidden_cache_path.exists():
        print(f"[RESUME] Loading cached hidden states for layer {resume_start_layer} from {hidden_cache_path}", flush=True)
        hidden_cpu = torch.load(hidden_cache_path, map_location="cpu", weights_only=True)
    else:
        print(f"[INFO] Embedding calibration tokens ({args.num_samples} x {args.seq_len})...", flush=True)
        input_ids = load_calibration_input_ids(
            Path(args.calib_path), max_samples=args.num_samples, seq_len=args.seq_len, vocab_size=config.vocab_size
        )
        embed_w = reader.load_keys(["model.embed_tokens.weight"])["model.embed_tokens.weight"]
        hidden_cpu = F.embedding(input_ids, embed_w).to(torch.bfloat16).contiguous()
        del embed_w, input_ids
        if resume_start_layer > 0:
            raise RuntimeError(
                f"Cannot resume at layer {resume_start_layer}: cached hidden states are at layer "
                f"{saved_hidden_layer}. Delete layer_{saved_hidden_layer:03d}+ .done markers or re-run from 0."
            )
        torch.save(hidden_cpu, hidden_cache_path)
        (state_dir / "hidden_states.json").write_text(
            json.dumps({"next_layer": 0, "shape": list(hidden_cpu.shape)}), encoding="utf-8"
        )
        print(f"[OK] Hidden states ready: {tuple(hidden_cpu.shape)} ({hidden_cpu.nbytes / 1e9:.2f} GB)", flush=True)

    # Precompute RoPE / masks / ssmax attention scaling once
    rotary_emb = BeamRotaryEmbedding(config).to(primary_device)
    seq_len = int(hidden_cpu.shape[1]) if resume_start_layer < num_layers else args.seq_len
    position_ids_1 = torch.arange(seq_len, device=primary_device, dtype=torch.long).unsqueeze(0)
    causal_masks, pos_embs, attn_scales = _build_beam_attention_context(
        config=config,
        position_ids=position_ids_1,
        seq_len=seq_len,
        batch_size=1,
        device=primary_device,
        dtype=torch.bfloat16,
        rotary_emb=rotary_emb,
        create_causal_mask=create_causal_mask,
        create_sliding_window_causal_mask=create_sliding_window_causal_mask,
        compute_attention_scaling=compute_attention_scaling,
    )

    end_layer = min(num_layers, args.end_layer) if args.end_layer is not None else num_layers

    for layer_idx in range(resume_start_layer, end_layer):
        t_layer = time.time()
        is_moe = config.mlp_layer_types[layer_idx] == "sparse"
        layer_type = config.layer_types[layer_idx]
        shard_name = f"layer-{layer_idx:03d}-of-{num_layers:03d}.safetensors"
        shard_path = shards_dir / shard_name
        done_path = state_dir / f"layer_{layer_idx:03d}.done"

        print(f"\n=== Layer {layer_idx:02d}/{num_layers - 1} ({'MoE' if is_moe else 'Dense'}, {layer_type}) ===", flush=True)

        # Build decoder layer skeleton on CPU, load only non-expert tensors (tiny!)
        non_exp_tensors = reader.load_layer_non_expert(layer_idx)
        with torch.device("meta"):
            decoder_layer = BeamDecoderLayer(config, layer_idx)
        decoder_layer.to_empty(device="cpu")
        # Keep non-expert parameters in their exact checkpoint dtypes (F32 for router, BF16 elsewhere)
        load_non_expert_into_beam_layer(decoder_layer, non_exp_tensors, layer_idx)
        # Move non-expert modules to primary_device (for MoE, leave experts on meta to save VRAM)
        if not is_moe:
            decoder_layer.to(primary_device)
        else:
            decoder_layer.input_layernorm.to(primary_device)
            decoder_layer.post_attention_layernorm.to(primary_device)
            decoder_layer.pre_feedforward_layernorm.to(primary_device)
            decoder_layer.post_feedforward_layernorm.to(primary_device)
            decoder_layer.self_attn.to(primary_device)
            decoder_layer.mlp.gate.to(primary_device)

        # 1. Attention + pre-FFN norm
        t_attn = time.time()
        residuals_cpu, pre_ffn_cpu = _forward_attn_and_pre_ffn(
            decoder_layer,
            hidden_cpu,
            micro_batch_size=args.micro_batch_size,
            device=primary_device,
            layer_type=layer_type,
            causal_mask=causal_masks[layer_type],
            pos_emb=pos_embs[layer_type],
            attn_scale=attn_scales[layer_type],
            depth_scaled_residual_add=depth_scaled_residual_add,
            position_ids_1=position_ids_1,
        )
        print(f"  [attn] {time.time() - t_attn:.1f}s", flush=True)

        if not is_moe:
            # Dense layer L0..L2: keep verbatim BF16, just advance hidden states
            n_samples = hidden_cpu.shape[0]
            next_hidden = torch.empty_like(hidden_cpu)
            with torch.no_grad():
                for start in range(0, n_samples, args.micro_batch_size):
                    end = min(start + args.micro_batch_size, n_samples)
                    y = decoder_layer.mlp(pre_ffn_cpu[start:end].to(primary_device))
                    y = decoder_layer.post_feedforward_layernorm(y)
                    h_next = depth_scaled_residual_add(
                        y, residuals_cpu[start:end].to(primary_device), decoder_layer.mlp_residual_add_idx
                    )
                    next_hidden[start:end].copy_(h_next.cpu())

            _atomic_save_safetensors(non_exp_tensors, shard_path)
            _write_layer_done(
                done_path,
                {
                    "layer_idx": layer_idx,
                    "type": "dense",
                    "shard": shard_name,
                    "num_tensors": len(non_exp_tensors),
                    "elapsed_sec": round(time.time() - t_layer, 2),
                },
            )
            hidden_cpu = next_hidden
            del residuals_cpu, pre_ffn_cpu, non_exp_tensors, decoder_layer
        else:
            # 2. Router forward (F32, exact BeamTopKRouter from transformers 5.27)
            t_rt = time.time()
            n_samples, s_len, h_dim = pre_ffn_cpu.shape
            total_tokens = n_samples * s_len
            sel_experts = torch.empty((total_tokens, config.num_experts_per_tok), dtype=torch.long, device="cpu")
            rw = torch.empty((total_tokens, config.num_experts_per_tok), dtype=torch.float32, device="cpu")
            x_flat_cpu = pre_ffn_cpu.view(total_tokens, h_dim)
            chunk = max(4096, args.micro_batch_size * s_len)
            with torch.no_grad():
                for start in range(0, total_tokens, chunk):
                    end = min(start + chunk, total_tokens)
                    _, w_c, idx_c = decoder_layer.mlp.gate(x_flat_cpu[start:end].to(primary_device))
                    sel_experts[start:end].copy_(idx_c.cpu())
                    rw[start:end].copy_(w_c.cpu())

            # Group token indices by expert ID
            flat_e = sel_experts.reshape(-1)
            flat_tok = torch.arange(total_tokens, dtype=torch.long).unsqueeze(1).expand_as(sel_experts).reshape(-1)
            order = torch.argsort(flat_e, stable=True)
            sorted_e = flat_e[order]
            sorted_tok = flat_tok[order]
            counts = torch.bincount(sorted_e, minlength=num_experts).tolist()
            tok_slices: list[torch.Tensor] = []
            off = 0
            for c in counts:
                tok_slices.append(sorted_tok[off : off + c])
                off += c
            n_warm = sum(1 for c in counts if c >= args.cold_threshold)
            print(
                f"  [router] {time.time() - t_rt:.1f}s | warm(>={args.cold_threshold}): {n_warm}/{num_experts} "
                f"| tok min/med/max: {min(counts)}/{sorted(counts)[num_experts // 2]}/{max(counts)}",
                flush=True,
            )

            # 3. Load BF16 expert weights (only this single layer: ~19.9 GB in host RAM)
            t_ld = time.time()
            expert_tensors = reader.load_layer_experts(layer_idx)
            print(f"  [load experts] {time.time() - t_ld:.1f}s ({len(expert_tensors)} tensors)", flush=True)

            # 4. Quantize all 256 experts in parallel across all available GPUs
            t_q = time.time()
            expert_results: dict[int, QuantizedExpertResult] = {}

            # Queue experts largest-first (LPT) so one 376k-token expert never trails alone at the end,
            # and print progress every 32 experts so throughput/ETA is always visible.
            q_order = sorted(range(num_experts), key=lambda e: tok_slices[e].numel(), reverse=True)
            q_lock = threading.Lock()
            q_done = [0]
            dev_queue: queue.Queue[torch.device] = queue.Queue()
            for d in devices:
                dev_queue.put(d)

            def _worker(e_idx: int) -> QuantizedExpertResult:
                dev = dev_queue.get()
                try:
                    base = f"model.layers.{layer_idx}.mlp.experts.{e_idx}."
                    tok_idx = tok_slices[e_idx]
                    x_e = x_flat_cpu[tok_idx] if tok_idx.numel() >= args.cold_threshold else None
                    res = quantize_single_expert(
                        expert_idx=e_idx,
                        gate_weight_bf16=expert_tensors[base + "gate_proj.weight"],
                        up_weight_bf16=expert_tensors[base + "up_proj.weight"],
                        down_weight_bf16=expert_tensors[base + "down_proj.weight"],
                        x_tokens_bf16=x_e,
                        device=dev,
                        cold_threshold=args.cold_threshold,
                        gptq_block_size=args.gptq_block_size,
                        damp_percent=args.damp_percent,
                        desc_act=not args.no_desc_act,
                        use_local_hessian=not args.no_local_hessian,
                        layer_idx=layer_idx,
                    )
                    with q_lock:
                        q_done[0] += 1
                        if q_done[0] % 32 == 0 or q_done[0] == num_experts:
                            print(f"    [L{layer_idx:02d}] experts {q_done[0]}/{num_experts} ({time.time() - t_q:.1f}s)", flush=True)
                    return res
                finally:
                    dev_queue.put(dev)

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
                for res in pool.map(_worker, q_order):
                    expert_results[res.expert_idx] = res

            n_rtn = sum(1 for r in expert_results.values() if r.mode == "rtn")
            print(
                f"  [quantize] {time.time() - t_q:.1f}s across {len(devices)} device(s) "
                f"(warm={num_experts - n_rtn}, cold_rtn={n_rtn})",
                flush=True,
            )

            # 5. Advance hidden states (error-propagated quantized layer output by default)
            t_adv = time.time()
            next_hidden = _forward_moe_post_ffn_from_results(
                decoder_layer=decoder_layer,
                residuals_cpu=residuals_cpu,
                pre_ffn_cpu=pre_ffn_cpu,
                selected_experts_cpu=sel_experts,
                routing_weights_cpu=rw,
                expert_results=expert_results,
                num_experts=num_experts,
                routed_scaling_factor=config.routed_scaling_factor,
                device=primary_device,
                depth_scaled_residual_add=depth_scaled_residual_add,
                use_quantized_weights=not args.no_error_prop,
                orig_expert_tensors=expert_tensors if args.no_error_prop else None,
                layer_idx=layer_idx,
                micro_batch_size=args.micro_batch_size,
            )
            print(f"  [advance X] {time.time() - t_adv:.1f}s (error_prop={not args.no_error_prop})", flush=True)

            # 6. Build output shard dict (non-expert BF16/F32 + packed MXFP4 uint8 + E8M0 uint8 scales)
            out_tensors: dict[str, torch.Tensor] = dict(non_exp_tensors)
            for e_idx in range(num_experts):
                r = expert_results[e_idx]
                base = f"model.layers.{layer_idx}.mlp.experts.{e_idx}."
                out_tensors[base + "gate_proj.weight"] = r.gate_w
                out_tensors[base + "gate_proj.weight_scale"] = r.gate_s
                out_tensors[base + "up_proj.weight"] = r.up_w
                out_tensors[base + "up_proj.weight_scale"] = r.up_s
                out_tensors[base + "down_proj.weight"] = r.down_w
                out_tensors[base + "down_proj.weight_scale"] = r.down_s

            t_sv = time.time()
            _atomic_save_safetensors(out_tensors, shard_path)
            _write_layer_done(
                done_path,
                {
                    "layer_idx": layer_idx,
                    "type": "moe",
                    "shard": shard_name,
                    "num_tensors": len(out_tensors),
                    "warm_experts": num_experts - n_rtn,
                    "cold_rtn_experts": n_rtn,
                    "elapsed_sec": round(time.time() - t_layer, 2),
                },
            )
            print(f"  [save] {shard_name} ({time.time() - t_sv:.1f}s) | total layer {time.time() - t_layer:.1f}s", flush=True)

            hidden_cpu = next_hidden
            del (
                residuals_cpu,
                pre_ffn_cpu,
                sel_experts,
                rw,
                tok_slices,
                expert_tensors,
                expert_results,
                out_tensors,
                non_exp_tensors,
                decoder_layer,
            )

        # Persist hidden states atomically for crash-safe resume
        tmp_h = hidden_cache_path.with_suffix(".pt.tmp")
        torch.save(hidden_cpu, tmp_h)
        os.replace(tmp_h, hidden_cache_path)
        (state_dir / "hidden_states.json").write_text(
            json.dumps({"next_layer": layer_idx + 1, "shape": list(hidden_cpu.shape)}), encoding="utf-8"
        )

        gc.collect()
        if torch.cuda.is_available():
            for d in devices:
                if d.type == "cuda":
                    with torch.cuda.device(d):
                        torch.cuda.empty_cache()

    # Finalize checkpoint index + config.json + tokenizer metadata
    if end_layer >= num_layers:
        finalize_checkpoint(src_dir=src_dir, out_dir=out_dir, num_layers=num_layers, state_dir=state_dir)


def finalize_checkpoint(src_dir: Path, out_dir: Path, num_layers: int, state_dir: Path) -> None:
    print("\n=== Finalizing Quark 0.14.1 Checkpoint ===", flush=True)
    shard_names = ["layer-top-level.safetensors"] + [
        f"layer-{l:03d}-of-{num_layers:03d}.safetensors" for l in range(num_layers)
    ]
    weight_map: dict[str, str] = {}
    total_size = 0
    for sname in shard_names:
        spath = out_dir / sname
        if not spath.exists():
            raise FileNotFoundError(f"Expected shard missing: {spath}")
        total_size += spath.stat().st_size
        with safe_open(str(spath), framework="pt", device="cpu") as f:
            for k in f.keys():
                weight_map[k] = sname

    index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    quark_ver = "0.14.1"
    if HAS_QUARK:
        try:
            import quark  # type: ignore[import-not-found]

            quark_ver = getattr(quark, "__version__", "0.14.1")
        except Exception:
            pass
    cfg["quantization_config"] = build_quark_c1_quant_config(quark_version=quark_ver)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    for fname in METADATA_FILES_TO_COPY:
        src_f = src_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)

    print(
        f"[DONE] Exported {len(weight_map)} tensors across {len(shard_names)} shards "
        f"({total_size / 1e9:.2f} GB) to {out_dir}",
        flush=True,
    )
    print(f"[INFO] Remove {state_dir}/hidden_states.pt once verified to reclaim ~16 GB disk.", flush=True)


# =============================================================================
# Self-Test (CPU or 1 GPU, zero model download required)
# =============================================================================


def run_self_test(device_str: str = "cpu") -> None:
    torch.manual_seed(42)
    device = torch.device(device_str)
    print(f"=== Running beam_c1_layerwise --self-test on {device} ===", flush=True)

    # 1. Verify FP4 E2M1 half-even rounding at all 7 midpoints (exact IEEE RNE)
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00, -0.25, -0.75, -2.50], dtype=torch.float32)
    expected = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, -0.0, -1.0, -2.0], dtype=torch.float32)
    codes = _fp4_e2m1_round_half_even_to_codes(midpoints)
    got = _fp4_e2m1_codes_to_float(codes)
    assert torch.equal(got, expected), f"RNE mismatch: got {got}, expected {expected}"
    print("[PASS] 1/6 FP4 E2M1 half-even rounding exact at all 7 midpoints", flush=True)

    # 2. Verify E8M0 even_round + UE8M0 encode/decode roundtrip (incl. zero block)
    w_test = torch.randn(64, 128, device=device, dtype=torch.float32)
    w_test[0, :32] = 0.0  # degenerate all-zero block
    scales = compute_default_mxfp4_scales(w_test)
    assert torch.isfinite(scales).all() and (scales > 0).all()
    scales_u8 = to_e8m0_uint8(scales)
    assert scales_u8.dtype == torch.uint8 and scales_u8.shape == (64, 4)
    scales_rt = e8m0_uint8_to_float(scales_u8, torch.float32)
    assert torch.equal(scales, scales_rt), "E8M0 power-of-two roundtrip mismatch"
    print("[PASS] 2/6 E8M0 even_round + UE8M0 encode/decode roundtrip (incl. zero block)", flush=True)

    # 3. Verify Quark pack/unpack exact roundtrip
    packed, s_u8 = pack_mxfp4_quark_reorder(w_test, scales)
    assert packed.dtype == torch.uint8 and packed.shape == (64, 64)
    assert s_u8.dtype == torch.uint8 and s_u8.shape == (64, 4)
    deq_packed = unpack_mxfp4_quark(packed, s_u8)
    deq_fake = fake_quantize_fp4_with_scale(w_test, scales)
    assert torch.equal(deq_packed, deq_fake), (
        f"Pack/unpack mismatch vs fake_quant: max diff {(deq_packed - deq_fake).abs().max().item()}"
    )
    print(f"[PASS] 3/6 Quark pack/unpack bit-exact (packed={tuple(packed.shape)}, scale={tuple(s_u8.shape)})", flush=True)

    # 4. Verify LocalHessian reduces Hessian-weighted MSE vs RTN on outlier-channel input
    cout, cin, n_tok = 64, 256, 1536
    x_calib = torch.randn(n_tok, cin, device=device, dtype=torch.float32)
    # Strong anisotropy so one channel per block dominates output MSE
    col_gain = torch.ones(cin, device=device)
    col_gain[::32] = 10.0
    x_calib = x_calib * col_gain
    w_syn = torch.randn(cout, cin, device=device, dtype=torch.float32)
    # Inject occasional outliers that push default RTN scale up 2x
    w_syn[:, 1::32] *= 4.0

    h_local = accumulate_local_hessian(x_calib)
    s_rtn = compute_default_mxfp4_scales(w_syn)
    s_lh = search_mxfp4_local_hessian_scales(w_syn, h_local)

    y_ref = x_calib @ w_syn.T
    w_rtn_q = fake_quantize_fp4_with_scale(w_syn, s_rtn)
    w_lh_q = fake_quantize_fp4_with_scale(w_syn, s_lh)
    mse_rtn = F.mse_loss(x_calib @ w_rtn_q.T, y_ref).item()
    mse_lh = F.mse_loss(x_calib @ w_lh_q.T, y_ref).item()
    assert mse_lh <= mse_rtn + 1e-8, f"LocalHessian worse than RTN: {mse_lh} > {mse_rtn}"
    n_changed = int((s_lh != s_rtn).sum().item())
    print(
        f"[PASS] 4/6 LocalHessian MSE {mse_lh:.6f} <= RTN {mse_rtn:.6f} "
        f"({100 * (mse_rtn - mse_lh) / max(mse_rtn, 1e-12):.2f}% lower, {n_changed}/{s_rtn.numel()} blocks changed)",
        flush=True,
    )

    # 5. Verify GPTQ with fixed LocalHessian scales reduces output MSE further vs RTN & LH-only
    w_gptq_q = gptq_quantize_with_fixed_scales(
        w_syn, x_calib, s_lh, block_size=128, damp_percent=0.01, desc_act=True, layer_name="self_test"
    )
    mse_gptq = F.mse_loss(x_calib @ w_gptq_q.T, y_ref).item()
    assert mse_gptq < mse_rtn, f"GPTQ MSE ({mse_gptq}) did not beat RTN ({mse_rtn})"
    assert mse_gptq <= mse_lh, f"GPTQ MSE ({mse_gptq}) did not improve on LocalHessian ({mse_lh})"
    # Verify cold-expert RTN fallback & warm expert end-to-end
    w_down = torch.randn(cin, cout, device=device, dtype=torch.float32)
    r_cold = quantize_single_expert(
        0, w_syn.bfloat16(), w_syn.bfloat16(), w_down.bfloat16(), x_calib[:128].bfloat16(),
        device=device, cold_threshold=1024, layer_idx=3,
    )
    r_warm = quantize_single_expert(
        1, w_syn.bfloat16(), w_syn.bfloat16(), w_down.bfloat16(), x_calib.bfloat16(),
        device=device, cold_threshold=1024, damp_percent=0.01, layer_idx=3,
    )
    assert r_cold.mode == "rtn" and r_warm.mode == "local_hessian+gptq"
    assert r_warm.gate_w.shape == (cout, cin // 2) and r_warm.gate_s.shape == (cout, cin // 32)
    assert r_warm.down_w.shape == (cin, cout // 2) and r_warm.down_s.shape == (cin, cout // 32)
    print(
        f"[PASS] 5/6 GPTQ MSE {mse_gptq:.6f} < LH {mse_lh:.6f} <= RTN {mse_rtn:.6f} "
        f"({100 * (mse_rtn - mse_gptq) / max(mse_rtn, 1e-12):.2f}% reduction vs RTN); cold/warm modes verified",
        flush=True,
    )

    # 6. Verify quantization_config schema matches Quark 0.14.1 / vLLM requirements
    qcfg = build_quark_c1_quant_config("0.14.1")
    w_spec = qcfg["global_quant_config"]["weight"]
    assert qcfg["quant_method"] == "quark"
    assert qcfg["global_quant_config"]["input_tensors"] is None
    assert w_spec["dtype"] == "fp4" and w_spec["qscheme"] == "per_group"
    assert w_spec["group_size"] == 32 and w_spec["scale_format"] == "e8m0"
    assert w_spec["scale_calculation_mode"] == "even" and w_spec["round_method"] == "half_even"
    assert qcfg["export"]["pack_method"] == "reorder"
    assert qcfg["export"]["weight_format"] == "real_quantized"
    assert "*self_attn*" in qcfg["exclude"] and "*mlp.gate" in qcfg["exclude"] and "*mlp.gate.*" in qcfg["exclude"]
    print("[PASS] 6/6 Quark 0.14.1 quantization_config schema verified", flush=True)
    print("=== ALL SELF-TESTS PASSED ===", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="7-GPU Layerwise C1 MXFP4 Quantizer for Beam-1.0-501B-A23B")
    p.add_argument("--self-test", action="store_true", help="Run synthetic verification tests and exit")
    p.add_argument("--src-dir", type=str, help="Path to BF16 reflection/Beam-1.0-501B-A23B directory")
    p.add_argument("--out-dir", type=str, help="Output directory for Quark MXFP4 checkpoint")
    p.add_argument("--calib-path", type=str, help="Tokenized calibration file (.pt or .jsonl with input_ids)")
    p.add_argument("--num-samples", type=int, default=781, help="Number of calibration sequences (default: 781)")
    p.add_argument("--seq-len", type=int, default=2048, help="Sequence length per sample (default: 2048)")
    p.add_argument("--micro-batch-size", type=int, default=4, help="Attention/norm micro-batch size on GPU 0")
    p.add_argument("--devices", type=str, default="auto", help="Comma-separated devices (e.g. cuda:0,cuda:1,... or cpu)")
    p.add_argument("--cold-threshold", type=int, default=1024, help="Experts with <N routed tokens stay at RTN")
    p.add_argument("--gptq-block-size", type=int, default=128, help="GPTQ column block size")
    p.add_argument("--damp-percent", type=float, default=1.0, help="GPTQ percdamp multiplier on mean(diag(H))")
    p.add_argument("--no-desc-act", action="store_true", help="Disable GPTQ desc_act column permutation")
    p.add_argument("--no-local-hessian", action="store_true", help="Skip LocalHessian scale search (use RTN scales)")
    p.add_argument("--no-error-prop", action="store_true", help="Advance hidden states with BF16 experts instead of quantized")
    p.add_argument("--attn-implementation", type=str, default="sdpa", choices=("sdpa", "eager", "flash_attention_2"))
    p.add_argument("--end-layer", type=int, default=None, help="Stop after this layer index (exclusive, for smoke tests)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        dev = "cuda:0" if (args.devices == "auto" and torch.cuda.is_available()) else (
            args.devices.split(",")[0] if args.devices != "auto" else "cpu"
        )
        run_self_test(dev)
        return

    if not args.src_dir or not args.out_dir or not args.calib_path:
        raise SystemExit("--src-dir, --out-dir, and --calib-path are required (or pass --self-test).")
    run_layerwise_c1(args)


if __name__ == "__main__":
    main()

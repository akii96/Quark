# Beam-1.0-501B-A23B MXFP4 + FP8 Attention Recipe

Quantization recipe and scripts for producing `akii96/Beam-1.0-501B-A23B-Quark-MXFP4-W4A8-GPTQ` from `reflection/Beam-1.0-501B-A23B` (BF16) using AMD Quark `0.14.1`.

This is a personal experiment, not an official AMD release.

## What this produces

A 286.71 GB checkpoint (53 shards, 75,494 tensors) with the following layout:

- Routed MoE experts (layers 3-50): OCP MXFP4 weight-only (`group_size=32`, `e8m0` scale, `half_even` rounding, `even` scale calculation, `pack_method="reorder"`), quantized with causal SDPA `LocalHessian` (`{0.25x, 0.5x, 1.0x, 2.0x}`) followed by `GPTQ` (`block_size=128`, `desc_act=True`, adaptive damping `0.05` for experts with >= 10,000 tokens and `0.25` for 1,024-9,999 tokens). Experts below 1,024 tokens fall back to 2-exponent weight-MSE RTN. On MI350P/MI355X (`gfx950`), vLLM runs these weights as W4A8 via `AITER_MXFP4_MXFP8`.
- Attention (layers 0-50, including `gate_proj`) and dense MLPs (layers 0-2): PTPC FP8 (`float8_e4m3fn` static per-channel weights with `float32` scales, dynamic per-token activations).
- Layer 51, MoE routers (`mlp.gate`), `embed_tokens`, `lm_head`, and norms stay in original BF16/F32 precision.

## Files

- `build_calib_v2.py`: builds the 3.28M-token (`800 x 4096`) calibration tensor (55% `SWE-bench/SWE-smith-trajectories`, 30% `open-r1/OpenR1-Math-220k`, 15% `mit-han-lab/pile-val-backup`).
- `beam_v2_runner.py`: runs the 7-GPU layerwise quantizer with causal SDPA attention, fused per-expert quantization and hidden-state advancement, and per-layer resume checkpoints (`_c1_state/`).
- `beam_c1_layerwise.py`: shared MXFP4 packing, `LocalHessian`, GPTQ, and shard-loading helpers.
- `eval_kl_v2.py`: compares BF16 vs quantized hidden states layer by layer over 65,504 tokens and reports KL divergence, top-1 agreement, and perplexity.

## Requirements

- 7x AMD Instinct MI350P (or similar multi-GPU ROCm node) with ~1.4 TiB host RAM and storage for the 1 TB BF16 source plus ~287 GB output.
- ROCm PyTorch + `transformers >= 5.16` (tested in `vllm/vllm-openai-rocm:nightly-17d1fbeb2cf4119e04ab42efcc29406341dee1e8` with `torch 2.14.0+rocm10.1.0`, `transformers 5.27.0`, `vllm 0.36.0rc1.dev1139+g17d1fbeb2`).
- AMD Quark `0.14.1` installed into an isolated target directory so it does not overwrite system `torch` or `transformers`.

```bash
python3 -m pip install --upgrade --no-deps --target=/tmp/quark014 amd-quark==0.14.1
```

## How to run

1. Build the calibration tensor:

```bash
python3 recipes/beam/build_calib_v2.py \
  --src-dir /path/to/Beam-1.0-501B-A23B \
  --out /path/to/calib_v2_3p3m_4096.pt \
  --seq-len 4096
```

2. Run quantization (resumes automatically from `_c1_state/` if interrupted):

```bash
PYTHONPATH=/tmp/quark014 QUARK_MXFP4_IMPL=triton python3 recipes/beam/beam_v2_runner.py \
  --src-dir /path/to/Beam-1.0-501B-A23B \
  --out-dir /path/to/Beam-1.0-501B-A23B-Quark-MXFP4-W4A8-GPTQ \
  --calib-path /path/to/calib_v2_3p3m_4096.pt \
  --gpu-ids 0,1,2,3,4,5,6 \
  --micro-batch-size 2 \
  --attn-mode ptpc_fp8 \
  --cold-threshold 1024 \
  --hot-threshold 10000 \
  --damp-hot 0.05 \
  --damp-warm 0.25 \
  --gptq-block-size 128 \
  --lh-multipliers 0.25,0.5,1.0,2.0 \
  --keep-layers-bf16 51
```

Runtime on 7x MI350P was about 6.5 to 7 minutes per MoE layer (~6 hours total for layers 0-51, with layer 51 copied straight in BF16).

3. Run the side-by-side KL and perplexity check against BF16:

```bash
PYTHONPATH=/tmp/quark014 python3 recipes/beam/eval_kl_v2.py \
  --src-dir /path/to/Beam-1.0-501B-A23B \
  --out-dir /path/to/Beam-1.0-501B-A23B-Quark-MXFP4-W4A8-GPTQ \
  --eval-path /path/to/eval_65k.pt \
  --out-json /path/to/kl_summary.json
```

`eval_65k.pt` is a `torch.save` dict with `input_ids` (`[32, 2048]`, int64) and `domains` (list of 32 domain labels).

## Evaluation against BF16

Measured side by side across all 52 layers with causal SDPA over 65,504 tokens (2,048-token blocks):

| Domain | Tokens | KL(BF16 \|\| Quant) | Top-1 Agreement | BF16 PPL | Quant PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| MATH-500 (chat-formatted) | 20,470 | 0.0063 | 98.22% | 2.154 | 2.156 |
| Code (vLLM Python sources) | 20,470 | 0.0128 | 96.81% | 2.538 | 2.560 |
| Wikitext-2 (test) | 24,564 | 0.0483 | 94.46% | 2.048 | 2.150 |
| All | 65,504 | 0.0241 | 96.37% | 2.225 | 2.273 |

Note: `eval_kl_v2.py` evaluates dequantized MXFP4 and FP8 weights in BF16 forward passes (weight-quantization distance from BF16, not served dynamic-activation runtime).

## Notes

- Do not enable Rotation R2 on Beam-1.0. Attention applies a sigmoid output gate between `v_proj` and `o_proj`, which breaks R2 equivalence.
- `quantization_config.exclude` uses vLLM `re:` regexes rather than fnmatch globs so vLLM's `should_ignore_layer` skips routers, norms, `embed_tokens`, `lm_head`, and layer 51 properly.
- `beam_v2_runner.py` keeps the self-attention wildcard (`*self_attn.*`) uniform in `layer_quant_config` because vLLM merges `q_proj`, `k_proj`, `v_proj`, and `output_gate_proj` into `qkv_gate_proj`.
- End-to-end `vllm serve` accuracy and throughput benchmarks are still pending (use `--shm-size` >= 16g or `--ipc=host` for multi-GPU NCCL/RCCL).

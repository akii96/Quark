#!/usr/bin/env python3
"""Build 3.28M-token (800 x 4096) causal-ready v2 calibration tensor for Beam-1.0-501B-A23B.

Mix (no overlap with SWE-bench Verified / DeepSWE eval repos):
  - 55% SWE-bench/SWE-smith-trajectories (resolved tool-call multi-turn coding-agent traces!)
  - 30% open-r1/OpenR1-Math-220k (reasoning/math)
  - 15% mit-han-lab/pile-val-backup (broad language coverage)
"""
import argparse
import json
import os
import random
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

parser = argparse.ArgumentParser(description="Build packed calibration tensor for Beam-1.0.")
parser.add_argument("--src-dir", required=True, help="Local path to reflection/Beam-1.0-501B-A23B")
parser.add_argument("--out", required=True, help="Output .pt tensor path")
parser.add_argument("--seq-len", type=int, default=4096)
parser.add_argument("--seed", type=int, default=2026)
args = parser.parse_args()

os.environ.pop("HF_ENDPOINT", None)

SRC = args.src_dir
OUT = args.out
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(SRC, trust_remote_code=False)

SEQ_LEN = args.seq_len
TARGETS = {"code_swesmith": 440, "reasoning": 240, "pileval": 120}  # 800 * 4096 = 3,276,800 tokens


def fmt_msgs(msgs, fallback=""):
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            return msgs
    if isinstance(msgs, list) and msgs:
        clean = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role", "user")
            content = m.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content)
            # Map tool-role messages cleanly if chat template only accepts system/user/assistant
            if role not in ("system", "user", "assistant", "tool"):
                role = "user"
            msg = {"role": role, "content": content}
            if m.get("tool_calls"):
                msg["tool_calls"] = m["tool_calls"]
            clean.append(msg)
        if not clean:
            return fallback
        try:
            return tok.apply_chat_template(clean, tokenize=False, add_generation_prompt=False)
        except Exception:
            # Plain structured fallback preserving full multi-turn tool-use structure
            parts = []
            for m in clean:
                tc = f"\n[tool_calls]: {json.dumps(m['tool_calls'])}" if "tool_calls" in m else ""
                parts.append(f"<|start|>{m['role']}<|message|>{m['content']}{tc}<|end|>")
            return "".join(parts)
    return fallback


def pack_stream(ds_name, subset, split, target_seqs, mapper, label, max_doc_tokens=8192):
    chunks, buf, seen = [], [], 0
    try:
        ds = load_dataset(ds_name, subset, split=split, streaming=True) if subset else load_dataset(ds_name, split=split, streaming=True)
        for ex in ds:
            txt = mapper(ex)
            if not txt or len(txt) < 120:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) < 128:
                continue
            # Keep longer agentic trajectories (up to 8192 tok = 2 full 4096 blocks!)
            if len(ids) > max_doc_tokens:
                ids = ids[:max_doc_tokens]
            if tok.eos_token_id is not None:
                ids.append(tok.eos_token_id)
            buf.extend(ids)
            seen += 1
            while len(buf) >= SEQ_LEN and len(chunks) < target_seqs:
                chunks.append(buf[:SEQ_LEN])
                buf = buf[SEQ_LEN:]
            if len(chunks) >= target_seqs:
                break
        print(f"[{label}] packed {len(chunks)}/{target_seqs} seqs ({len(chunks)*SEQ_LEN:,} tok) from {ds_name} (seen={seen})", flush=True)
    except Exception as e:
        print(f"[{label}] WARN {ds_name}: {e} (packed {len(chunks)}/{target_seqs})", flush=True)
    return chunks


all_chunks = []

# 1. Real SWE-smith multi-turn coding-agent traces (prefer resolved=True first!)
def map_swesmith(ex):
    return fmt_msgs(ex.get("messages"), "")

c_chunks = pack_stream("SWE-bench/SWE-smith-trajectories", None, "tool", TARGETS["code_swesmith"], map_swesmith, "code_swesmith", max_doc_tokens=16384)
if len(c_chunks) < TARGETS["code_swesmith"]:
    need = TARGETS["code_swesmith"] - len(c_chunks)
    c_chunks += pack_stream(
        "nvidia/OpenCodeInstruct", None, "train", need,
        lambda ex: fmt_msgs([{"role": "user", "content": str(ex.get("input", ""))}, {"role": "assistant", "content": str(ex.get("output", ""))}]),
        "code_opencode_fb",
    )
all_chunks.extend(c_chunks)

# 2. Reasoning / math (longer 8192 cap to exercise NoPE full-attn layers!)
r_chunks = pack_stream(
    "open-r1/OpenR1-Math-220k", "default", "train", TARGETS["reasoning"],
    lambda ex: fmt_msgs(
        ex.get("messages") or [
            {"role": "user", "content": str(ex.get("problem", "") or ex.get("question", ""))},
            {"role": "assistant", "content": str(ex.get("solution", "") or ex.get("generation", ""))},
        ]
    ),
    "reasoning",
    max_doc_tokens=12288,
)
all_chunks.extend(r_chunks)

# 3. Pileval
p_chunks = pack_stream(
    "mit-han-lab/pile-val-backup", None, "validation", TARGETS["pileval"],
    lambda ex: str(ex.get("text", "")),
    "pileval",
    max_doc_tokens=8192,
)
all_chunks.extend(p_chunks)

rng = random.Random(args.seed)
rng.shuffle(all_chunks)
t = torch.tensor(all_chunks, dtype=torch.long)
torch.save(t, OUT)
print(f"DONE: saved {tuple(t.shape)} ({t.numel():,} tokens) -> {OUT}", flush=True)

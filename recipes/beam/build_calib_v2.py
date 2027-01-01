#!/usr/bin/env python3
"""Build packed calibration tensor for Beam-1.0-501B-A23B with proper Beam chat-template rendering.

Mix (no silent fallback to pseudo-Harmony tags):
  - 55% SWE-bench/SWE-smith-trajectories (resolved=True tool-call trajectories, normalized to Beam Jinja schema)
  - 30% open-r1/OpenR1-Math-220k (reasoning/math)
  - 15% mit-han-lab/pile-val-backup (broad language coverage)
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer


def _normalize_content(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(p for p in parts if p)
    return json.dumps(content)


def normalize_messages_for_beam(msgs: object) -> list[dict] | None:
    """Normalize SWE-smith / OpenR1 message dicts to satisfy Beam's chat_template.jinja.

    Beam requires:
      - assistant tool_calls[*].function.arguments to be a dict (not a JSON string)
      - tool messages to carry `name` (resolved from preceding assistant tool_call id when missing)
      - string `content` (join list-of-text-parts rather than json.dumps)
    """
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            return None
    if not isinstance(msgs, list) or not msgs:
        return None

    call_id_to_name: dict[str, str] = {}
    clean: list[dict] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user"))
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"

        content = _normalize_content(m.get("content"))
        msg: dict = {"role": role, "content": content}

        # Preserve reasoning/thought on assistant turns when present
        thinking = m.get("reasoning_content") or m.get("reasoning") or m.get("thought")
        if role == "assistant" and thinking:
            msg["reasoning_content"] = str(thinking)

        raw_tcs = m.get("tool_calls")
        if role == "assistant" and isinstance(raw_tcs, list) and raw_tcs:
            norm_tcs = []
            for tc in raw_tcs:
                if not isinstance(tc, dict):
                    return None
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    return None
                fn_name = fn.get("name")
                if not fn_name:
                    return None
                fn_args = fn.get("arguments", {})
                if isinstance(fn_args, str):
                    try:
                        fn_args = json.loads(fn_args)
                    except Exception:
                        return None
                if not isinstance(fn_args, dict):
                    return None
                tc_id = tc.get("id")
                if tc_id:
                    call_id_to_name[str(tc_id)] = str(fn_name)
                norm_tc: dict = {"type": tc.get("type", "function"), "function": {"name": str(fn_name), "arguments": fn_args}}
                if tc_id:
                    norm_tc["id"] = str(tc_id)
                norm_tcs.append(norm_tc)
            msg["tool_calls"] = norm_tcs

        if role == "tool":
            name = m.get("name")
            if not name:
                # Resolve from singular tool_call_id or single-element tool_call_ids list
                tcid = m.get("tool_call_id")
                if not tcid:
                    tcids = m.get("tool_call_ids")
                    if isinstance(tcids, list) and len(tcids) == 1:
                        tcid = tcids[0]
                if tcid and str(tcid) in call_id_to_name:
                    name = call_id_to_name[str(tcid)]
            if not name:
                return None
            msg["name"] = str(name)
            if m.get("tool_call_id"):
                msg["tool_call_id"] = str(m["tool_call_id"])

        clean.append(msg)
    return clean if clean else None


def render_for_beam(tok, msgs: object) -> tuple[str | None, str]:
    clean = normalize_messages_for_beam(msgs)
    if not clean:
        return None, "normalize_failed"
    try:
        rendered = tok.apply_chat_template(clean, tokenize=False, add_generation_prompt=False)
        return rendered, "ok"
    except Exception as exc:
        return None, f"template_err:{type(exc).__name__}"


def main() -> None:
    p = argparse.ArgumentParser(description="Build packed calibration tensor for Beam-1.0.")
    p.add_argument("--src-dir", required=True, help="Local path to reflection/Beam-1.0-501B-A23B")
    p.add_argument("--out", required=True, help="Output .pt tensor path")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--code-seqs", type=int, default=440)
    p.add_argument("--reason-seqs", type=int, default=240)
    p.add_argument("--pile-seqs", type=int, default=120)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--only-resolved-swe", action="store_true", default=True)
    args = p.parse_args()

    os.environ.pop("HF_ENDPOINT", None)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.src_dir, trust_remote_code=False)

    # Beam tokenizer_config defines <|return|> as eos_token even when config.json eos_token_id is null
    eos_id = tok.eos_token_id
    seq_len = args.seq_len

    def pack_stream(ds_name, subset, split, target_seqs, mapper, label, max_doc_tokens=8192, *, append_eos: bool = False):
        chunks: list[list[int]] = []
        buf: list[int] = []
        seen = rejected = truncated = 0
        reasons: dict[str, int] = {}
        ds = load_dataset(ds_name, subset, split=split, streaming=True) if subset else load_dataset(ds_name, split=split, streaming=True)
        for ex in ds:
            txt, status = mapper(ex)
            if not txt or len(txt) < 120:
                rejected += 1
                reasons[status] = reasons.get(status, 0) + 1
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) < 128:
                rejected += 1
                reasons["too_short"] = reasons.get("too_short", 0) + 1
                continue
            was_truncated = len(ids) > max_doc_tokens
            if was_truncated:
                ids = ids[:max_doc_tokens]
                truncated += 1
            # Only raw prose streams append EOS; chat templates already emit <|return|> or <|call|> terminators.
            if append_eos and eos_id is not None and not was_truncated and ids[-1] != eos_id:
                ids.append(eos_id)
            if was_truncated and buf:
                # Avoid joining a truncated tail seamlessly into the next unrelated document
                buf = []
            buf.extend(ids)
            seen += 1
            while len(buf) >= seq_len and len(chunks) < target_seqs:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
            if was_truncated:
                # Drop leftover fragment from truncated document rather than bridging across docs
                buf = []
            if len(chunks) >= target_seqs:
                break
        if len(chunks) < target_seqs:
            raise RuntimeError(f"[{label}] only packed {len(chunks)}/{target_seqs} seqs from {ds_name} (reasons={reasons})")
        print(
            f"[{label}] packed {len(chunks)}/{target_seqs} ({len(chunks)*seq_len:,} tok) "
            f"seen={seen} truncated={truncated} rejected={rejected} reasons={reasons}",
            flush=True,
        )
        return chunks

    all_chunks: list[list[int]] = []

    def map_swesmith(ex):
        if args.only_resolved_swe and not ex.get("resolved", False):
            return None, "unresolved"
        return render_for_beam(tok, ex.get("messages"))

    if args.code_seqs > 0:
        all_chunks.extend(
            pack_stream("SWE-bench/SWE-smith-trajectories", None, "tool", args.code_seqs, map_swesmith, "code_swesmith", max_doc_tokens=16384)
        )

    def map_openr1(ex):
        msgs = ex.get("messages")
        if msgs:
            return render_for_beam(tok, msgs)
        q = str(ex.get("problem", "") or ex.get("question", ""))
        a = str(ex.get("solution", "") or ex.get("generation", ""))
        if not q or not a:
            return None, "empty_qa"
        return render_for_beam(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": a}])

    if args.reason_seqs > 0:
        all_chunks.extend(
            pack_stream("open-r1/OpenR1-Math-220k", "default", "train", args.reason_seqs, map_openr1, "reasoning", max_doc_tokens=12288)
        )

    if args.pile_seqs > 0:
        all_chunks.extend(
            pack_stream(
                "mit-han-lab/pile-val-backup", None, "validation", args.pile_seqs,
                lambda ex: (str(ex.get("text", "")), "ok"), "pileval",
                max_doc_tokens=8192, append_eos=True,
            )
        )

    rng = random.Random(args.seed)
    rng.shuffle(all_chunks)
    t = torch.tensor(all_chunks, dtype=torch.long)
    torch.save(t, out_path)
    manifest = {
        "shape": list(t.shape),
        "tokens": int(t.numel()),
        "seq_len": seq_len,
        "code_seqs": args.code_seqs,
        "reason_seqs": args.reason_seqs,
        "pile_seqs": args.pile_seqs,
        "seed": args.seed,
        "eos_token_id": eos_id,
    }
    out_path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE: saved {tuple(t.shape)} ({t.numel():,} tokens) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

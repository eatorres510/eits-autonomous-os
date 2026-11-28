#!/usr/bin/env python3
"""Controlled 3x8GB Distributed Holdout Benchmark for Qwen3-30B-A3B Quantization Ablation.

Runs identically on all 3 ranks via MLX distributed ring (`MLX_HOSTFILE=/opt/eits-lab/mlx_ring_hosts.json`):
- Measures exact active & peak Metal GB on Rank 0, Rank 1, and Rank 2
- Runs the exact 10-test fixed Holdout Benchmark from `rft_engine.py` (temp=0.0, kv_bits=4)
- Captures real Spanish generation quality sample & end-to-end tok/s
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("MLX_METAL_FAST_SYNCH", "1")
sys.path.insert(0, "/opt/eits-lab")


def strip_think(text: str) -> str:
    return re.sub(r"(?is)<think>.*?</think>", "", text or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--kv-bits", type=int, default=4)
    parser.add_argument("--bench-json", default="/tmp/holdout_bench.json")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    bench_tasks = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))

    group = mx.distributed.init()
    rank = int(group.rank())
    world_size = int(group.size())

    t_load0 = time.perf_counter()
    model, tokenizer = load(args.model, lazy=True)
    if world_size > 1:
        inner = getattr(model, "model", model)
        if callable(getattr(inner, "pipeline", None)):
            inner.pipeline(group)
        elif callable(getattr(model, "shard", None)):
            model.shard(group)
    mx.eval(model.parameters())
    load_sec = round(time.perf_counter() - t_load0, 2)

    active_gb = round(mx.get_active_memory() / (1024**3), 3)
    # Gather per-rank loaded Metal memory across all 3 Macs
    local_mem = mx.array([active_gb], dtype=mx.float32)
    all_mems = mx.distributed.all_gather(local_mem, group=group)
    mx.eval(all_mems)
    ranks_loaded_gb = [round(float(x), 3) for x in all_mems.tolist()]

    rft_engine = None
    if rank == 0:
        import rft_engine as _rft
        rft_engine = _rft
        print(
            f"[MoE-Bench {args.label}] Loaded in {load_sec}s | ranks_loaded_gb={ranks_loaded_gb} "
            f"(peak={max(ranks_loaded_gb):.2f} GB, kv_bits={args.kv_bits})",
            flush=True,
        )

    # Use exact same 10-test Holdout Benchmark across all ranks (same prompts, deterministic greedy temp=0.0)
    sampler = make_sampler(temp=0.0)
    logits_processors = make_logits_processors(repetition_penalty=1.12)
    kv_arg = args.kv_bits if args.kv_bits > 0 else None

    code_pts = 0.0
    json_pts = 0.0
    domain_pts = 0.0
    details = []
    tot_gen_tokens = 0
    tot_gen_sec = 0.0
    spanish_sample = ""

    mx.reset_peak_memory()

    for idx, test in enumerate(bench_tasks, start=1):
        msgs = [
            {"role": "system", "content": test["system"]},
            {"role": "user", "content": test["prompt"]},
        ]
        try:
            prompt_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        max_tok = 360 if test["category"] == "code" else 220

        t0 = time.perf_counter()
        raw_out = generate(
            model,
            tokenizer,
            prompt=prompt_text,
            max_tokens=max_tok,
            sampler=sampler,
            logits_processors=logits_processors,
            kv_bits=kv_arg,
            prefill_step_size=512,
            verbose=False,
        )
        dt = time.perf_counter() - t0
        clean_out = strip_think(raw_out)
        gen_toks = len(tokenizer.encode(raw_out)) if raw_out else 0
        tot_gen_tokens += gen_toks
        tot_gen_sec += dt
        tps = round(gen_toks / dt, 2) if dt > 0 else 0.0

        if rank == 0:
            if test["category"] == "code":
                sc, note = rft_engine._grade_code_task(clean_out, test["test_harness"])
                code_pts += sc
            else:
                sc, note = rft_engine._grade_validator_task(test["validator"], clean_out)
                if test["category"] == "json":
                    json_pts += sc
                else:
                    domain_pts += sc
            if test["id"] == "es_linkedin_proof":
                spanish_sample = clean_out[:450]
            details.append(
                {
                    "id": test["id"],
                    "category": test["category"],
                    "score": sc,
                    "max": 10.0,
                    "tok_per_sec": tps,
                    "gen_tokens": gen_toks,
                    "elapsed_sec": round(dt, 2),
                    "note": note,
                    "preview": clean_out[:180],
                }
            )
            print(
                f"  [{idx:02d}/10] {test['id']:<22} {sc:>4.1f}/10 | {tps:>5.2f} tok/s | {note[:65]}",
                flush=True,
            )

    # Gather peak Metal GB during live 10-test inference across all 3 Macs
    peak_gb = round(mx.get_peak_memory() / (1024**3), 3)
    all_peaks = mx.distributed.all_gather(mx.array([peak_gb], dtype=mx.float32), group=group)
    mx.eval(all_peaks)
    ranks_peak_gb = [round(float(x), 3) for x in all_peaks.tolist()]

    if rank == 0:
        total = round(code_pts + json_pts + domain_pts, 1)
        avg_tps = round(tot_gen_tokens / tot_gen_sec, 2) if tot_gen_sec > 0 else 0.0
        report = {
            "label": args.label,
            "model_path": args.model,
            "kv_bits": args.kv_bits,
            "world_size": world_size,
            "load_sec": load_sec,
            "ranks_loaded_metal_gb": ranks_loaded_gb,
            "ranks_peak_metal_gb": ranks_peak_gb,
            "max_loaded_metal_gb": max(ranks_loaded_gb),
            "max_peak_metal_gb": max(ranks_peak_gb),
            "headroom_below_5_33gb": round(5.33 - max(ranks_peak_gb), 3),
            "total_score": total,
            "code_score": code_pts,
            "json_score": json_pts,
            "domain_score": domain_pts,
            "avg_tok_per_sec": avg_tps,
            "total_gen_tokens": tot_gen_tokens,
            "total_eval_sec": round(tot_gen_sec, 1),
            "spanish_sample": spanish_sample,
            "details": details,
        }
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"=== DONE {args.label}: Total={total}/100 (Code={code_pts}/40 JSON={json_pts}/30 Domain={domain_pts}/30) "
            f"| avg={avg_tps} tok/s | peaks={ranks_peak_gb} GB ===",
            flush=True,
        )


if __name__ == "__main__":
    main()

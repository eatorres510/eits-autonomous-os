"""Distributed 3-Mac MLX OpenAI-compatible Server + Split-Pipeline Live QLoRA Neuroplasticity (OS v6).

Breakthrough Architecture:
- Normal Inference (3 Macs, Pipeline Parallelism): Rank 2 (layers 0..15) -> Rank 1 (layers 16..31) -> Rank 0 (layers 32..47 + LoRA + norm + lm_head).
- Sleep Consolidation (POST /v1/consolidate):
    Stage 1 (Frozen Distributed Encoder over Thunderbolt): Ranks 2 & 1 run one forward pass on verified experience sequences
            and stream intermediate hidden states h_31 to Rank 0 (Ring Command -10).
    Stage 2 (Exact First-Order Backprop QLoRA on Rank 0): Rank 0 runs exact nn.value_and_grad + optim.AdamW with
            mx.checkpoint across its 16 top transformer layers' trainable LoRA weights (~4.19M params, <4.2 GB peak Metal RAM).
    Stage 3 (Immune-System Sanity Gate): Runs live 3-Mac inference probes with the newly mutated weights; commits versioned
            adapters_vN.safetensors on pass or restores pre-sleep LoRA snapshot instantaneously on any degradation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

os.environ.setdefault("MLX_METAL_FAST_SYNCH", "1")

ADAPTERS_DIR = Path("/opt/eits-lab/adapters")
LORA_TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")


def main() -> None:
    parser = argparse.ArgumentParser(description="EITS Distributed MLX Server v6 (Live Split-Pipeline QLoRA)")
    parser.add_argument("--model", default="/opt/eits-lab/models/qwen2.5-14b-4bit")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--kv-bits", type=int, default=0, help="KV cache quantization bits (0 = FP16)")
    parser.add_argument("--prefill-step-size", type=int, default=512)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-scale", type=float, default=20.0)
    args = parser.parse_args()

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm import generate, load
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    from mlx_lm.tuner.lora import LoRALinear

    group = mx.distributed.init()
    rank = int(group.rank())
    world_size = int(group.size())

    if rank == 0:
        print(
            f"[MLX v6 Rank 0/{world_size}] Loading {args.model} "
            f"(lazy=True, kv_bits={args.kv_bits}, Split-Pipeline QLoRA r={args.lora_rank})...",
            flush=True,
        )

    model, tokenizer = load(args.model, lazy=True)
    if world_size > 1:
        inner = getattr(model, "model", model)
        if callable(getattr(inner, "pipeline", None)):
            inner.pipeline(group)
        elif callable(getattr(model, "shard", None)):
            model.shard(group)
    mx.eval(model.parameters())

    # ---- Mount real trainable Multi-LoRA adapters on Rank 0's top pipeline layers (layers 32..47) ----
    SPECIALIST_ADAPTERS = ("general", "science_code", "research_grants", "latam_strategy")
    trainable_params_count = 0
    adapters_meta: dict[str, dict[str, Any]] = {
        d: {
            "generation": 0,
            "last_loss_before": None,
            "last_loss_after": None,
            "last_delta_norm": 0.0,
            "peak_train_gb": 0.0,
            "adapter_file": "",
            "last_consolidated_at": "",
        }
        for d in SPECIALIST_ADAPTERS
    }
    plasticity_state: dict[str, Any] = {
        "enabled": False,
        "active_adapter": "general",
        "last_swap_ms": 0.0,
        "generation": 0,
        "lora_rank": args.lora_rank,
        "lora_layers": 0,
        "trainable_params": 0,
        "last_loss_before": None,
        "last_loss_after": None,
        "last_delta_norm": 0.0,
        "peak_train_gb": 0.0,
        "adapter_file": "",
        "last_consolidated_at": "",
        "adapters": adapters_meta,
    }
    base_zero_lora: list[tuple[str, Any]] = []

    if rank == 0:
        import shutil

        ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
        # Auto-migrate legacy OS v6 single-adapter files into adapters/general/
        gen_dir = ADAPTERS_DIR / "general"
        legacy_cur = ADAPTERS_DIR / "current.safetensors"
        if legacy_cur.exists() and not (gen_dir / "current.safetensors").exists():
            gen_dir.mkdir(parents=True, exist_ok=True)
            for p in list(ADAPTERS_DIR.glob("*.safetensors")) + ([ADAPTERS_DIR / "state.json"] if (ADAPTERS_DIR / "state.json").exists() else []):
                if p.is_file():
                    shutil.copy2(str(p), str(gen_dir / p.name))

        model.freeze()
        inner = getattr(model, "model", model)
        top_layers = list(getattr(inner, "pipeline_layers", getattr(inner, "layers", [])))
        top_layers = [ly for ly in top_layers if ly is not None]
        converted_layers = 0
        for ly in top_layers:
            attn = getattr(ly, "self_attn", None)
            if attn is None:
                continue
            touched = False
            for pname in LORA_TARGET_PROJS:
                base_lin = getattr(attn, pname, None)
                if isinstance(base_lin, (nn.Linear, nn.QuantizedLinear)):
                    lora_lin = LoRALinear.from_base(base_lin, r=args.lora_rank, dropout=0.0, scale=args.lora_scale)
                    lora_lin.linear.freeze()
                    lora_lin.unfreeze(keys=["lora_a", "lora_b"])
                    setattr(attn, pname, lora_lin)
                    touched = True
            if touched:
                converted_layers += 1

        mx.eval(model.parameters())
        # Save clean Gen #0 LoRA baseline (lora_b == 0) for instant <50ms hot-swap to fresh specialists
        base_zero_lora = [
            (k, mx.zeros_like(v) if k.endswith("lora_b") else mx.array(v))
            for k, v in tree_flatten(model.trainable_parameters())
        ]
        mx.eval([v for _, v in base_zero_lora])

        trainable_params_count = int(sum(v.size for _, v in base_zero_lora))
        plasticity_state["enabled"] = trainable_params_count > 0
        plasticity_state["lora_layers"] = converted_layers
        plasticity_state["trainable_params"] = trainable_params_count

        # Load per-specialist metadata
        for dom in SPECIALIST_ADAPTERS:
            dom_dir = ADAPTERS_DIR / dom
            dom_dir.mkdir(parents=True, exist_ok=True)
            st_f = dom_dir / "state.json"
            if st_f.exists():
                try:
                    saved_meta = json.loads(st_f.read_text(encoding="utf-8"))
                    for k in adapters_meta[dom]:
                        if k in saved_meta:
                            adapters_meta[dom][k] = saved_meta[k]
                except Exception:
                    pass

        # Auto-load general specialist on boot
        cur_general = ADAPTERS_DIR / "general" / "current.safetensors"
        if cur_general.exists():
            try:
                loaded = mx.load(str(cur_general))
                model.update(tree_unflatten(list(loaded.items())))
                mx.eval(model.parameters())
                for k in ("generation", "last_loss_before", "last_loss_after", "last_delta_norm", "peak_train_gb", "adapter_file", "last_consolidated_at"):
                    plasticity_state[k] = adapters_meta["general"][k]
                print(
                    f"[MLX v7 Rank 0] Loaded Multi-LoRA general Gen #{plasticity_state['generation']} "
                    f"({trainable_params_count:,} params | {len(SPECIALIST_ADAPTERS)} specialists ready)",
                    flush=True,
                )
            except Exception as exc:
                print(f"[MLX v7 Rank 0] Warning loading general adapter: {exc}", flush=True)

    mx.clear_cache()
    mem_gb = round(mx.get_active_memory() / (1024**3), 2)
    if rank == 0:
        print(
            f"[MLX v7 Rank 0/{world_size}] Ready! Active Metal: {mem_gb} GB | "
            f"Multi-LoRA: {trainable_params_count:,} params across {plasticity_state['lora_layers']} top layers",
            flush=True,
        )
    else:
        print(f"[MLX v7 Rank {rank}/{world_size}] Worker ready! Active Metal: {mem_gb} GB", flush=True)

    def run_gen(
        prompt_text: str, max_tokens: int, temp: float, seed: int, rep_penalty: float = 1.12
    ) -> tuple[str, float, int]:
        t0 = time.perf_counter()
        mx.random.seed(seed)
        sampler = make_sampler(
            temp=temp,
            top_p=0.9 if temp > 0 else 0.0,
            min_p=0.05 if temp > 0 else 0.0,
        )
        logits_processors = (
            make_logits_processors(repetition_penalty=rep_penalty, repetition_context_size=64)
            if rep_penalty and rep_penalty > 1.0
            else None
        )
        kwargs: dict[str, Any] = {
            "model": model,
            "tokenizer": tokenizer,
            "prompt": prompt_text,
            "max_tokens": max_tokens,
            "sampler": sampler,
            "prefill_step_size": args.prefill_step_size,
            "verbose": False,
        }
        if logits_processors:
            kwargs["logits_processors"] = logits_processors
        if args.kv_bits and args.kv_bits > 0:
            kwargs["kv_bits"] = args.kv_bits
            kwargs["kv_group_size"] = 64
            kwargs["quantized_kv_start"] = 256
        out = generate(**kwargs)
        elapsed = max(1e-6, time.perf_counter() - t0)
        gen_toks = len(tokenizer.encode(out)) if out else 0
        mx.clear_cache()
        return out, elapsed, gen_toks

    def run_encoder_stage_only(token_ids_list: list[int]) -> Any:
        """Runs ONLY Ranks (world_size-1 .. 1) frozen layers and delivers hidden tensor h_31 to Rank 0."""
        inner = getattr(model, "model", model)
        x = mx.array([token_ids_list], dtype=mx.int32)
        h_proto = inner.embed_tokens(x)
        if world_size == 1:
            mx.eval(h_proto)
            return mx.stop_gradient(h_proto)
        if rank == world_size - 1:
            h = h_proto
            mask = create_attention_mask(h, None)
            for layer in inner.pipeline_layers:
                h = layer(h, mask, None)
            sent = mx.distributed.send(h, rank - 1, group=group)
            mx.eval(sent)
            mx.clear_cache()
            return None
        if rank > 0:
            h = mx.distributed.recv_like(h_proto, rank + 1, group=group)
            mask = create_attention_mask(h, None)
            for layer in inner.pipeline_layers:
                h = layer(h, mask, None)
            sent = mx.distributed.send(h, rank - 1, group=group)
            mx.eval(sent)
            mx.clear_cache()
            return None
        # Rank 0 receives frozen hidden states h_31 from Rank 1!
        h_in = mx.distributed.recv_like(h_proto, 1, group=group)
        mx.eval(h_in)
        mx.clear_cache()
        return mx.stop_gradient(h_in)

    # ---- Worker Loop (Ranks 1 & 2) ----
    if rank != 0:
        while True:
            header = mx.distributed.all_sum(mx.array([0, 0, 0, 0, 0], dtype=mx.int32), group=group)
            mx.eval(header)
            cmd = int(header[0].item())
            a = int(header[1].item())
            b = int(header[2].item())
            c = int(header[3].item())
            d = int(header[4].item())
            if cmd == 0:
                break
            if cmd == -10:
                # Split-Pipeline Frozen Encoder Forward Pass for Sleep Consolidation
                seq_len = a
                tids = mx.distributed.all_sum(mx.zeros((seq_len,), dtype=mx.int32), group=group)
                mx.eval(tids)
                run_encoder_stage_only(tids.tolist())
                continue
            if cmd > 0:
                prompt_len = cmd
                token_ids = mx.distributed.all_sum(mx.zeros((prompt_len,), dtype=mx.int32), group=group)
                mx.eval(token_ids)
                prompt_text = tokenizer.decode(token_ids.tolist())
                run_gen(prompt_text, a, b / 100.0, c, d / 100.0)
        return

    # ---- Rank 0 Master Helpers ----
    gen_lock = threading.Lock()
    stats: dict[str, Any] = {
        "requests": 0,
        "last_elapsed_sec": 0.0,
        "last_tok_per_sec": 0.0,
        "busy": False,
        "consolidating": False,
    }

    def _distributed_generate_locked(
        messages: list[dict[str, str]],
        max_tokens: int = 700,
        temp: float = 0.0,
        rep_penalty: float = 1.12,
        seed: int | None = None,
    ) -> tuple[str, float, int, int]:
        if seed is None:
            seed = int(time.time()) % 100000
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        token_ids = tokenizer.encode(prompt_text)
        if world_size > 1:
            header = mx.distributed.all_sum(
                mx.array(
                    [len(token_ids), max_tokens, int(round(temp * 100)), seed, int(round(rep_penalty * 100))],
                    dtype=mx.int32,
                ),
                group=group,
            )
            mx.eval(header)
            synced = mx.distributed.all_sum(mx.array(token_ids, dtype=mx.int32), group=group)
            mx.eval(synced)
        text, elapsed, gen_toks = run_gen(prompt_text, max_tokens, temp, seed, rep_penalty)
        return text, elapsed, gen_toks, len(token_ids)

    def _extract_hidden_locked(token_ids_list: list[int]) -> Any:
        if world_size > 1:
            header = mx.distributed.all_sum(
                mx.array([-10, len(token_ids_list), 0, 0, 0], dtype=mx.int32), group=group
            )
            mx.eval(header)
            synced = mx.distributed.all_sum(mx.array(token_ids_list, dtype=mx.int32), group=group)
            mx.eval(synced)
        return run_encoder_stage_only(token_ids_list)

    def _forward_checkpointed_layer(layer: Any, h: Any, mask: Any) -> Any:
        def inner_fn(params: Any, x: Any) -> Any:
            layer.update(params)
            return layer(x, mask, None)
        return mx.checkpoint(inner_fn)(layer.trainable_parameters(), h)

    def _stage0_loss_fn(m: Any, h_in: Any, target_ids: Any, loss_mask: Any) -> Any:
        inner = getattr(m, "model", m)
        h = h_in
        mask = create_attention_mask(h, None)
        for layer in inner.pipeline_layers:
            h = _forward_checkpointed_layer(layer, h, mask)
        h = inner.norm(h)
        logits = m.lm_head(h) if hasattr(m, "lm_head") else inner.embed_tokens.as_linear(h)
        ce = nn.losses.cross_entropy(logits[:, :-1, :], target_ids[:, 1:], reduction="none")
        masked = ce * loss_mask[:, 1:]
        return masked.sum() / mx.maximum(loss_mask[:, 1:].sum(), 1.0)

    def _clip_grad_norm(grads: Any, max_norm: float = 1.0) -> Any:
        flat = tree_flatten(grads)
        if not flat:
            return grads
        sq = sum(mx.sum(g.astype(mx.float32) ** 2) for _, g in flat)
        norm = mx.sqrt(sq + 1e-8)
        scale = mx.minimum(1.0, max_norm / norm)
        return tree_unflatten([(k, g * scale.astype(g.dtype)) for k, g in flat])

    def _snapshot_lora() -> list[tuple[str, Any]]:
        snap = [(k, mx.array(v)) for k, v in tree_flatten(model.trainable_parameters())]
        mx.eval([v for _, v in snap])
        return snap

    def _restore_lora(snap: list[tuple[str, Any]]) -> None:
        model.update(tree_unflatten([(k, mx.array(v)) for k, v in snap]))
        mx.eval(model.parameters())

    def _normalize_adapter(domain: str | None) -> str:
        d = str(domain or "general").strip().lower()
        return d if d in SPECIALIST_ADAPTERS else "general"

    def _sync_active_summary(domain: str) -> None:
        meta = adapters_meta[domain]
        plasticity_state["active_adapter"] = domain
        for k in ("generation", "last_loss_before", "last_loss_after", "last_delta_norm", "peak_train_gb", "adapter_file", "last_consolidated_at"):
            plasticity_state[k] = meta[k]

    def _persist_state_file(domain: str = "general") -> None:
        dom = _normalize_adapter(domain)
        dom_dir = ADAPTERS_DIR / dom
        dom_dir.mkdir(parents=True, exist_ok=True)
        (dom_dir / "state.json").write_text(
            json.dumps(adapters_meta[dom], ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _activate_adapter_locked(domain: str | None) -> float:
        """Hot-swaps Rank 0's 4.19M LoRA weights in-place between specialist domains in <50ms with 0 extra RAM."""
        dom = _normalize_adapter(domain)
        if not plasticity_state["enabled"]:
            return 0.0
        if plasticity_state.get("active_adapter") == dom:
            return 0.0
        t_sw = time.perf_counter()
        cur_p = ADAPTERS_DIR / dom / "current.safetensors"
        if cur_p.exists():
            loaded = mx.load(str(cur_p))
            model.update(tree_unflatten(list(loaded.items())))
            mx.eval(model.parameters())
        else:
            _restore_lora(base_zero_lora)
        swap_ms = round((time.perf_counter() - t_sw) * 1000.0, 2)
        plasticity_state["last_swap_ms"] = swap_ms
        _sync_active_summary(dom)
        print(
            f"[MLX v7 Hot-Swap] Switched -> '{dom}' (Gen #{adapters_meta[dom]['generation']}) in {swap_ms} ms",
            flush=True,
        )
        return swap_ms

    def run_sleep_consolidation_locked(
        examples: list[dict[str, str]],
        steps: int = 10,
        lr: float = 8e-5,
        max_seq_len: int = 384,
        adapter: str = "general",
    ) -> dict[str, Any]:
        """Executes real Split-Pipeline Exact QLoRA weight updates + Immune-System Sanity Gate on a specialist adapter."""
        if not plasticity_state["enabled"]:
            return {"ok": False, "error": "LoRA plasticity layers not initialized on Rank 0."}
        if not examples:
            return {"ok": False, "error": "No hay ejemplos verificados para consolidar."}

        dom = _normalize_adapter(adapter)
        _activate_adapter_locked(dom)

        t0 = time.perf_counter()
        mx.reset_peak_memory()

        # 1. Encode each verified (prompt, response) pair through Ranks 2 & 1 over Thunderbolt
        cached_batch: list[tuple[Any, Any, Any]] = []
        eos_id = getattr(tokenizer, "eos_token_id", None)
        for ex in examples[:8]:
            prompt_s = str(ex.get("prompt", "")).strip()
            resp_s = str(ex.get("response", "")).strip()
            if not prompt_s or not resp_s:
                continue
            try:
                p_txt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_s}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                p_txt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_s}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            p_ids = tokenizer.encode(p_txt)
            r_ids = tokenizer.encode(resp_s, add_special_tokens=False)
            if eos_id is not None:
                r_ids = r_ids + [int(eos_id)]
            # Keep full response priority within max_seq_len budget
            if len(p_ids) + len(r_ids) > max_seq_len:
                r_ids = r_ids[: max(64, max_seq_len - min(len(p_ids), 160))]
                p_ids = p_ids[-(max_seq_len - len(r_ids)) :]
            full_ids = p_ids + r_ids
            if len(full_ids) < 8 or len(r_ids) < 4:
                continue
            mask_list = [0.0] * len(p_ids) + [1.0] * len(r_ids)
            h_in = _extract_hidden_locked(full_ids)
            cached_batch.append(
                (
                    h_in,
                    mx.array([full_ids], dtype=mx.int32),
                    mx.array([mask_list], dtype=mx.float32),
                )
            )

        if not cached_batch:
            return {"ok": False, "error": "Ningún ejemplo válido tras tokenización."}

        # 2. Backup current LoRA weights for instant rollback
        backup = _snapshot_lora()

        def eval_mean_loss() -> float:
            vals = []
            for h_in, tids, lmask in cached_batch:
                lv = _stage0_loss_fn(model, h_in, tids, lmask)
                mx.eval(lv)
                vals.append(float(lv.item()))
            return sum(vals) / max(1, len(vals))

        loss_before = eval_mean_loss()

        # 3. Exact First-Order AdamW Backprop on Rank 0's 16 top layers (32..47)
        optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)
        loss_and_grad = nn.value_and_grad(model, _stage0_loss_fn)
        step_losses: list[float] = []

        for step_i in range(max(1, min(int(steps), 40))):
            h_in, tids, lmask = cached_batch[step_i % len(cached_batch)]
            lval, grads = loss_and_grad(model, h_in, tids, lmask)
            grads = _clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(model, grads)
            mx.eval(lval, model.parameters(), optimizer.state)
            step_losses.append(round(float(lval.item()), 4))
            mx.clear_cache()

        loss_after = eval_mean_loss()
        peak_gb = round(mx.get_peak_memory() / (1024**3), 2)

        # Compute real L2 weight delta ||ΔW||_2
        cur_flat = dict(tree_flatten(model.trainable_parameters()))
        delta_sq = 0.0
        for k, old_v in backup:
            diff = (cur_flat[k] - old_v).astype(mx.float32)
            mx.eval(diff)
            delta_sq += float(mx.sum(diff * diff).item())
        delta_norm = round(math.sqrt(max(0.0, delta_sq)), 5)

        # Free cached h_in before running live 3-Mac sanity probes
        cached_batch.clear()
        mx.clear_cache()

        # 4. Immune-System Sanity Gate (Live 3-Mac Inference with newly mutated weights!)
        sanity_ok = False
        sanity_notes = ""
        try:
            probe_es, _, _, _ = _distributed_generate_locked(
                [{"role": "user", "content": "Responde en una sola frase clara en español: ¿qué hace EITS AI Research Lab?"}],
                max_tokens=70,
                temp=0.0,
                rep_penalty=1.12,
                seed=42,
            )
            probe_json, _, _, _ = _distributed_generate_locked(
                [{"role": "user", "content": 'Devuelve ÚNICAMENTE este JSON válido sin texto extra: {"ok": true, "estado": "coherente"}'}],
                max_tokens=40,
                temp=0.0,
                rep_penalty=1.12,
                seed=43,
            )
            j_start = probe_json.find("{")
            j_end = probe_json.rfind("}")
            parsed_j = json.loads(probe_json[j_start : j_end + 1]) if (j_start != -1 and j_end > j_start) else {}
            es_ok = len(probe_es.strip()) >= 18 and " " in probe_es.strip()
            json_ok = isinstance(parsed_j, dict) and parsed_j.get("ok") is True
            sanity_ok = es_ok and json_ok
            sanity_notes = f"ES_OK={es_ok} | JSON_OK={json_ok} | sample='{probe_es.strip()[:110]}'"
        except Exception as exc:
            sanity_ok = False
            sanity_notes = f"Sanity probe exception: {exc}"

        elapsed = round(time.perf_counter() - t0, 2)
        improved = (not math.isnan(loss_after)) and (loss_after < loss_before) and delta_norm > 0.0

        if sanity_ok and improved:
            dom_dir = ADAPTERS_DIR / dom
            dom_dir.mkdir(parents=True, exist_ok=True)
            next_gen = int(adapters_meta[dom]["generation"]) + 1
            gen_fname = f"gen_{next_gen:03d}.safetensors"
            flat_save = {k: v for k, v in tree_flatten(model.trainable_parameters())}
            mx.save_safetensors(str(dom_dir / gen_fname), flat_save)
            mx.save_safetensors(str(dom_dir / "current.safetensors"), flat_save)

            adapters_meta[dom]["generation"] = next_gen
            adapters_meta[dom]["last_loss_before"] = round(loss_before, 4)
            adapters_meta[dom]["last_loss_after"] = round(loss_after, 4)
            adapters_meta[dom]["last_delta_norm"] = delta_norm
            adapters_meta[dom]["peak_train_gb"] = peak_gb
            adapters_meta[dom]["adapter_file"] = f"{dom}/{gen_fname}"
            adapters_meta[dom]["last_consolidated_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
            _sync_active_summary(dom)
            _persist_state_file(dom)
            print(
                f"[MLX v7 Sleep] COMMITTED {dom} Gen #{next_gen} | loss {loss_before:.4f} -> {loss_after:.4f} | "
                f"||ΔW||={delta_norm} | peak={peak_gb} GB | {elapsed}s | {sanity_notes}",
                flush=True,
            )
            return {
                "ok": True,
                "committed": True,
                "rolled_back": False,
                "adapter": dom,
                "generation": next_gen,
                "examples_used": len(examples[:8]),
                "steps": len(step_losses),
                "loss_before": round(loss_before, 4),
                "loss_after": round(loss_after, 4),
                "step_losses": step_losses,
                "delta_norm": delta_norm,
                "peak_memory_gb": peak_gb,
                "elapsed_sec": elapsed,
                "sanity_passed": True,
                "sanity_notes": sanity_notes,
                "adapter_file": f"{dom}/{gen_fname}",
            }

        # Rollback safely!
        _restore_lora(backup)
        mx.clear_cache()
        print(
            f"[MLX v7 Sleep] ROLLED BACK {dom} (sanity={sanity_ok}, loss {loss_before:.4f} -> {loss_after:.4f}) | {sanity_notes}",
            flush=True,
        )
        return {
            "ok": True,
            "committed": False,
            "rolled_back": True,
            "adapter": dom,
            "generation": int(adapters_meta[dom]["generation"]),
            "examples_used": len(examples[:8]),
            "steps": len(step_losses),
            "loss_before": round(loss_before, 4),
            "loss_after": round(loss_after, 4),
            "step_losses": step_losses,
            "delta_norm": delta_norm,
            "peak_memory_gb": peak_gb,
            "elapsed_sec": elapsed,
            "sanity_passed": sanity_ok,
            "sanity_notes": sanity_notes,
            "adapter_file": adapters_meta[dom].get("adapter_file", ""),
        }

    def rollback_adapter_locked(target_gen: int, adapter: str = "general") -> dict[str, Any]:
        dom = _normalize_adapter(adapter)
        dom_dir = ADAPTERS_DIR / dom
        dom_dir.mkdir(parents=True, exist_ok=True)
        if target_gen <= 0:
            _restore_lora(base_zero_lora)
            cur_p = dom_dir / "current.safetensors"
            if cur_p.exists():
                cur_p.unlink()
            adapters_meta[dom]["generation"] = 0
            adapters_meta[dom]["adapter_file"] = ""
            _sync_active_summary(dom)
            _persist_state_file(dom)
            return {"ok": True, "adapter": dom, "generation": 0, "message": f"Especialista '{dom}' restaurado a Gen #0 en vivo."}
        target_p = dom_dir / f"gen_{target_gen:03d}.safetensors"
        if not target_p.exists():
            return {"ok": False, "error": f"No existe snapshot {dom}/{target_p.name}"}
        loaded = mx.load(str(target_p))
        model.update(tree_unflatten(list(loaded.items())))
        mx.eval(model.parameters())
        mx.save_safetensors(str(dom_dir / "current.safetensors"), loaded)
        adapters_meta[dom]["generation"] = target_gen
        adapters_meta[dom]["adapter_file"] = f"{dom}/{target_p.name}"
        _sync_active_summary(dom)
        _persist_state_file(dom)
        return {"ok": True, "adapter": dom, "generation": target_gen, "message": f"Especialista '{dom}' restaurado en vivo a Gen #{target_gen}."}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except BrokenPipeError:
                pass

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/health"):
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "model": args.model,
                        "world_size": world_size,
                        "kv_bits": args.kv_bits,
                        "active_memory_gb": round(mx.get_active_memory() / (1024**3), 2),
                        "busy": stats["busy"],
                        "consolidating": stats["consolidating"],
                        "requests": stats["requests"],
                        "last_elapsed_sec": stats["last_elapsed_sec"],
                        "last_tok_per_sec": stats["last_tok_per_sec"],
                        "plasticity": plasticity_state,
                    },
                )
            elif self.path.startswith("/v1/models"):
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": args.model, "object": "model"}]},
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json payload: {exc}"})
                return

            if self.path.startswith("/v1/consolidate"):
                with gen_lock:
                    stats["busy"] = True
                    stats["consolidating"] = True
                    try:
                        res = run_sleep_consolidation_locked(
                            examples=list(payload.get("examples") or []),
                            steps=int(payload.get("steps", 10)),
                            lr=float(payload.get("lr", 8e-5)),
                            max_seq_len=int(payload.get("max_seq_len", 384)),
                            adapter=str(payload.get("adapter") or "general"),
                        )
                    except Exception as exc:
                        res = {"ok": False, "error": f"Error en consolidación neuronal: {exc}"}
                    finally:
                        stats["consolidating"] = False
                        stats["busy"] = False
                self._send_json(200 if res.get("ok") else 500, res)
                return

            if self.path.startswith("/v1/adapters/rollback"):
                with gen_lock:
                    stats["busy"] = True
                    try:
                        res = rollback_adapter_locked(
                            int(payload.get("generation", 0)),
                            adapter=str(payload.get("adapter") or "general"),
                        )
                    finally:
                        stats["busy"] = False
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if self.path.startswith("/v1/adapters/switch"):
                with gen_lock:
                    stats["busy"] = True
                    try:
                        dom = _normalize_adapter(payload.get("adapter"))
                        swap_ms = _activate_adapter_locked(dom)
                        res = {
                            "ok": True,
                            "active_adapter": dom,
                            "generation": adapters_meta[dom]["generation"],
                            "swap_ms": swap_ms,
                        }
                    finally:
                        stats["busy"] = False
                self._send_json(200, res)
                return

            if not self.path.startswith("/v1/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return

            messages = payload.get("messages") or []
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": "messages must be a non-empty list"})
                return
            max_tokens = max(32, min(int(payload.get("max_tokens", 700)), 2048))
            temp = max(0.0, min(float(payload.get("temperature", 0.0)), 1.5))
            rep_penalty = max(1.0, min(float(payload.get("repetition_penalty", 1.12)), 1.5))
            seed = int(payload.get("seed", int(time.time()) % 100000))
            req_adapter = payload.get("adapter")

            with gen_lock:
                stats["busy"] = True
                try:
                    swap_ms = _activate_adapter_locked(req_adapter) if req_adapter else 0.0
                    active_dom = plasticity_state["active_adapter"]
                    text, elapsed, gen_toks, prompt_toks = _distributed_generate_locked(
                        messages, max_tokens=max_tokens, temp=temp, rep_penalty=rep_penalty, seed=seed
                    )
                    stats["requests"] += 1
                    stats["last_elapsed_sec"] = round(elapsed, 2)
                    stats["last_tok_per_sec"] = round(gen_toks / elapsed, 1) if elapsed > 0 else 0.0
                finally:
                    stats["busy"] = False

            self._send_json(
                200,
                {
                    "id": f"chatcmpl-eits-{int(time.time())}",
                    "object": "chat.completion",
                    "model": args.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": gen_toks,
                        "total_tokens": prompt_toks + gen_toks,
                    },
                    "cluster_metrics": {
                        "world_size": world_size,
                        "elapsed_sec": round(elapsed, 2),
                        "tokens_per_sec": stats["last_tok_per_sec"],
                        "prompt_tokens": prompt_toks,
                        "gen_tokens": gen_toks,
                        "active_adapter": active_dom,
                        "swap_ms": swap_ms,
                        "neural_generation": adapters_meta[active_dom]["generation"],
                    },
                },
            )

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[MLX v6 Rank 0] Listening on http://{args.host}:{args.port} (Inference + Split-Pipeline Live QLoRA)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

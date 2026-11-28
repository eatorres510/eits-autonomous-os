# EITS Autonomous OS v7 — Frontier-Path Local AI on 3×8 GB Apple Silicon Macs

**Author:** Erick Torres — Independent AI Systems Researcher, Founder of [EITS AI Research Lab](https://eitserv.tech) (Nicaragua & Miami)  
**License:** MIT (`LICENSE`)  
**Release Date:** November 2026  

> **Core Thesis:** You do not need \$100,000 H100 racks to advance practical AI systems research. By combining Thunderbolt distributed pipeline inference, **Split-Pipeline Exact QLoRA**, **11.5 ms Multi-LoRA Hot-Swap** (`0.00 GB` extra RAM), **Test-Time Compute (`Best-of-N`) with deterministic verifiers**, **Holdout-Gated Reinforcement Fine-Tuning (RFT)**, and **MoE-Aware Mixed-Precision Quantization**, three commodity 8 GB Apple Silicon Macs (24 GB total unified RAM, \$0/month API spend) achieve measurable, reproducible specialization gains while safely rejecting overfitting.

---

## 1. Hardware Topology & Measured Baseline

| Node | Role | Silicon & RAM | Interconnect | Software Stack |
|---|---|---|---|---|
| Rank 0 (Master) | `embed_tokens` + `layers[0..15]` + HTTP/Web UI | Apple M2 · 8 GB Unified | Thunderbolt 40 Gbps (MPI/Jaccl) | macOS + MLX + `mlx_lm 0.32.2` |
| Rank 1 | `layers[16..31]` | Apple M1 · 8 GB Unified | Thunderbolt 40 Gbps (MPI/Jaccl) | macOS + MLX + `mlx_lm 0.32.2` |
| Rank 2 | `layers[32..47]` + `lm_head` + **LoRA Backprop** | Apple M1 · 8 GB Unified | Thunderbolt 40 Gbps (MPI/Jaccl) | macOS + MLX + `mlx_lm 0.32.2` |

- **Active Base Model:** `Qwen2.5-14B-Instruct` (`14.770B` params, 4-bit affine `group_size=64`, `7.74 GB` on disk, FP16 KV-cache)
- **Steady-State Metal Footprint:** `3.17 GB` per Mac (well under macOS's `5.33 GB` default wired Metal ceiling)
- **Measured Cluster Throughput:** `5.10 – 7.20 tok/s` end-to-end across 3 nodes

---

## 2. Verified Empirical Results (Measured Live on 3×8 GB Macs)

### 2.1 Split-Pipeline Exact QLoRA & Multi-LoRA Hot-Swap (`4,194,304` LoRA params, Rank 8, `layers[32..47]`)

By placing LoRA adapters exclusively on the final 16 layers hosted on Rank 2 (`layers[32..47]`), Ranks 0–1 execute fast frozen quantized forward passes and stream boundary hidden states once over Thunderbolt, while Rank 2 runs exact reverse-mode autodiff (`nn.value_and_grad`) with **zero cross-node backward stalls**.

| Adapter Domain | Generation | Examples / Steps / LR | Training Loss | `||ΔW||` | Peak Metal (Rank 2) | Sanity Gate (`ES + JSON`) | Hot-Swap Latency | Extra Steady RAM |
|---|---:|---|---:|---:|---:|---|---:|---:|
| `general` | Gen #1 | 3 ex / 10 steps / `8e-5` | `4.9029 → 0.2006` | `5.812` | `3.72 GB` | PASS | `11.76 ms` | `0.00 GB` |
| `science_code` | **Gen #1 (Champion)** | 4 ex / 8 steps / `8e-5` | `3.5979 → 0.7326` | `2.958` | `4.41 GB` | PASS | **`11.52 ms`** | **`0.00 GB`** |
| `research_grants` | **Gen #1 (Co-Champion)** | 6 ex (50/50) / 8 steps / `5e-5` | `4.0818 → 2.1018` | `1.888` | `4.41 GB` | PASS | **`15.80 ms`** | **`0.00 GB`** |
| `latam_strategy` | Gen #1 | 6 ex (50/50) / 8 steps / `5e-5` | `4.1920 → 1.8017` | `1.983` | `3.77 GB` | PASS | `15.80 ms` | `0.00 GB` |
| `science_code` | Gen #2 (Naive RFT) | 5 ex / 8 steps / `8e-5` | `0.6494 → 0.1939` | `2.329` | `4.16 GB` | Rolled back by Holdout Gate | `11.44 ms` | `0.00 GB` |
| `science_code` | Gen #2 (50/50 RFT) | 50/50 / 5 steps / `3e-5` | `0.3888 → 0.2645` | `0.721` | `4.10 GB` | Rolled back (`-4` pt domain variance) | `15.80 ms` | `0.00 GB` |
| `latam_strategy` | Gen #2 (50/50 RFT) | 50/50 / 5 steps / `3e-5` | `1.7137 → 1.2276` | `0.695` | `3.98 GB` | Rolled back (target skill `7→10/10`) | `23.65 ms` | `0.00 GB` |

### 2.2 Fixed 10-Test Disjoint Holdout Benchmark (`holdout_bench.json`, `/100` points)

Every generation is evaluated deterministically against 10 fixed unseen tasks (**zero overlap with the RFT training curriculum**): 4 Python functions checked via isolated unit tests (`/40`), 3 strict JSON schema/anti-hallucination tasks (`/30`), and 3 bilingual Spanish/English engineering & grant-writing tasks (`/30`).

| Adapter & Generation | Verdict | Total Score | Python Code (`/40`) | Strict JSON (`/30`) | Domain (`/30`) | Eval Time | Key Empirical Finding |
|---|---|---:|---:|---:|---:|---:|---|
| `general Gen #1` | Active Generalist | **`63.0 / 100`** | `10.0` | `30.0` | `23.0` | `90.0 s` | Prose preamble leaked into 3/4 Python tasks; missed numeric facts in domain tasks. |
| `science_code Gen #1` | **Active Champion** | **`90.0 / 100` (+27.0)** | **`30.0` (3×)** | **`30.0`** | **`30.0` (+7.0)** | `139.3 s` | **+42.9% relative gain** over generalist via `11.5 ms` hot-swap at `0.00 GB` RAM cost. |
| `research_grants Gen #1` | **Co-Champion** | **`90.0 / 100` (+27.0)** | **`30.0` (3×)** | **`30.0`** | **`30.0` (+7.0)** | `182.9 s` | 50/50 anti-forgetting batch (`||ΔW||=1.89`, `4.41 GB` peak) matched `90/100` on Gen #1. |
| `latam_strategy Gen #1` | Active Specialist | **`77.0 / 100` (+14.0)** | `20.0` | `30.0` | `27.0` | `140.4 s` | `+14.0 pts` over generalist at `3.77 GB` peak Metal. |
| `science_code Gen #2` (Naive) | **Auto-Rolled Back** | **`70.0 / 100` (-20.0)** | `10.0` | `30.0` | `30.0` | `131.5 s` | Training loss fell to `0.1939`, yet Holdout Code regressed `30→10/40`; Gate auto-restored `Gen #1`. |
| `science_code Gen #2` (50/50) | **Auto-Rolled Back** | **`86.0 / 100` (-4.0)** | **`30.0` (0 loss)** | **`30.0`** | `26.0` | `366.4 s` | 50/50 replay + `lr=3e-5` eliminated 100% of code overfitting (`30/40` preserved); Gate caught `-4 pt` domain variance. |
| `latam_strategy Gen #2` (50/50) | **Auto-Rolled Back** | **`76.0 / 100` (-1.0)** | `20.0` | `30.0` | `26.0` | `377.1 s` | Target skill `es_linkedin_proof` improved `7→10/10` (`+3 pts`) with zero code/JSON regression; Gate caught `-4 pt` out-of-domain variance. |

### 2.3 Deterministic 3-Layer Runtime Audit Gate (`audit_engine.py`, `health_auditor.py`, `audit_gate.py`)

Running autonomous 14B agents locally requires **dual gating**: the *Holdout Progress Gate* protects neural weights, while our *Deterministic Runtime Audit Gate* protects actions, databases, and training replay:
- **Layer 1 (Pre-Deploy + Live Gate):** `15/15` deterministic regression tests + `5/5` live checks (Playwright across `1280×720`, `1366×768`, `1440×900`, `0` JS errors, `0 px` overflow, DOM metric honesty).
- **Layer 2 (Runtime Session Audit & Quarantine):** Blocks unverified URLs, internal label leakage, geographic TLD mismatches, and NLnet GenAI Policy v2.0 violations; quarantines low-score autonomous outputs and blocks poisoned playbooks/replay rows. Verified live on Session #18 (`100/100`, 3 verified URLs, 0 quarantined).
- **Layer 3 (6-Hour 7-Invariant Watchdog):** Caught a real unhandled `ValueError` crash on empty `messages=[]` in `mlx_cluster_server.py` on its very first production run (patched to `HTTP 400` across all 3 Macs).

---

## 3. Structural Finding: Why `mlx_lm` Built-In `mixed_3_6` Fails MoE on 8 GB Macs

Auditing all **579 modules** directly from the `.safetensors` headers of `Qwen3-30B-A3B` (`30.532B` params, 48 layers, 128 experts, 8 active/token) reveals an extreme parameter asymmetry:

- **`switch_mlp` sparse experts:** `28.991B` params (**`94.95%`** of total weights)
- **`self_attn.{q,k,v,o}_proj`:** `0.906B` params (**`2.97%`**)
- **`embed_tokens` + `lm_head`:** `0.622B` params (**`2.04%`**)
- **`mlp.gate` (MoE expert routers):** `0.0126B` params (**`0.04%`** — only 24 MB in FP16!)

Apple's built-in `mlx_lm.convert --quant-predicate mixed_3_6` uses a dense-model heuristic (`down_proj` across 20/48 layers upgraded to 6-bit) that inadvertently inflates massive `switch_mlp.down_proj` expert tensors while leaving **100% of MoE routers, `embed_tokens`, and `q/k/o_proj` at 3-bit**. Our MIT-licensed [`quantize_qwen3_moe_eits.py`](quantize_qwen3_moe_eits.py) fixes this with both an MoE-aware predicate and a **low-RAM CPU streaming quantizer (`--streaming`)** that converted upstream `Qwen/Qwen3-30B-A3B` (`56.87 GB` BF16, 16 shards) **directly inside an 8 GB Mac M1 at \$0 cloud cost** (`3199.5 s` / `53.3 min`, `0.00 GB` Metal GPU during conversion, auto-deleting temp BF16 shards to keep `78 GB` disk free, outputting `24` shards = **`12.99 GB` exact**).

### 3.1 Exact Structural Memory Audit (579 Modules, 16/16/16 Split across 3×8 GB Macs)

| Quantization Recipe (`Qwen3-30B-A3B`, 3×8 GB Macs, 16/16/16 split) | Total GB | Peak Mac (Rank 2) | Headroom (<5.33 GB) | Experts Bits | Attention Bits | MoE Router Bits | Embed / `lm_head` |
|---|---:|---:|---:|---|---|---|---|
| Uniform 3-bit (baseline on disk) | `12.44 GB` | `4.19 GB` | `+1.14 GB` | `3` | `3` | `3` | `3 / 3` |
| Apple `mlx_lm` built-in `mixed_3_6` (dense heuristic) | `14.25 GB` | `5.00 GB` | `+0.33 GB` (tight!) | `3, 6` | `3, 6` | **`3` (unprotected!)** | `3 / 6` |
| **EITS MoE-Aware `3/6-bit + FP16 Router`** (`eits_moe_3_6`) | **`12.99 GB`** | **`4.41 GB`** | **`+0.92 GB` (2.79×)** | `3` | **`6`** | **`FP16 (unquantized)`** | **`6 / 6`** |
| **EITS MoE-Aware `3/8-bit + FP16 Router`** (`eits_moe_3_8`) | `13.35 GB` | `4.55 GB` | `+0.78 GB` | `3` | `8` | `FP16` | `8 / 8` |
| **EITS MoE-Aware `2/6-bit + FP16 Router`** (`eits_moe_2_6`) | `9.62 GB` | `3.28 GB` | `+2.05 GB` | `2` | `6` | `FP16` | `6 / 6` |
| Uniform 4-bit (OOMs 8 GB Macs before KV cache) | `16.00 GB` | `5.39 GB` | `-0.06 GB` (OOM) | `4` | `4` | `4` | `4 / 4` |

### 3.2 Controlled Live 3×8 GB Holdout Benchmark (`benchmark_moe_cluster.py`, `temp=0.0`, `kv_bits=4`, Zero-Shot)

Running the exact same fixed 10-test `holdout_bench.json` across all 3 Thunderbolt-linked 8 GB Macs confirms the structural thesis empirically — **with zero OOM and zero LoRA fine-tuning**:

| Model & Quantization (3×8 GB Macs, Live) | Total (`/100`) | Python Code (`/40`) | Strict JSON (`/30`) | Domain ES/EN (`/30`) | Avg Speed | Peak Metal / Mac | Margin (<5.33 GB) | Key Live Observation |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2.5-14B-4bit` + `general Gen #1` (LoRA) | `63.0` | `10.0` (1/4) | `30.0` | `23.0` | `5.1–7.2 tok/s` | `3.17 GB` | `+2.16 GB` | Generalist dense baseline. |
| `Qwen3-30B-A3B` **Uniform 3-bit** (zero-shot) | `80.0` | `20.0` (2/4) | `30.0` | `30.0` | **`23.29 tok/s`** | `4.500 GB` | `+0.830 GB` | Failed `code_pipeline_split` (`SyntaxError` truncation); minor Spanish typo (`"dispositos"`). |
| **`Qwen3-30B-A3B` EITS `eits_moe_3_6` + FP16 Router** (zero-shot) | **`87.0` (+7.0)** | **`30.0` (+50%!)** | **`30.0`** | `27.0`* | **`18.67 tok/s`** | **`4.825 GB`** | **`+0.505 GB`** | **Solved `code_pipeline_split` zero-shot** (`3/4` Python unit tests, matching LoRA Champion) at **2.6×–3.7×** the speed of 14B dense! |
| `Qwen2.5-14B-4bit` + `science_code Gen #1` (LoRA Champion) | **`90.0`** | **`30.0`** (3/4) | **`30.0`** | **`30.0`** | `5.1–7.2 tok/s` | `3.17 GB` | `+2.16 GB` | Highest overall score + live Split-Pipeline QLoRA & `11.5 ms` Multi-LoRA Hot-Swap. |

> *\*Transparent Scoring Note on `es_linkedin_proof` (`7/10` for `eits_moe_3_6`):* On `es_linkedin_proof`, `eits_moe_3_6` generated fluent, accurate Spanish and wrote the real hardware metric using standard Spanish decimal comma notation (`"3,17 GB"`), whereas the fixed literal regex validator looked for `"3.17"`. We strictly preserve the unmodified deterministic score (**`87.0 / 100`**) and report the exact cause transparently.
>
> **100% Live Hardware Verification:** Every metric in Sections 1, 2, and 3 — including the 53.3-minute 8 GB CPU streaming conversion of `Qwen/Qwen3-30B-A3B` BF16 (`12.99 GB` exact) and the controlled 3×8 GB distributed Holdout comparison (`80.0 → 87.0/100`, Code `20 → 30/40`, `4.825 GB` peak Metal) — was executed live on Erick Torres's physical 3×8 GB Apple Silicon cluster at **\$0 cloud cost**.

---

## 4. Reproducing Our Results

```bash
# 1. Reproduce the MoE tensor & per-rank memory audit (zero GPU RAM needed)
python3 quantize_qwen3_moe_eits.py --audit /opt/eits-lab/models/qwen3-30b-a3b-3bit

# 2. Stream-quantize Qwen3-30B-A3B BF16 -> EITS MoE-Aware 3/6-bit + FP16 Router INSIDE an 8 GB Mac ($0 cloud!)
python3 quantize_qwen3_moe_eits.py \
  --hf-path Qwen/Qwen3-30B-A3B \
  --mlx-path ./qwen3-30b-a3b-eits-mixed-3-6 \
  --recipe eits_moe_3_6 \
  --streaming \
  --layers-per-shard 2

# 3. Run the controlled 3-Mac distributed Holdout Benchmark (temp=0.0, kv_bits=4)
#    (Run across ranks 0..2 with MLX_RANK and MLX_HOSTFILE configured over Thunderbolt)
python3 benchmark_moe_cluster.py \
  --model ./qwen3-30b-a3b-eits-mixed-3-6 \
  --label qwen3_30b_a3b_eits_moe_3_6 \
  --kv-bits 4 \
  --bench-json ./holdout_bench.json \
  --out-json ./bench_qwen3_eits_3_6.json

# 4. Inspect the fixed 10-test disjoint Holdout Benchmark & verified raw results
cat holdout_bench.json
cat BENCHMARK_RESULTS.json
```

---

## 5. Files in This Release

- `technical_report.html` — Printable, self-contained Technical Preprint (Spanish & English figures/tables)
- `mlx_cluster_server.py` — 3-node MLX Pipeline Server with Split-Pipeline Exact QLoRA & Multi-LoRA Hot-Swap
- `rft_engine.py` — Fixed 10-test Holdout Benchmark + Nocturnal Rejection Sampling Fine-Tuning + Auto-Rollback Gate
- `audit_engine.py` & `health_auditor.py` — Deterministic 3-Layer Runtime Audit Gate & 7-Invariant Watchdog
- `quantize_qwen3_moe_eits.py` — EITS MoE-Aware Mixed-Precision Predicate, Safetensors Auditor & 8 GB Streaming Quantizer
- `benchmark_moe_cluster.py` — Controlled 3-Mac MLX Distributed Holdout & Per-Rank Metal Peak Benchmark Harness
- `holdout_bench.json` — Exported deterministic 10-test evaluation benchmark (zero overlap with RFT curriculum)
- `BENCHMARK_RESULTS.json` — Exact verified JSON dump of all live cluster runs, MoE structural audit, & live 3×8 GB MoE ablation
- `LICENSE` — MIT License

---

## 6. Resumen en Español

EITS Autonomous OS v7 demuestra con métricas 100% ejecutadas en vivo sobre 3 Macs Apple Silicon de 8 GB (24 GB de RAM unificada total, costo \$0/mes en APIs y \$0 en nube) que el camino hacia capacidades de frontera en hardware accesible pasa por ingeniería de sistemas: QLoRA exacto por pipeline dividido (`3.72–4.41 GB` pico Metal), 4 especialistas Multi-LoRA entrenados en vivo con cambio en caliente en `11.5–15.8 ms` sin RAM adicional (`63.0 → 90.0/100` en `science_code` y `research_grants`), doble compuerta determinista (*Holdout Progress Gate* para pesos + *Runtime Audit Gate* de 3 capas para acciones y datos), y cuantización mixta streaming consciente de MoE (`eits_moe_3_6`) que convirtió `Qwen/Qwen3-30B-A3B` BF16 (`56.87 GB`) dentro de un Mac M1 de 8 GB en `53.3 min` (`12.99 GB` exactos, 48/48 routers en FP16) y **en benchmark distribuido en vivo sobre 3×8 GB elevó el Holdout de `80.0 → 87.0/100` (`+50%` en pruebas unitarias de Python, `20 → 30/40`) a `18.67 tok/s` (`~3×` más rápido que 14B denso) con pico de `4.825 GB` Metal sin OOM**.

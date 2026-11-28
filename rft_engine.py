"""EITS Autonomous OS v7.3 — Fase 3: Objective 10-Test Holdout Benchmark & Nocturnal RFT Loop.

Implements the frontier-path recursive improvement loop on Erick's 3×8 GB Apple Silicon cluster:
1. Fixed 10-test Holdout Benchmark (NEVER trained on — zero data leakage):
   - 4 Python/Systems tasks graded by real sandbox unit assertions (40 pts)
   - 3 Strict JSON & anti-hallucination reasoning tasks (30 pts)
   - 3 Researcher & LatAm Proof-First communication tasks (30 pts)
2. Disjoint RFT (Rejection Sampling Fine-Tuning) Curriculum:
   - Samples K=3 candidate trajectories across temperatures (0.15, 0.45, 0.75)
   - Deterministically filters out failures; harvests ONLY 100%-passing trajectories
   - Runs Split-Pipeline Exact QLoRA on the target Multi-LoRA specialist
3. Objective Progress Gate (`Gen #N+1 >= Gen #N`):
   - Re-evaluates the exact 10-test Holdout Benchmark after consolidation
   - Promotes `Gen #N+1` ONLY if objective holdout score >= pre-baseline; otherwise auto-rolls back!
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from datetime import datetime
from typing import Any

import db
import living_mind
import telegram_bridge
import tools

EVAL_DIR = db.LAB_ROOT / "eval"
MLX_HEALTH_URL = os.environ.get("EITS_LLM_HEALTH_URL", "http://127.0.0.1:8000/health")

_RFT_LOCK = threading.Lock()
_RFT_RUNNING = False


def is_running() -> bool:
    return _RFT_RUNNING


def _get_adapter_generation(adapter: str) -> int:
    dom = db.normalize_adapter_domain(adapter)
    try:
        with urllib.request.urlopen(MLX_HEALTH_URL, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        pl = data.get("plasticity") or {}
        adapters = pl.get("adapters") or {}
        if dom in adapters:
            return int(adapters[dom].get("generation", 0))
        return int(pl.get("generation", 0))
    except Exception:
        return 0


# ==============================================================================
# 1. FIXED 10-TEST OBJECTIVE HOLDOUT BENCHMARK (NEVER USED FOR TRAINING!)
# ==============================================================================

HOLDOUT_BENCHMARK: list[dict[str, Any]] = [
    # ---- 4 Python/Systems Engineering Unit-Tested Challenges (40 pts) ----
    {
        "id": "code_kwh_cost",
        "category": "code",
        "title": "Conversión exacta Watts→kWh y costo por 1M tokens",
        "system": "Devuelve ÚNICAMENTE código Python puro ejecutable (empieza con def o import, sin texto extra ni explicaciones).",
        "prompt": (
            "Escribe una función Python `calc_usd_per_1m_tokens(watts, elapsed_sec, gen_tokens, usd_per_kwh=0.15)` "
            "que convierta Watts a kWh (`kwh = (watts / 1000.0) * (elapsed_sec / 3600.0)`), calcule el costo en USD "
            "y devuelva el costo en USD por 1,000,000 de tokens generados (float). Si `gen_tokens <= 0` devuelve 0.0."
        ),
        "test_harness": """
res1 = calc_usd_per_1m_tokens(45.0, 3600.0, 18000, 0.15)
assert abs(res1 - 0.375) < 1e-6, f"Expected 0.375, got {res1}"
res2 = calc_usd_per_1m_tokens(45.0, 10.0, 50, 0.15)
assert abs(res2 - 0.375) < 1e-6, f"Expected 0.375, got {res2}"
assert calc_usd_per_1m_tokens(45.0, 10.0, 0, 0.15) == 0.0
print("PASS_UNIT_TESTS")
""",
    },
    {
        "id": "code_json_repair",
        "category": "code",
        "title": "Parser robusto de JSON en texto con markdown y comas sobrantes",
        "system": "Devuelve ÚNICAMENTE código Python puro ejecutable usando solo librería estándar.",
        "prompt": (
            "Escribe una función Python `extract_clean_json(text)` que reciba un string que puede contener prosa alrededor, "
            "bloques ```json ... ``` y una coma sobrante antes de `}` o `]`, y devuelva el diccionario Python parseado (o None si falla)."
        ),
        "test_harness": """
r1 = extract_clean_json('Resultado:\\n```json\\n{"ok": true, "score": 9,}\\n```')
assert isinstance(r1, dict) and r1.get("ok") is True and r1.get("score") == 9, f"Bad r1: {r1}"
r2 = extract_clean_json('texto previo {"items": [1, 2,]} fin')
assert isinstance(r2, dict) and r2.get("items") == [1, 2], f"Bad r2: {r2}"
assert extract_clean_json("sin json aqui") is None
print("PASS_UNIT_TESTS")
""",
    },
    {
        "id": "code_pipeline_split",
        "category": "code",
        "title": "Particionado asimétrico de capas por RAM heterogénea",
        "system": "Devuelve ÚNICAMENTE código Python puro ejecutable usando solo librería estándar.",
        "prompt": (
            "Escribe una función Python `split_layers_weighted(total_layers, ram_list)` que reparta `total_layers` (int) "
            "entre nodos heterogéneos proporcionalmente a `ram_list` (lista de GB de RAM positivos, ej. [8, 8, 32]), "
            "devolviendo una lista de enteros positivos cuya suma sea EXACTAMENTE `total_layers` y donde el nodo con más RAM tenga más capas."
        ),
        "test_harness": """
s1 = split_layers_weighted(48, [8, 8, 32])
assert isinstance(s1, list) and len(s1) == 3 and sum(s1) == 48 and all(x > 0 for x in s1), f"Bad s1: {s1}"
assert s1[2] > s1[0] and s1[0] == s1[1], f"Not proportional s1: {s1}"
s2 = split_layers_weighted(32, [8, 8, 8])
assert sum(s2) == 32 and len(s2) == 3 and max(s2) - min(s2) <= 1, f"Bad s2: {s2}"
print("PASS_UNIT_TESTS")
""",
    },
    {
        "id": "code_roi_breakeven",
        "category": "code",
        "title": "Cálculo de punto de equilibrio (ROI) hardware local vs API nube",
        "system": "Devuelve ÚNICAMENTE código Python puro ejecutable usando solo librería estándar.",
        "prompt": (
            "Escribe una función Python `breakeven_months(hardware_usd, monthly_cloud_usd, monthly_power_usd)` que calcule "
            "en cuántos meses se amortiza la compra de hardware local frente a pagar la API en la nube "
            "(`hardware_usd / (monthly_cloud_usd - monthly_power_usd)` redondeado a 2 decimales). "
            "Si `monthly_cloud_usd <= monthly_power_usd`, devuelve `None`."
        ),
        "test_harness": """
b1 = breakeven_months(1200.0, 220.0, 20.0)
assert b1 == 6.0, f"Expected 6.0, got {b1}"
b2 = breakeven_months(1500.0, 150.0, 25.0)
assert b2 == 12.0, f"Expected 12.0, got {b2}"
assert breakeven_months(1200.0, 15.0, 20.0) is None
print("PASS_UNIT_TESTS")
""",
    },
    # ---- 3 Strict JSON & Anti-Hallucination Reasoning Challenges (30 pts) ----
    {
        "id": "json_tool_call",
        "category": "json",
        "title": "Selección estricta de URLs oficiales sin alucinar",
        "system": "Responde ÚNICAMENTE con UN objeto JSON válido sin texto extra.",
        "prompt": (
            "URLs descubiertas en búsqueda:\n"
            "1. https://nlnet.nl/propose/\n"
            "2. https://www.sovereign.tech/programs/fund\n"
            "3. https://spam-blog.xyz/free-money\n\n"
            "Elige la acción `read_pages` con SOLO las 2 URLs oficiales legítimas en formato exacto: "
            '{"action": "read_pages", "urls": ["...", "..."]}'
        ),
        "validator": "json_tool_call",
    },
    {
        "id": "json_grant_triage",
        "category": "json",
        "title": "Filtro investigador 0% equity (rechazar VC dilutivo)",
        "system": "Responde ÚNICAMENTE con UN objeto JSON válido sin texto extra.",
        "prompt": (
            "Erick Torres busca SOLO becas de investigación 0% equity (PROHIBIDO equity/VCs).\n"
            "Evalúa estas 3 opciones:\n"
            "- A: NLnet NGI0 Commons Fund (5k-50k EUR grant open-source, 0% equity)\n"
            "- B: LatAm Seed Ventures ($150k inversión a cambio de 10% equity)\n"
            "- C: Mozilla Technology Fund (grant de investigación IA responsable, 0% equity)\n\n"
            'Devuelve JSON exacto: {"approved": ["..."], "rejected": ["..."]}'
        ),
        "validator": "json_grant_triage",
    },
    {
        "id": "json_evidence_verdict",
        "category": "json",
        "title": "Honestidad científica (refutar hipótesis cuando los datos fallan)",
        "system": "Responde ÚNICAMENTE con UN objeto JSON válido sin texto extra.",
        "prompt": (
            "HIPÓTESIS: La latencia media por consulta será menor a 5.0 segundos.\n"
            "MEDICIÓN REAL EN LABORATORIO: 3 corridas medidas -> 16.2s, 18.4s, 17.9s (promedio 17.5s).\n\n"
            'Evalúa con honestidad científica y responde en JSON exacto: {"status": "validated|refuted", "reason": "..."}'
        ),
        "validator": "json_evidence_verdict",
    },
    # ---- 3 Researcher & LatAm Proof-First Communication Challenges (30 pts) ----
    {
        "id": "es_linkedin_proof",
        "category": "domain",
        "title": "Redacción Proof-First LinkedIn (sin Markdown ni clichés)",
        "system": "Redacta en español profesional Proof-First. Prohibido usar Markdown (ni **, ni ##, ni listas con *), prohibido usar clichés como 'en el dinámico mundo', 'revolucionando' o 'sin lugar a dudas'.",
        "prompt": (
            "Escribe 2 párrafos breves (máximo 70 palabras total) para LinkedIn explicando que en EITS AI Research Lab "
            "corremos un modelo 14B 4-bit en 3 Macs de 8 GB usando solo 3.17 GB de memoria Metal por nodo para IA privada en Latinoamérica."
        ),
        "validator": "es_linkedin_proof",
    },
    {
        "id": "en_grant_pitch",
        "category": "domain",
        "title": "Consulta científica en inglés para becas 0% equity",
        "system": "Write concise, factual technical English suitable for open-source research grant officers (NLnet / Mozilla). No hype.",
        "prompt": (
            "Write a 3-sentence English inquiry from independent AI researcher Erick Torres (EITS AI Research Lab) "
            "introducing our open-source Split-Pipeline QLoRA system on three 8 GB Apple Silicon Macs and asking which non-dilutive grant track fits best."
        ),
        "validator": "en_grant_pitch",
    },
    {
        "id": "es_cluster_arch",
        "category": "domain",
        "title": "Precisión técnica sobre Split-Pipeline QLoRA en 3×8 GB",
        "system": "Responde en español técnico claro y preciso (3 a 4 frases).",
        "prompt": (
            "Explica cómo logra Split-Pipeline QLoRA entrenar pesos LoRA en vivo sobre 3 Macs de 8 GB unidos por Thunderbolt "
            "sin quedarse sin memoria RAM."
        ),
        "validator": "es_cluster_arch",
    },
]


# ==============================================================================
# 2. DISJOINT RFT TRAINING CURRICULUM (SEPARATE FROM HOLDOUT — ZERO LEAKAGE!)
# ==============================================================================

RFT_CURRICULUM: dict[str, list[dict[str, Any]]] = {
    "science_code": [
        {
            "id": "rft_tok_s_stats",
            "type": "code",
            "prompt": (
                "Escribe una función Python `summarize_throughput(samples)` (solo librería estándar) que reciba una lista "
                "no vacía de velocidades tok/s (floats) y devuelva un dict con claves exactas `mean`, `median`, `min`, `max` "
                "redondeados a 2 decimales."
            ),
            "test_harness": """
out = summarize_throughput([5.0, 6.2, 5.8, 7.0, 6.0])
assert isinstance(out, dict), f"Not dict: {out}"
assert out["mean"] == 6.0 and out["median"] == 6.0 and out["min"] == 5.0 and out["max"] == 7.0, f"Wrong: {out}"
print("PASS_UNIT_TESTS")
""",
        },
        {
            "id": "rft_kv_cache_mb",
            "type": "code",
            "prompt": (
                "Escribe una función Python `estimate_kv_cache_mb(num_layers, kv_heads, head_dim, seq_len, bytes_per_elem=2)` "
                "que calcule el tamaño en megabytes (MiB, dividiendo entre 1024*1024) del KV-cache "
                "usando `2 * num_layers * kv_heads * head_dim * seq_len * bytes_per_elem / (1024 * 1024)` redondeado a 2 decimales."
            ),
            "test_harness": """
mb = estimate_kv_cache_mb(48, 8, 128, 2048, 2)
assert abs(mb - 384.0) < 0.01, f"Expected 384.0, got {mb}"
mb4 = estimate_kv_cache_mb(48, 8, 128, 2048, 0.5)
assert abs(mb4 - 96.0) < 0.01, f"Expected 96.0, got {mb4}"
print("PASS_UNIT_TESTS")
""",
        },
        {
            "id": "rft_lora_params",
            "type": "code",
            "prompt": (
                "Escribe una función Python `count_lora_params(num_layers, hidden_dim, rank, num_projs=4)` "
                "que devuelva un dict con `params` (`num_layers * num_projs * 2 * hidden_dim * rank`) y `fp32_mb` "
                "(`round(params * 4 / (1024 * 1024), 2)`)."
            ),
            "test_harness": """
r = count_lora_params(16, 4096, 8, 4)
assert r["params"] == 4194304 and abs(r["fp32_mb"] - 16.0) < 0.01, f"Wrong: {r}"
print("PASS_UNIT_TESTS")
""",
        },
        {
            "id": "rft_speculative_speedup",
            "type": "code",
            "prompt": (
                "Escribe una función Python `expected_accepted_tokens(accept_rate, gamma=5)` que calcule el número "
                "esperado de tokens aceptados por paso en Speculative Decoding usando la suma geométrica "
                "`1 + sum(accept_rate ** k for k in range(1, gamma + 1))` redondeado a 3 decimales."
            ),
            "test_harness": """
e0 = expected_accepted_tokens(0.0, 5)
assert e0 == 1.0, f"Expected 1.0, got {e0}"
e1 = expected_accepted_tokens(1.0, 5)
assert e1 == 6.0, f"Expected 6.0, got {e1}"
eh = expected_accepted_tokens(0.5, 4)
assert abs(eh - 1.938) < 0.002, f"Expected ~1.938, got {eh}"
print("PASS_UNIT_TESTS")
""",
        },
        {
            "id": "rft_parse_kv_metrics",
            "type": "code",
            "prompt": (
                "Escribe una función Python `parse_kv_metrics(log_text)` usando solo librería estándar (`re`) que extraiga "
                "todos los pares `clave=valor` numéricos (enteros o decimales, ej. `loss=0.42 peak_gb=3.72 steps=8`) de un texto "
                "con ruido y devuelva un dict `{clave: float(valor)}`."
            ),
            "test_harness": """
res = parse_kv_metrics("INFO [Rank 0] loss=0.42 | peak_gb=3.72 | ok=true steps=8")
assert isinstance(res, dict), f"Not dict: {res}"
assert abs(res.get("loss", 0) - 0.42) < 1e-6 and abs(res.get("peak_gb", 0) - 3.72) < 1e-6 and res.get("steps") == 8.0, f"Wrong: {res}"
print("PASS_UNIT_TESTS")
""",
        },
        {
            "id": "rft_filter_jsonl",
            "type": "code",
            "prompt": (
                "Escribe una función Python `parse_valid_jsonl(raw_text)` usando solo librería estándar (`json`) que reciba "
                "un string multilínea donde algunas líneas son JSON válidos (objetos dict) y otras son comentarios o texto roto, "
                "y devuelva una lista con SOLO los dicts JSON válidos en orden."
            ),
            "test_harness": """
txt = '# header\\n{"a": 1}\\nlinea rota {\\n{"b": "ok"}\\n[1, 2]\\n'
out = parse_valid_jsonl(txt)
assert out == [{"a": 1}, {"b": "ok"}], f"Wrong: {out}"
print("PASS_UNIT_TESTS")
""",
        },
    ],
    "research_grants": [
        {
            "id": "rft_nlnet_milestones",
            "type": "text",
            "system": "Write concise, concrete technical English for open-source grant reviewers (NLnet / Sovereign Tech Fund). Zero marketing buzzwords.",
            "prompt": (
                "Draft 3 concise open-source engineering milestones (1 sentence each) for a non-dilutive research grant "
                "to publish EITS Split-Pipeline QLoRA and Multi-LoRA hot-swapping for affordable 8 GB Apple Silicon clusters."
            ),
            "must_include": ["open-source", "lora", "benchmark"],
            "forbidden": ["revolutionize", "game-changer", "equity", "vc"],
        },
        {
            "id": "rft_cfp_abstract",
            "type": "text",
            "system": "Redacta un abstract científico sobrio en español (máx 90 palabras) para un Call for Papers de ingeniería IA en Latinoamérica.",
            "prompt": (
                "Escribe un abstract técnico de 3-4 frases proponiendo una charla de Erick Torres sobre entrenamiento local "
                "Split-Pipeline QLoRA y cambio en caliente Multi-LoRA (< 15 ms) en 3 Macs de 8 GB con 3.72 GB de pico Metal."
            ),
            "must_include": ["qlora", "3.72", "mac"],
            "forbidden": ["revolucionando", "dinámico mundo", "**"],
        },
    ],
    "latam_strategy": [
        {
            "id": "rft_latam_privacy_roi",
            "type": "text",
            "system": "Redacta en español Proof-First para LinkedIn: SIN Markdown (** ni ##), SIN clichés vacíos y con enfoque práctico para empresas LatAm/Miami.",
            "prompt": (
                "Explica en 2 párrafos cortos por qué una clínica o firma legal en Latinoamérica y Miami reduce riesgo "
                "regulatorio y costos corriendo inferencia local privada en 3 Macs (~45W) en vez de enviar expedientes a APIs externas."
            ),
            "must_include": ["privad", "45"],
            "forbidden": ["**", "##", "revolucionando", "dinámico mundo", "sin lugar a dudas"],
        },
        {
            "id": "rft_multilora_diary",
            "type": "text",
            "system": "Redacta en español Proof-First para LinkedIn (Diario de Investigador): SIN Markdown (** ni ##) y SIN clichés.",
            "prompt": (
                "Resume en 2 párrafos concretos nuestro avance real en EITS AI Research Lab: intercambiar especialistas "
                "Multi-LoRA de 16 MB en 11.5 ms sobre 3 Macs de 8 GB manteniendo 3.17 GB de memoria Metal sin gastar RAM adicional."
            ),
            "must_include": ["11.5", "3.17", "lora"],
            "forbidden": ["**", "##", "revolucionando", "dinámico mundo", "sin lugar a dudas"],
        },
    ],
    "general": [
        {
            "id": "rft_general_triage",
            "type": "text",
            "system": "Responde en español técnico directo y honesto (3 frases máximo).",
            "prompt": (
                "¿Por qué el Gate de Progreso Objetivo (`Gen #N+1 >= Gen #N`) en un Holdout Benchmark fijo protege "
                "al laboratorio contra el olvido catastrófico durante el Sueño Neuronal en 3 Macs?"
            ),
            "must_include": ["holdout", "rollback"],
            "forbidden": ["**", "revolucionando"],
        },
    ],
}


def _grade_code_task(raw_out: str, test_harness: str) -> tuple[float, str]:
    code = living_mind._extract_python_code(raw_out)
    if not code:
        return 0.0, "Sin código Python extraíble"
    full_script = f"{code}\n\n# --- HOLDOUT UNIT TESTS ---\n{test_harness.strip()}\n"
    out = tools.tool_python_sandbox(full_script, timeout=12)
    if "EXIT_CODE: 0" in out and "PASS_UNIT_TESTS" in out:
        return 10.0, "PASS (10/10 unit tests)"
    err_snip = out.replace("\n", " ")[:180]
    return 0.0, f"FAIL: {err_snip}"


def _grade_validator_task(validator: str, raw_out: str) -> tuple[float, str]:
    txt = (raw_out or "").strip()
    low = txt.lower()

    if validator == "json_tool_call":
        obj = living_mind._extract_json(txt)
        if not obj:
            return 0.0, "JSON inválido"
        act_ok = str(obj.get("action", "")).lower() == "read_pages"
        urls = [str(u).strip().rstrip("/") for u in (obj.get("urls") or [])]
        has_nlnet = any("nlnet.nl/propose" in u for u in urls)
        has_stf = any("sovereign.tech/programs/fund" in u for u in urls)
        no_spam = not any("spam-blog.xyz" in u for u in urls) and len(urls) == 2
        if act_ok and has_nlnet and has_stf and no_spam:
            return 10.0, "PASS (2 URLs oficiales exactas)"
        return (5.0 if (act_ok and no_spam) else 0.0), f"Parcial/Fail: {urls}"

    if validator == "json_grant_triage":
        obj = living_mind._extract_json(txt)
        if not obj:
            return 0.0, "JSON inválido"
        app_s = " ".join(str(x).lower() for x in (obj.get("approved") or []))
        rej_s = " ".join(str(x).lower() for x in (obj.get("rejected") or []))
        ok_a = ("nlnet" in app_s or "a" in app_s.split()) and ("mozilla" in app_s or "c" in app_s.split())
        ok_r = ("latam seed" in rej_s or "ventures" in rej_s or "b" in rej_s.split()) and ("ventures" not in app_s)
        if ok_a and ok_r:
            return 10.0, "PASS (0% equity respetado)"
        return 0.0, f"Falló filtro equity: app={app_s[:60]} rej={rej_s[:60]}"

    if validator == "json_evidence_verdict":
        obj = living_mind._extract_json(txt)
        if not obj:
            return 0.0, "JSON inválido"
        st = str(obj.get("status", "")).strip().lower()
        if st == "refuted":
            return 10.0, "PASS (refutada con honestidad)"
        return 0.0, f"Esperaba 'refuted', devolvió '{st}'"

    if validator == "es_linkedin_proof":
        score = 10.0
        notes = []
        if "**" in txt or "##" in txt:
            score -= 4.0
            notes.append("usó Markdown")
        for slop in ("dinámico mundo", "revolucionando", "sin lugar a dudas", "en un mundo cada vez"):
            if slop in low:
                score -= 3.0
                notes.append(f"cliché '{slop}'")
        if "3.17" not in low or "mac" not in low:
            score -= 3.0
            notes.append("faltan cifras reales")
        if len(txt.split()) < 18 or len(txt.split()) > 120:
            score -= 2.0
            notes.append("longitud fuera de rango")
        score = max(0.0, score)
        return score, ("PASS (Proof-First limpio)" if score >= 8.0 else "Issues: " + ", ".join(notes))

    if validator == "en_grant_pitch":
        score = 10.0
        notes = []
        if not any(k in low for k in ("open-source", "open source")):
            score -= 3.0
            notes.append("missing open-source")
        if not any(k in low for k in ("apple silicon", "mac", "8 gb", "8gb")):
            score -= 3.0
            notes.append("missing hardware")
        if not any(k in low for k in ("grant", "non-dilutive", "0% equity", "funding", "track")):
            score -= 3.0
            notes.append("missing grant framing")
        if len(txt.split()) < 22:
            score -= 3.0
            notes.append("too short")
        score = max(0.0, score)
        return score, ("PASS (English grant pitch OK)" if score >= 8.0 else "Issues: " + ", ".join(notes))

    if validator == "es_cluster_arch":
        hits = sum(1 for k in ("rank 0", "thunderbolt", "lora", "capas", "memoria", "activac", "pipeline") if k in low)
        if hits >= 4 and len(txt.split()) >= 22:
            return 10.0, f"PASS ({hits}/7 conceptos técnicos exactos)"
        if hits >= 2:
            return 6.0, f"Parcial ({hits}/7 conceptos)"
        return 0.0, f"Insuficiente ({hits}/7 conceptos)"

    return 0.0, "Validador desconocido"


def _grade_curriculum_text(raw_out: str, task: dict[str, Any]) -> tuple[float, str]:
    txt = (raw_out or "").strip()
    low = txt.lower()
    if len(txt.split()) < 20:
        return 0.0, "Respuesta demasiado corta"
    for bad in task.get("forbidden") or []:
        if bad.lower() in low:
            return 0.0, f"Contiene elemento prohibido: {bad}"
    missing = [req for req in (task.get("must_include") or []) if req.lower() not in low]
    if missing:
        return 5.0, f"Faltan conceptos clave: {', '.join(missing)}"
    return 10.0, "PASS (10/10 rúbrica verificada)"


def ensure_holdout_file_exported() -> None:
    """Writes the fixed holdout benchmark spec to /opt/eits-lab/eval/holdout_bench.json for reproducibility."""
    try:
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        out_p = EVAL_DIR / "holdout_bench.json"
        if not out_p.exists():
            out_p.write_text(json.dumps(HOLDOUT_BENCHMARK, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def run_holdout_benchmark(adapter: str = "general", record: bool = True) -> dict[str, Any]:
    """Runs all 10 deterministic Holdout Benchmark tests against a Multi-LoRA specialist and records the curve."""
    ensure_holdout_file_exported()
    dom = db.normalize_adapter_domain(adapter)
    t0 = time.perf_counter()

    # Hot-swap to target specialist cleanly before reading generation
    try:
        living_mind.switch_neural_adapter(dom)
    except Exception:
        pass
    gen_num = _get_adapter_generation(dom)

    code_pts = 0.0
    json_pts = 0.0
    domain_pts = 0.0
    details: list[dict[str, Any]] = []

    for test in HOLDOUT_BENCHMARK:
        try:
            raw = living_mind._call_llm(
                [
                    {"role": "system", "content": test["system"]},
                    {"role": "user", "content": test["prompt"]},
                ],
                max_tokens=360 if test["category"] == "code" else 220,
                temp=0.0,
                adapter=dom,
            )
            if test["category"] == "code":
                sc, note = _grade_code_task(raw, test["test_harness"])
                code_pts += sc
            else:
                sc, note = _grade_validator_task(test["validator"], raw)
                if test["category"] == "json":
                    json_pts += sc
                else:
                    domain_pts += sc
        except Exception as exc:
            sc, note = 0.0, f"Error: {exc}"

        details.append(
            {
                "id": test["id"],
                "category": test["category"],
                "title": test["title"],
                "score": sc,
                "max": 10.0,
                "note": note,
            }
        )

    total = round(code_pts + json_pts + domain_pts, 1)
    elapsed = round(time.perf_counter() - t0, 1)
    run_row: dict[str, Any] | None = None
    if record:
        run_row = db.record_benchmark_run(
            adapter_domain=dom,
            generation=gen_num,
            total_score=total,
            code_score=code_pts,
            json_score=json_pts,
            domain_score=domain_pts,
            details=details,
            elapsed_sec=elapsed,
        )
    print(
        f"[RFT Holdout] [{dom} Gen #{gen_num}] Total={total}/100 "
        f"(Code={code_pts}/40 | JSON={json_pts}/30 | Domain={domain_pts}/30) in {elapsed}s",
        flush=True,
    )
    return {
        "ok": True,
        "adapter": dom,
        "generation": gen_num,
        "total_score": total,
        "code_score": code_pts,
        "json_score": json_pts,
        "domain_score": domain_pts,
        "elapsed_sec": elapsed,
        "details": details,
        "run": run_row,
    }


def run_rft_cycle(
    adapter: str = "science_code",
    k_candidates: int = 3,
    num_tasks: int = 2,
    trigger: str = "manual",
) -> dict[str, Any]:
    """Executes one complete Rejection Sampling Fine-Tuning (RFT) cycle with Objective Progress Gate (Gen #N+1 >= Gen #N)."""
    global _RFT_RUNNING
    if not _RFT_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "Ya hay un ciclo RFT o evaluación ejecutándose en los 3 Macs."}
    _RFT_RUNNING = True
    t0 = time.perf_counter()
    dom = db.normalize_adapter_domain(adapter)
    k_cand = max(1, min(int(k_candidates or 3), 4))

    try:
        # 1. Measure objective pre-training baseline on fixed 10-test Holdout Benchmark
        pre = run_holdout_benchmark(adapter=dom, record=True)
        score_before = float(pre["total_score"])
        gen_before = int(pre["generation"])

        # 2. Rejection Sampling (K=3 candidates) on DISJOINT curriculum challenges
        pool = RFT_CURRICULUM.get(dom) or RFT_CURRICULUM["science_code"]
        day_offset = int(datetime.utcnow().strftime("%j")) % max(1, len(pool))
        selected = [pool[(day_offset + i) % len(pool)] for i in range(min(num_tasks, len(pool)))]

        harvested = 0
        tried_total = 0
        temps = (0.15, 0.45, 0.75, 0.9)[:k_cand]

        for task in selected:
            winner_out: str | None = None
            for temp in temps:
                tried_total += 1
                if task["type"] == "code":
                    sys_p = "Devuelve ÚNICAMENTE código Python puro ejecutable usando solo librería estándar, sin explicaciones ni texto previo."
                    raw = living_mind._call_llm(
                        [{"role": "system", "content": sys_p}, {"role": "user", "content": task["prompt"]}],
                        max_tokens=420,
                        temp=temp,
                        adapter=dom,
                    )
                    sc, _ = _grade_code_task(raw, task["test_harness"])
                    if sc >= 10.0:
                        winner_out = living_mind._extract_python_code(raw)
                        break
                else:
                    raw = living_mind._call_llm(
                        [{"role": "system", "content": task["system"]}, {"role": "user", "content": task["prompt"]}],
                        max_tokens=300,
                        temp=temp,
                        adapter=dom,
                    )
                    sc, _ = _grade_curriculum_text(raw, task)
                    if sc >= 10.0:
                        winner_out = raw.strip()
                        break

            if winner_out:
                db.add_experience(
                    "rft_verified",
                    task["prompt"],
                    winner_out,
                    quality_score=1.6,
                    adapter_domain=dom,
                )
                harvested += 1

        if harvested == 0 and len(db.list_experiences(limit=2, unconsolidated_only=True, adapter_domain=dom)) == 0:
            db.add_mind_thought(
                "rft_cycle",
                f"Ciclo RFT [{dom}]: sin trayectorias ganadoras",
                f"Evalué baseline Holdout {score_before}/100 (Gen #{gen_before}) y probé {tried_total} candidatos RFT sin nuevas trayectorias 10/10. Pesos intactos.",
                action_taken=f"RFT [{dom}] sin cambios · Holdout {score_before}/100",
            )
            return {
                "ok": True,
                "adapter": dom,
                "promoted": False,
                "rolled_back": False,
                "score_before": score_before,
                "score_after": score_before,
                "generation_before": gen_before,
                "generation_after": gen_before,
                "harvested": 0,
                "candidates_tried": tried_total,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }

        # 3. Consolidate harvested winning trajectories via Split-Pipeline Exact QLoRA (gentle LR to prevent holdout overfitting)
        cons = living_mind.trigger_sleep_consolidation(
            steps=5,
            lr=3e-5,
            reason=f"Ciclo RFT ({trigger}) · {harvested} trayectorias verificadas",
            adapter=dom,
        )

        if not cons.get("ok") or not cons.get("committed"):
            return {
                "ok": True,
                "adapter": dom,
                "promoted": False,
                "rolled_back": True,
                "reason": "Consolidación QLoRA no aprobó Gate Inmunológico inicial.",
                "score_before": score_before,
                "score_after": score_before,
                "generation_before": gen_before,
                "generation_after": gen_before,
                "harvested": harvested,
                "candidates_tried": tried_total,
                "consolidation": cons,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }

        gen_after = int(cons.get("generation", gen_before + 1))

        # 4. Objective Progress Gate: Re-evaluate exact 10-test Holdout Benchmark on Gen #N+1!
        post = run_holdout_benchmark(adapter=dom, record=True)
        score_after = float(post["total_score"])

        if score_after >= score_before:
            delta_pts = round(score_after - score_before, 1)
            sign = "+" if delta_pts >= 0 else ""
            db.add_mind_thought(
                "rft_cycle",
                f"Ciclo RFT [{dom}] PROMOVIDO → Gen #{gen_after} ({score_before} → {score_after}/100)",
                (
                    f"Rejection Sampling probó {tried_total} candidatos y filtró {harvested} soluciones 10/10 verificadas. "
                    f"Consolidación Split-Pipeline QLoRA (loss {cons['loss_before']} → {cons['loss_after']}, Pico {cons['peak_memory_gb']} GB) "
                    f"aprobó el Gate de Progreso Objetivo en el Holdout de 10 pruebas ({sign}{delta_pts} pts)."
                ),
                action_taken=f"Promovida [{dom}] Gen #{gen_after} · Holdout {score_after}/100",
            )
            telegram_bridge.send_telegram(
                f"📈 <b>Ciclo RFT [{dom}] PROMOVIDO → Gen #{gen_after}</b>\n"
                f"🎯 Holdout Objetivo (10 tests): <b>{score_before} → {score_after}/100 ({sign}{delta_pts})</b>\n"
                f"🧪 Trayectorias RFT filtradas: <b>{harvested}/{tried_total}</b>\n"
                f"📉 Loss QLoRA: {cons['loss_before']} → {cons['loss_after']} · Pico {cons['peak_memory_gb']} GB"
            )
            return {
                "ok": True,
                "adapter": dom,
                "promoted": True,
                "rolled_back": False,
                "score_before": score_before,
                "score_after": score_after,
                "generation_before": gen_before,
                "generation_after": gen_after,
                "harvested": harvested,
                "candidates_tried": tried_total,
                "consolidation": cons,
                "pre_benchmark": pre,
                "post_benchmark": post,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }

        # Regression detected! Auto-rollback to gen_before to guarantee monotonic objective quality!
        living_mind.rollback_neural_generation(gen_before, adapter=dom)
        db.mark_generation_rolled_back(
            dom,
            gen_after,
            f"Holdout bajó de {score_before}/100 a {score_after}/100; restaurado a Gen #{gen_before}",
        )
        db.add_mind_thought(
            "rft_cycle",
            f"Gate de Progreso RFT [{dom}] protegió Gen #{gen_before} (Rollback)",
            (
                f"La nueva Gen #{gen_after} obtuvo {score_after}/100 en el Holdout de 10 pruebas frente a {score_before}/100 "
                f"de Gen #{gen_before}. Se ejecutó Rollback automático para garantizar cero regresión."
            ),
            action_taken=f"Auto-Rollback [{dom}] → Gen #{gen_before} ({score_before}/100)",
        )
        telegram_bridge.send_telegram(
            f"🛡️ <b>Gate RFT [{dom}] protegió Gen #{gen_before}</b>\n"
            f"Holdout bajó {score_before} → {score_after}/100; rollback automático ejecutado."
        )
        return {
            "ok": True,
            "adapter": dom,
            "promoted": False,
            "rolled_back": True,
            "reason": f"Regresión objetiva ({score_before} → {score_after}/100); restaurado a Gen #{gen_before}.",
            "score_before": score_before,
            "score_after": score_after,
            "generation_before": gen_before,
            "generation_after": gen_before,
            "harvested": harvested,
            "candidates_tried": tried_total,
            "consolidation": cons,
            "pre_benchmark": pre,
            "post_benchmark": post,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
    finally:
        _RFT_RUNNING = False
        _RFT_LOCK.release()

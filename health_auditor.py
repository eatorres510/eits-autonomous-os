"""Continuous 7-Invariant Health Auditor (Layer 3) for EITS Autonomous OS.

Runs periodically on torres3 via LaunchDaemon (com.eits.lab.auditor.plist) and on-demand
via POST /api/audit/run. Auto-heals safe anomalies (stuck sessions, leaked domains) and
sends a concise Telegram alert ONLY when an invariant fails or auto-healing occurs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import audit_engine
import db
import telegram_bridge


MLX_HEALTH_URL = os.environ.get("EITS_LLM_HEALTH_URL", "http://127.0.0.1:8000/health")
LOG_FILES = (
    Path("/tmp/eits_lab_web.log"),
    Path("/tmp/eits_lab_mlx.log"),
)
MAX_SAFE_METAL_GB = 4.80
STUCK_SESSION_MINUTES = 30


def _parse_utc(ts: str) -> datetime | None:
    if not ts:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(ts[:19], fmt).replace(tzinfo=timezone.utc)
        except Exception:
            pass
    return None


def _fetch_mlx_health(timeout: float = 4.0) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(MLX_HEALTH_URL, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def run_health_audit(
    active_session_id: int | None = None,
    send_alerts: bool = True,
    auto_heal: bool = True,
) -> dict[str, Any]:
    """Audits 7 deterministic system invariants, persists result to SQLite audit_logs."""
    db.init_db()
    now = datetime.now(timezone.utc)
    checks: list[dict[str, Any]] = []
    issues: list[str] = []
    auto_fixed: list[str] = []

    conn = db.get_conn()
    try:
        # 1. Stuck running sessions (> 30 min)
        running_rows = conn.execute(
            "SELECT id, title, updated_at FROM sessions WHERE status = 'running'"
        ).fetchall()
        stuck_ids: list[int] = []
        for r in running_rows:
            sid = int(r["id"])
            if active_session_id is not None and sid == active_session_id:
                continue
            dt = _parse_utc(r["updated_at"])
            if dt is None or (now - dt) > timedelta(minutes=STUCK_SESSION_MINUTES):
                stuck_ids.append(sid)
        if stuck_ids and auto_heal:
            for sid in stuck_ids:
                conn.execute("UPDATE sessions SET status = 'stopped' WHERE id = ?", (sid,))
                auto_fixed.append(f"Sesión #{sid} atascada >{STUCK_SESSION_MINUTES}m cerrada a 'stopped'.")
            conn.commit()
        checks.append({
            "id": "stuck_sessions",
            "name": "Sesiones sin bloqueos",
            "ok": len(stuck_ids) == 0 or auto_heal,
            "detail": "0 sesiones atascadas" if not stuck_ids else f"Auto-cerradas: {stuck_ids}",
        })

        # 2. Polluted / leaked / invalid opportunities in active inbox
        opp_rows = conn.execute(
            "SELECT id, title, url, status FROM opportunities WHERE status NOT IN ('dismissed', 'quarantined')"
        ).fetchall()
        bad_opps: list[tuple[int, str]] = []
        for r in opp_rows:
            u = str(r["url"] or "").strip()
            dom = audit_engine.domain_of(u)
            if (
                not u.startswith(("http://", "https://"))
                or audit_engine.is_banned_leak_domain(u)
                or dom in ("fondos.gob.cl", "fondosdecultura.cl", "comunidad-org.cl")
            ):
                bad_opps.append((int(r["id"]), dom or u[:40]))
        if bad_opps and auto_heal:
            for oid, dom in bad_opps:
                conn.execute("UPDATE opportunities SET status = 'quarantined' WHERE id = ?", (oid,))
                auto_fixed.append(f"Oportunidad #{oid} ({dom}) movida a cuarentena.")
            conn.commit()
        elif bad_opps:
            issues.append(f"{len(bad_opps)} oportunidades con dominios filtrados/inválidos.")
        checks.append({
            "id": "opportunity_hygiene",
            "name": "Higiene de oportunidades",
            "ok": len(bad_opps) == 0 or auto_heal,
            "detail": f"{len(opp_rows)} activas limpias" if not bad_opps else f"En cuarentena: {bad_opps}",
        })

        # 3. NLnet / NGI GenAI Policy v2.0 compliance on auto-generated artifacts
        art_rows = conn.execute("SELECT id, filename, title FROM artifacts").fetchall()
        bad_arts: list[str] = []
        for r in art_rows:
            fn = str(r["filename"] or "")
            if re.match(r"^s\d+_\d+_kit_.*(nlnet|ngi)", fn, re.IGNORECASE):
                bad_arts.append(f"#{r['id']} ({fn})")
        if bad_arts:
            issues.append(f"Kits automáticos NLnet/NGI prohibidos detectados: {', '.join(bad_arts)}")
        checks.append({
            "id": "nlnet_genai_compliance",
            "name": "Cumplimiento NLnet GenAI v2.0",
            "ok": len(bad_arts) == 0,
            "detail": "0 kits automáticos NLnet/NGI" if not bad_arts else ", ".join(bad_arts),
        })

        # 4. Playbook & experience_replay hygiene (zero internal tag or leaked domain contamination)
        pb_rows = conn.execute("SELECT id, title, domain, instructions FROM playbooks").fetchall()
        bad_pbs: list[int] = []
        for r in pb_rows:
            blob = f"{r['title']} {r['domain']} {r['instructions']}".lower()
            if any(k in blob for k in ("mente viva", "mente-viva", "menteeglobal")):
                bad_pbs.append(int(r["id"]))
        exp_rows = conn.execute("SELECT id, prompt_text, target_text FROM experience_replay").fetchall()
        bad_exps: list[int] = []
        for r in exp_rows:
            blob = f"{r['prompt_text']} {r['target_text']}".lower()
            if any(k in blob for k in ("mente-viva", "menteeglobal", "fondos.gob.cl")):
                bad_exps.append(int(r["id"]))
        if (bad_pbs or bad_exps) and auto_heal:
            for pid in bad_pbs:
                conn.execute("DELETE FROM playbooks WHERE id = ?", (pid,))
                conn.execute("DELETE FROM playbooks_fts WHERE rowid = ?", (pid,))
                auto_fixed.append(f"Playbook contaminado #{pid} eliminado.")
            for eid in bad_exps:
                conn.execute("DELETE FROM experience_replay WHERE id = ?", (eid,))
                auto_fixed.append(f"Experiencia contaminada #{eid} eliminada de experience_replay.")
            conn.commit()
        elif bad_pbs or bad_exps:
            issues.append(f"Playbooks/replay contaminados: pb={bad_pbs}, exp={bad_exps}")
        checks.append({
            "id": "playbook_hygiene",
            "name": "Higiene de Playbooks y Replay",
            "ok": (len(bad_pbs) == 0 and len(bad_exps) == 0) or auto_heal,
            "detail": f"{len(pb_rows)} playbooks · {len(exp_rows)} replay limpios" if not (bad_pbs or bad_exps) else f"Limpiados: pb={bad_pbs} exp={bad_exps}",
        })

        # 5. 3-Mac Cluster MLX health
        mlx = _fetch_mlx_health()
        mlx_ok = bool(mlx.get("ok"))
        ws = int(mlx.get("world_size") or 0)
        mem_gb = float(mlx.get("active_memory_gb") or 0.0)
        cluster_ok = mlx_ok and ws == 3 and mem_gb < MAX_SAFE_METAL_GB
        if not cluster_ok:
            issues.append(f"Clúster MLX degradado: ok={mlx_ok}, nodos={ws}/3, Metal={mem_gb:.2f} GB.")
        checks.append({
            "id": "mlx_cluster_health",
            "name": "Clúster 3×8 GB Apple Silicon",
            "ok": cluster_ok,
            "detail": f"{ws}/3 nodos · {mem_gb:.2f}/{MAX_SAFE_METAL_GB:.2f} GB Metal" if mlx_ok else f"Error: {mlx.get('error', 'sin respuesta')}",
        })

        # 6. Active adapter integrity (must NOT run a rolled-back generation)
        pl = mlx.get("plasticity") or {}
        active_adapter = str(pl.get("active_adapter") or "general")
        active_gen = int(pl.get("generation") or 0)
        gen_row = conn.execute(
            "SELECT committed, notes FROM neural_generations WHERE adapter_domain = ? AND generation = ? ORDER BY id DESC LIMIT 1",
            (active_adapter, active_gen),
        ).fetchone()
        adapter_ok = mlx_ok and (gen_row is None or int(gen_row["committed"] or 0) == 1)
        if not adapter_ok:
            issues.append(f"Adaptador activo '{active_adapter} Gen #{active_gen}' no está validado/committed.")
        checks.append({
            "id": "active_adapter_integrity",
            "name": "Especialista activo verificado",
            "ok": adapter_ok,
            "detail": f"{active_adapter} Gen #{active_gen} (committed)",
        })
    finally:
        conn.close()

    # 7. Service error log check (post-boot unhandled Python tracebacks)
    recent_tbs: list[str] = []
    boot_markers = (
        "Uvicorn running on",
        "Application startup complete",
        "Listening on http://0.0.0.0:8000",
        "MLX Cluster Server listening",
        "Server listening on",
    )
    for lp in LOG_FILES:
        if not lp.exists():
            continue
        try:
            lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()[-250:]
            last_boot_idx = -1
            for idx, ln in enumerate(lines):
                if any(m in ln for m in boot_markers):
                    last_boot_idx = idx
            window = lines[last_boot_idx + 1 :] if last_boot_idx >= 0 else lines[-120:]
            tb_count = sum(1 for ln in window if ln.startswith("Traceback (most recent call last):"))
            if tb_count > 0:
                recent_tbs.append(f"{lp.name}: {tb_count}")
        except Exception:
            pass
    # Informational warning unless >= 3 recent tracebacks
    logs_ok = len(recent_tbs) == 0
    if not logs_ok:
        issues.append(f"Tracebacks recientes en logs: {', '.join(recent_tbs)}")
    checks.append({
        "id": "service_logs",
        "name": "Logs de servicios sin crashes",
        "ok": logs_ok,
        "detail": "0 tracebacks recientes" if logs_ok else ", ".join(recent_tbs),
    })

    passed_count = sum(1 for c in checks if c["ok"])
    total_count = len(checks)
    score = round(100.0 * passed_count / total_count, 1) if total_count else 100.0
    all_passed = (passed_count == total_count) and len(issues) == 0

    record = db.add_audit_log(
        audit_type="watchdog",
        target_id="cluster",
        passed=all_passed,
        score=score,
        checks=checks,
        issues=issues,
        auto_fixed=auto_fixed,
    )

    if send_alerts and (not all_passed or auto_fixed):
        lines = [
            f"🛡️ <b>Auditoría EITS Lab ({passed_count}/{total_count} invariantes · {score:.0f}/100)</b>"
        ]
        if auto_fixed:
            lines.append("🔧 <b>Auto-corregido:</b>\n" + "\n".join(f"• {x}" for x in auto_fixed[:5]))
        if issues:
            lines.append("⚠️ <b>Alertas activas:</b>\n" + "\n".join(f"• {x}" for x in issues[:5]))
        telegram_bridge.send_telegram("\n".join(lines))

    return {
        "ok": True,
        "passed": all_passed,
        "score": score,
        "passed_count": passed_count,
        "total_count": total_count,
        "checks": checks,
        "issues": issues,
        "auto_fixed": auto_fixed,
        "record": record,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EITS Autonomous OS 7-Invariant Health Auditor")
    parser.add_argument("--no-telegram", action="store_true", help="Do not send Telegram alerts")
    parser.add_argument("--dry-run", action="store_true", help="Report only without auto-healing")
    args = parser.parse_args()
    res = run_health_audit(send_alerts=not args.no_telegram, auto_heal=not args.dry_run)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    raise SystemExit(0 if res["passed"] else 1)

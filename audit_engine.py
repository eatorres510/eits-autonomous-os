"""Deterministic Runtime Audit Engine (Layer 2) for EITS Autonomous OS.

Pure Python (zero LLM cost). Enforces hard invariants on:
- Internal tag stripping & playbook isolation
- NLnet GenAI Policy v2.0 compliance (Oct 20, 2026)
- Verified-URL grounding & anti-leak domain filtering
- Geographic TLD / country relevance filtering
- Post-session audit scoring, opportunity quarantine, and playbook write-blocking
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse


# Domains that have leaked from internal labels or hallucinated templates
BANNED_LEAK_DOMAINS = (
    "mente-viva",
    "menteviva",
    "menteeglobal",
)

# Grant-only domains that must never appear in commercial/business missions
GRANT_ONLY_DOMAINS = (
    "nlnet.nl",
    "sovereign.tech",
    "fondos.gob.cl",
    "fondosdecultura.cl",
)

# Country detection keywords -> expected ccTLDs + aliases
COUNTRY_RULES: dict[str, dict[str, Any]] = {
    "nicaragua": {
        "keywords": ("nicaragua", "managua", "nicaragüense", "nicaraguense"),
        "tlds": (".ni",),
    },
    "costa_rica": {
        "keywords": ("costa rica", "san josé", "costarricense"),
        "tlds": (".cr",),
    },
    "guatemala": {
        "keywords": ("guatemala", "guatemalteco"),
        "tlds": (".gt",),
    },
    "honduras": {
        "keywords": ("honduras", "tegucigalpa", "hondureño"),
        "tlds": (".hn",),
    },
    "el_salvador": {
        "keywords": ("el salvador", "san salvador", "salvadoreño"),
        "tlds": (".sv",),
    },
    "panama": {
        "keywords": ("panamá", "panama", "panameño"),
        "tlds": (".pa",),
    },
    "mexico": {
        "keywords": ("méxico", "mexico", "cdmx", "mexicano"),
        "tlds": (".mx",),
    },
    "colombia": {
        "keywords": ("colombia", "bogotá", "medellín", "colombiano"),
        "tlds": (".co",),
    },
    "chile": {
        "keywords": ("chile", "santiago", "chileno"),
        "tlds": (".cl",),
    },
    "usa_miami": {
        "keywords": ("miami", "florida", "estados unidos", "united states"),
        "tlds": (".us", ".gov"),
    },
}

FOREIGN_COUNTRY_TLDS = (
    ".cl", ".gob.cl", ".co", ".gov.co", ".ar", ".gob.ar",
    ".pe", ".gob.pe", ".mx", ".gob.mx", ".es", ".gob.es",
    ".br", ".gov.br", ".ec", ".gob.ec", ".uy", ".gub.uy",
    ".ni", ".cr", ".gt", ".hn", ".sv", ".pa",
)

PLAYBOOK_STOPWORDS = {
    "para", "como", "sobre", "donde", "esta", "este", "unos", "unas", "reales",
    "vigentes", "todos", "antes", "revisar", "bases", "fondo", "buscar", "busca",
    "propuesta", "detallada", "enviarla", "cumplir", "requisitos", "asegurarnos",
    "oportunidades", "proyectos", "información", "informacion", "encontrar",
}


def domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return ""


def is_background_mind_goal(goal: str) -> bool:
    return bool(re.match(r"^\s*\[?Mente Viva\b", goal or "", re.IGNORECASE))


def strip_internal_tags(goal: str) -> str:
    cleaned = re.sub(r"^\s*\[Mente Viva[^\]]*\]\s*", "", goal or "", flags=re.IGNORECASE).strip()
    return cleaned or (goal or "").strip()


def is_grant_goal(goal: str) -> bool:
    g = (goal or "").lower()
    return any(
        k in g
        for k in (
            "beca", "grant", "subvenci", "nlnet", "mozilla", "sovereign",
            "fellowship", "equity", "ngi", "cfp", "call for paper", "congreso", "revista",
        )
    )


def detect_target_country(text: str) -> str | None:
    low = (text or "").lower()
    matches = [
        country
        for country, rule in COUNTRY_RULES.items()
        if any(kw in low for kw in rule["keywords"])
    ]
    # Only enforce single-country guard when user asked for one specific country
    return matches[0] if len(matches) == 1 else None


def is_banned_leak_domain(url_or_host: str) -> bool:
    host = domain_of(url_or_host) if "://" in (url_or_host or "") else (url_or_host or "").lower()
    return any(b in host for b in BANNED_LEAK_DOMAINS)


def filter_playbooks_for_goal(
    clean_goal: str,
    is_grant_mission: bool,
    raw_playbooks: list[dict[str, Any]],
    max_items: int = 2,
) -> list[dict[str, Any]]:
    """Returns only playbooks matching the same intent and sharing real content keywords."""
    goal_kw = {
        w
        for w in re.findall(r"[a-záéíóúñü0-9]{4,}", (clean_goal or "").lower())
        if w not in PLAYBOOK_STOPWORDS
    }
    target_country = detect_target_country(clean_goal)
    kept: list[dict[str, Any]] = []
    for p in raw_playbooks or []:
        pb_txt = f"{p.get('title', '')} {p.get('tags', '')} {p.get('domain', '')} {p.get('instructions', '')}"
        if any(b in pb_txt.lower() for b in ("mente viva", "mente-viva", "menteeglobal")):
            continue
        if is_grant_goal(pb_txt) != is_grant_mission:
            continue
        pb_country = detect_target_country(pb_txt)
        if target_country and pb_country and pb_country != target_country:
            continue
        pb_kw = set(re.findall(r"[a-záéíóúñü0-9]{4,}", pb_txt.lower())) - PLAYBOOK_STOPWORDS
        if goal_kw and not (goal_kw & pb_kw):
            continue
        kept.append(p)
        if len(kept) >= max_items:
            break
    return kept


def validate_kit_request(
    prog_name: str,
    prog_url: str,
    allowed_hosts: set[str],
) -> tuple[bool, str]:
    """Validates an application kit request before generating any HTML artifact."""
    name = (prog_name or "").strip()
    url = (prog_url or "").strip()

    if re.search(r"\b(nlnet|ngi)\b", f"{name} {url}", re.IGNORECASE):
        return (
            False,
            "BLOQUEO DE CUMPLIMIENTO (Política GenAI v2.0 de NLnet): NLnet prohíbe estrictamente "
            "propuestas redactadas con IA. NO generes un Kit de Postulación automático para NLnet/NGI.",
        )

    if url and is_banned_leak_domain(url):
        return (
            False,
            f"BLOQUEO ANTI-FUGA: La URL '{url}' pertenece a un dominio filtrado/no oficial.",
        )

    if url:
        if not url.startswith(("http://", "https://")):
            return False, f"BLOQUEO DE URL INVÁLIDA: '{url}' no es una URL HTTP(S) válida."
        host = domain_of(url)
        if not host or (allowed_hosts and host not in allowed_hosts):
            return (
                False,
                f"BLOQUEO ANTI-ALUCINACIÓN: La URL '{url}' NO fue verificada en esta sesión. "
                "Usa únicamente una URL real leída en 'read_pages' o 'open_url'.",
            )

    return True, "ok"


def validate_opportunity(
    clean_goal: str,
    is_grant_mission: bool,
    title: str,
    url: str,
    summary: str,
    allowed_hosts: set[str],
) -> tuple[bool, str]:
    """Deterministic integrity check on a candidate opportunity before saving or publishing."""
    t = (title or "").strip()
    u = (url or "").strip()
    s = (summary or "").strip()
    if not t or not u.startswith(("http://", "https://")):
        return False, "Falta título o URL HTTP(S) válida."

    host = domain_of(u)
    if not host:
        return False, f"Dominio inválido en '{u}'."

    if is_banned_leak_domain(host):
        return False, f"Dominio de fuga interna/alucinado bloqueado ({host})."

    if allowed_hosts and host not in allowed_hosts:
        return False, f"Dominio '{host}' no verificado en fuentes de esta sesión."

    if not is_grant_mission and any(host == g or host.endswith("." + g) for g in GRANT_ONLY_DOMAINS):
        return False, f"Dominio de becas ({host}) bloqueado en misión comercial/negocio."

    # Geographic TLD / Country mismatch guard
    target_country = detect_target_country(clean_goal)
    if target_country:
        allowed_tlds = tuple(COUNTRY_RULES[target_country]["tlds"])
        target_kws = tuple(COUNTRY_RULES[target_country]["keywords"])
        combined = f"{t} {s} {u}".lower()
        for tld in FOREIGN_COUNTRY_TLDS:
            if tld in allowed_tlds:
                continue
            if host.endswith(tld):
                # Allow foreign ccTLD only if the page explicitly covers the target country
                if not any(kw in combined for kw in target_kws):
                    return (
                        False,
                        f"Desajuste geográfico: '{host}' ({tld}) no corresponde a '{target_country}' ni lo menciona.",
                    )

    return True, "ok"


def audit_session_close(
    session_id: int,
    raw_goal: str,
    clean_goal: str,
    verified_urls: set[str],
    discovered_sources: dict[str, Any],
    session_opps: list[dict[str, Any]],
    blocked_events: list[str],
) -> dict[str, Any]:
    """Computes deterministic session integrity score (0-100), quarantine decisions, and playbook permission."""
    is_bg = is_background_mind_goal(raw_goal)
    is_grant = is_grant_goal(clean_goal)
    allowed_hosts = {domain_of(u) for u in (set(verified_urls) | set(discovered_sources.keys())) if u}

    score = 100
    issues: list[str] = []
    quarantined_opp_ids: list[int] = []

    if len(verified_urls) == 0:
        score -= 40
        issues.append("0 URLs verificadas con lectura real en la sesión.")

    # Check if any discovered source leaked internal "mente viva" labels
    leak_hits = [
        u for u, info in (discovered_sources or {}).items()
        if is_banned_leak_domain(u) or "mente-viva" in str((info or {}).get("title", "")).lower()
    ]
    if leak_hits:
        score -= 25
        issues.append(f"Fuga de dominio interno detectada en búsqueda ({len(leak_hits)} URLs).")

    if blocked_events:
        penalty = min(45, 15 * len(blocked_events))
        score -= penalty
        issues.append(f"{len(blocked_events)} acción(es) bloqueadas por guardias: {'; '.join(blocked_events[:3])}")

    # Re-audit every opportunity saved during the session
    for opp in session_opps or []:
        ok, reason = validate_opportunity(
            clean_goal=clean_goal,
            is_grant_mission=is_grant,
            title=str(opp.get("title", "")),
            url=str(opp.get("url", "")),
            summary=str(opp.get("summary", "")),
            allowed_hosts=allowed_hosts,
        )
        if not ok:
            score -= 20
            issues.append(f"Oportunidad #{opp.get('id')} en cuarentena: {reason}")
            if opp.get("id") is not None:
                quarantined_opp_ids.append(int(opp["id"]))

    score = max(0, min(100, score))
    threshold = 80 if is_bg else 60
    passed = score >= threshold and not leak_hits

    # Background Mente Viva sessions that fail threshold quarantine ALL their opps
    if is_bg and not passed:
        for opp in session_opps or []:
            oid = opp.get("id")
            if oid is not None and int(oid) not in quarantined_opp_ids:
                quarantined_opp_ids.append(int(oid))

    allow_playbook = passed and len(verified_urls) >= 1 and len(blocked_events) == 0 and len(quarantined_opp_ids) == 0

    return {
        "session_id": session_id,
        "is_background_mind": is_bg,
        "score": score,
        "threshold": threshold,
        "passed": passed,
        "allow_playbook": allow_playbook,
        "quarantined_opp_ids": quarantined_opp_ids,
        "issues": issues,
        "verified_url_count": len(verified_urls),
        "blocked_count": len(blocked_events),
    }

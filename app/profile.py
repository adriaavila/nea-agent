"""Perfil del negocio: la capa que convierte a Nea en EL agente de UN negocio.

El chasis conductual (app/prompt.py) es genérico; todo lo que identifica al
negocio — nombre del agente, tono, instrucciones, reglas de escalado y
conocimiento aprobado — vive en un `BusinessProfile` que se resuelve así:

1. `GET /api/bot/profile` del CRM (agent profile + knowledge base que el
   dueño edita en la UI). Se cachea con TTL para que los cambios en la UI
   lleguen sin reiniciar el bot.
2. Fallback: un brief local en markdown (`BRIEF_PATH`) — para correr el bot
   sin CRM con perfil, o en desarrollo.
3. Último recurso: un perfil mínimo (el agente se presenta y agenda, pero
   avisa en logs que no tiene conocimiento del negocio).

Un fallo del CRM jamás tumba un turno: se sirve el último perfil conocido y,
si nunca hubo uno, el fallback.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.crm import CrmError

logger = logging.getLogger("nea.profile")

PROFILE_TTL_SECONDS = 300.0

# Render canónico del CRM para un knowledge base sin entradas (parte del
# contrato de GET /api/bot/profile): cuenta como "sin conocimiento".
EMPTY_KB_SENTINEL = "(knowledge base vacío)"


@dataclass(frozen=True)
class Material:
    """Una imagen o PDF que el negocio subió para que el agente lo MANDE
    (vocero `agent_material`, viaja en `materials` del perfil). El agente
    solo ve esto; el archivo lo manda el CRM con `POST
    /api/bot/materials/send`."""

    id: str
    title: str
    when_to_send: str
    kind: str = "image"  # image | document


@dataclass(frozen=True)
class BusinessProfile:
    """Todo lo que el negocio configura del agente. Solo texto plano: el
    chasis decide dónde va cada pieza dentro del system prompt."""

    agent_name: str = "Nea"
    tone: str | None = None
    instructions: str | None = None
    escalation_rules: str | None = None
    greeting: str | None = None
    kb_text: str | None = None
    resources: list[dict[str, str]] = field(default_factory=list)
    activation_enabled: bool = False
    activation_messages: tuple[str, ...] = ()
    #: Zona horaria del negocio, tal como la sirve el CRM (`calendar_settings`).
    #: Es la MISMA con la que el motor de agenda etiqueta los huecos. `None`
    #: significa "el CRM no la dijo" y manda entonces AGENT_TIMEZONE.
    timezone: str | None = None
    #: Horario del EQUIPO que el dueño puso en «Tu negocio» (`agent_profile`):
    #: `{"mon": [{"start": "09:00", "end": "18:00"}], ...}`. Vacío = no lo dijo.
    #: El agente lo usa para contestar "¿a qué hora abren?" y para decir
    #: cuándo vuelve el equipo cuando pasa la conversación a una persona.
    business_hours: dict[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    #: Zona de ese horario (la que el dueño eligió en «Tu negocio»).
    business_timezone: str | None = None
    #: Lo que el agente puede mandar (herramienta `send_material`). Vacío =
    #: la herramienta ni siquiera se le ofrece al modelo.
    materials: tuple[Material, ...] = ()

    @property
    def has_knowledge(self) -> bool:
        return bool((self.instructions or "").strip() or (self.kb_text or "").strip())


def profile_from_payload(payload: dict[str, Any], default_name: str) -> BusinessProfile:
    """Construye el perfil desde la respuesta del CRM, tolerante a ausencias."""
    prof = payload.get("profile") or {}
    resources_raw = payload.get("resources") or []
    kb_text = payload.get("kb") or None
    if isinstance(kb_text, str) and kb_text.strip() == EMPTY_KB_SENTINEL:
        kb_text = None
    resources = [
        {"label": str(r.get("label") or r.get("url") or ""), "url": str(r.get("url") or "")}
        for r in resources_raw
        if isinstance(r, dict) and r.get("url")
    ]
    activation_messages = tuple(
        str(item).strip()
        for item in prof.get("activationMessages") or []
        if str(item).strip()
    )
    return BusinessProfile(
        agent_name=str(prof.get("name") or default_name),
        tone=prof.get("tone") or None,
        instructions=prof.get("instructions") or None,
        escalation_rules=prof.get("escalationRules") or None,
        greeting=prof.get("greeting") or None,
        kb_text=kb_text,
        resources=resources,
        activation_enabled=bool(prof.get("activationEnabled")),
        activation_messages=activation_messages,
        timezone=(str(prof.get("timezone")).strip() or None)
        if prof.get("timezone")
        else None,
        business_hours=_business_hours(prof.get("businessHours")),
        business_timezone=(str(prof.get("businessTimezone")).strip() or None)
        if prof.get("businessTimezone")
        else None,
        materials=_materials(payload.get("materials")),
    )


def _materials(raw: Any) -> tuple[Material, ...]:
    """Tolerante: sin id o sin título no es un material (se ignora); un
    campo que falta nunca tumba el turno."""
    if not isinstance(raw, list):
        return ()
    out: list[Material] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or "").strip()
        title = str(item.get("title") or "").strip()
        if not mid or not title:
            continue
        kind = "document" if item.get("kind") == "document" else "image"
        out.append(
            Material(
                id=mid,
                title=title,
                when_to_send=str(item.get("whenToSend") or "").strip(),
                kind=kind,
            )
        )
    return tuple(out)


WEEKDAY_KEYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _business_hours(raw: Any) -> dict[str, tuple[tuple[str, str], ...]]:
    """Tolerante: lo que no sea `{dia: [{start, end}]}` con HH:MM se ignora
    (un horario mal formado nunca tumba el turno, solo no se menciona)."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, tuple[tuple[str, str], ...]] = {}
    for day in WEEKDAY_KEYS:
        intervals = raw.get(day)
        if not isinstance(intervals, list):
            continue
        ok = tuple(
            (str(i.get("start")), str(i.get("end")))
            for i in intervals
            if isinstance(i, dict)
            and _HHMM.match(str(i.get("start") or ""))
            and _HHMM.match(str(i.get("end") or ""))
        )
        if ok:
            out[day] = ok
    return out


def profile_from_brief(path: Path, default_name: str) -> BusinessProfile | None:
    """Brief local: un markdown libre que se inyecta entero como instrucciones."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        logger.warning("no pude leer el brief local %s: %s", path, exc)
        return None
    if not text:
        return None
    return BusinessProfile(agent_name=default_name, instructions=text)


async def resolve_profile(ctx: Any, *, strict: bool = False) -> BusinessProfile:
    """Perfil vigente desde el AppContext; sin provider (tests) = mínimo.

    `strict=True` (modo despacho, ver ProfileProvider.get) deja que un fallo
    real del CRM en la PRIMERA carga de esta organización se propague en vez
    de contestar con el perfil mínimo genérico sin saber si esa organización
    tiene reglas de escalado que ese perfil se salta."""
    if getattr(ctx, "profile", None) is None:
        return BusinessProfile(agent_name=getattr(ctx.settings, "agent_name", "Nea"))
    return await ctx.profile.get(strict=strict)


class ProfileProvider:
    """Resuelve el BusinessProfile vigente con cache TTL y degradación."""

    def __init__(
        self,
        crm: Any,
        *,
        default_name: str = "Nea",
        brief_path: str | None = None,
        ttl: float = PROFILE_TTL_SECONDS,
    ) -> None:
        self._crm = crm
        self._default_name = default_name
        self._brief_path = Path(brief_path) if brief_path else None
        self._ttl = ttl
        self._cached: BusinessProfile | None = None
        self._fetched_at: float = 0.0
        self._warned_minimal = False

    async def get(self, *, strict: bool = False) -> BusinessProfile:
        """`strict=True`: si esta es la carga de perfil de esta organización y
        el CRM realmente falló (no un 404 limpio de "sin perfil configurado
        todavía"), propaga el error en vez de degradar al mínimo — lo
        maneja `app/dispatch.py`, convirtiéndolo en 5xx. Con un perfil ya
        conocido en caché, la degradación de siempre sigue aplicando: un CRM
        caído a media conversación no debe tumbar un turno que ya sabía
        hablar de este negocio."""
        now = time.monotonic()
        if self._cached is not None and (now - self._fetched_at) < self._ttl:
            return self._cached

        payload = None
        crm_error: CrmError | None = None
        try:
            payload = await self._crm.get_profile()
        except CrmError as exc:
            crm_error = exc
            logger.warning("perfil: el CRM no respondió (%s) — uso el último conocido", exc)
        except AttributeError:
            payload = None  # cliente sin get_profile (tests viejos): fallback

        if payload is not None:
            self._cached = profile_from_payload(payload, self._default_name)
            self._fetched_at = now
            return self._cached

        # CRM sin perfil (404) o caído: último conocido > brief local > mínimo.
        if self._cached is not None:
            self._fetched_at = now  # no martillar al CRM caído en cada turno
            return self._cached
        if strict and crm_error is not None:
            raise crm_error
        if self._brief_path is not None:
            brief = profile_from_brief(self._brief_path, self._default_name)
            if brief is not None:
                self._cached = brief
                self._fetched_at = now
                logger.info("perfil: usando brief local %s", self._brief_path)
                return brief
        if not self._warned_minimal:
            logger.warning(
                "perfil: sin agent profile en el CRM ni BRIEF_PATH legible — "
                "el agente corre con el perfil mínimo (configura uno de los dos)"
            )
            self._warned_minimal = True
        self._cached = BusinessProfile(agent_name=self._default_name)
        self._fetched_at = now
        return self._cached
